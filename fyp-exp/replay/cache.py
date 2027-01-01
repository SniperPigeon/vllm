# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""P4(A): fixed-interval, full-block cache replay on a single vLLM KV pool."""

from dataclasses import dataclass

from workload.plan import ReplayPlan, ReplayRequest

from vllm import SamplingParams
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.request import Request

from .events import Phase, source_events


@dataclass(slots=True)
class CacheResult:
    capacity_tokens: int
    block_size: int
    rows: list[dict]
    failure: dict | None = None
    scheduler_stats: dict | None = None


class _History:
    """An unbounded reference containing only completed prompt paths."""

    def __init__(self):
        self.nodes: dict[tuple[int | BlockHash, int], BlockHash] = {}

    def path(self, req: ReplayRequest, *, publish: bool) -> list[BlockHash]:
        # Integer roots are distinct from byte-valued descendants.
        parent: int | BlockHash = req.mapping_scope
        path = []
        for block in req.block_ids:
            key = (parent, block)
            node = self.nodes.get(key)
            if node is None:
                if not publish:
                    break
                node = BlockHash(len(self.nodes).to_bytes(8, "big"))
                self.nodes[key] = node
            path.append(node)
            parent = node
        return path


def _publish(
    pool: BlockPool,
    history: _History,
    req: ReplayRequest,
    index: int,
    blocks: list[KVCacheBlock],
    hits: int,
) -> None:
    hashes = history.path(req, publish=True)
    # Full decode blocks occupy cache space but never match a later prompt.
    for j in range((req.output_len - 1) // req.block_size):
        hashes.append(BlockHash(b"D" + index.to_bytes(8, "big") + j.to_bytes(8, "big")))
    # With KV events off the pool reads only the supplied block hashes.
    view = Request(
        request_id=req.request_id,
        prompt_token_ids=[],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        arrival_time=req.arrival_ms / 1000,
        block_hashes=hashes,
    )
    pool.cache_full_blocks(view, blocks, hits, len(hashes), req.block_size, 0)
    pool.free_blocks(reversed(blocks))


def simulate(
    plan: ReplayPlan, capacity_tokens: int, *, eviction_policy: str = "lru"
) -> CacheResult:
    """Replay a P3 plan from cold, with no queueing or change to source times."""
    plan.validate()
    size = plan.requests[0].block_size
    slots = capacity_tokens // size
    if slots < 1:
        raise ValueError("Capacity must fit at least one block")
    events = source_events(plan.requests)
    # vLLM reserves a null block outside the usable budget.
    pool = BlockPool(
        slots + 1,
        enable_caching=True,
        hash_block_size=size,
        eviction_policy=eviction_policy,
    )
    if pool.prefix_index is not None:
        pool.prefix_index.clock = lambda: time_ms / 1000
    history = _History()
    live: dict[int, tuple[list[KVCacheBlock], int]] = {}
    rows = []
    for time_ms, phase, index in events:
        req = plan.requests[index]
        if phase == Phase.FINISH:
            blocks, hits = live.pop(index)
            _publish(pool, history, req, index, blocks, hits)
            continue

        path = history.path(req, publish=False)
        eligible = min(len(path), (req.input_len - 1) // size)
        matched = []
        for i in range(eligible):
            found = pool.get_cached_block(path[i], [0])
            if not found:
                break
            matched.append(found[0])

        # The last sampled token has no KV. An idle hit consumes one free slot.
        computed = req.input_len + req.output_len - 1
        fresh = (computed + size - 1) // size - len(matched)
        reactivate = sum(block.ref_cnt == 0 for block in matched)
        required = slots - pool.get_num_free_blocks() + reactivate + fresh
        if required > slots:
            failure = {
                "request_id": req.request_id,
                "at_ms": time_ms,
                "required_tokens": required * size,
                "accepted_before_failure": len(rows),
            }
            return CacheResult(capacity_tokens, size, [], failure)

        pool.touch(matched)
        blank = pool.get_num_uncached_free_blocks(fresh)
        live[index] = (matched + pool.get_new_blocks(fresh), len(matched))
        assert slots - pool.get_num_free_blocks() == required
        hit = len(matched) * size
        label = plan.labels[req.request_id]
        rows.append(
            {
                "request_id": req.request_id,
                "session_id": req.session_id,
                "turn_id": req.turn_id,
                "phase": label.phase,
                "trigger": label.trigger,
                "depth": label.depth,
                "arrival_ms": time_ms,
                "finish_ms": time_ms + req.source_duration_ms,
                "input_len": req.input_len,
                "output_len": req.output_len,
                "eligible": eligible * size,
                "hit": hit,
                "history_loss": eligible * size - hit,
                "initial_prefill": req.input_len - hit,
                "active_tokens": required * size,
                "evicted_blocks": fresh - blank,
            }
        )
    assert not live and pool.get_num_free_blocks() == slots
    return CacheResult(capacity_tokens, size, rows)
