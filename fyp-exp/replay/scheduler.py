# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Virtual batches from the native scheduler with deterministic P3 output tokens."""

import math
from dataclasses import dataclass, field

from service_time import CLOCKS, StepOverhead, gpu_ms
from workload.plan import ReplayPlan
from workload.tokens import TokenMapper

from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

from .cache import CacheResult
from .events import ArrivalQueue
from .native import create_scheduler


@dataclass(frozen=True, slots=True)
class ScheduleOptions:
    step_ms: float | None = None
    max_num_batched_tokens: int = 2048
    max_num_seqs: int = 4
    prefill_alpha: float = 0.0
    prefill_beta: float = 0.0
    clock: str | None = None
    overhead: StepOverhead = StepOverhead()

    def __post_init__(self):
        if self.step_ms is None:
            if self.prefill_alpha or self.prefill_beta:
                raise ValueError("Analytic prefill coefficients need --step-ms")
            if self.clock is None:
                object.__setattr__(self, "clock", CLOCKS[0])
            if self.clock not in CLOCKS:
                raise ValueError(f"Unknown clock: {self.clock}")
        elif self.clock is not None:
            raise ValueError("Choose a calibrated clock or step_ms")
        elif not math.isfinite(self.step_ms) or self.step_ms <= 0:
            raise ValueError("step_ms must be finite and positive")
        for cost in (
            self.prefill_alpha,
            self.prefill_beta,
            self.overhead.decode_ms,
            self.overhead.prefill_ms,
        ):
            if not math.isfinite(cost) or cost < 0:
                raise ValueError("Time costs must be finite and nonnegative")
        if not 0 < self.max_num_seqs <= self.max_num_batched_tokens:
            raise ValueError("Expected 0 < max_num_seqs <= max_num_batched_tokens")


@dataclass(slots=True)
class _Progress:
    request: Request
    output: list[int]
    row: dict
    spans: list[tuple[int, int]] = field(default_factory=list)
    frontier: int = 0
    preempted_ms: float | None = None

    def execute(
        self, count: int, now: float, finish: float, size: int, seen: set[BlockHash]
    ) -> list[int]:
        # Synchronous schedule() advances num_computed_tokens before returning.
        req, row = self.request, self.row
        end = req.num_computed_tokens
        start = end - count
        length = req.num_prompt_tokens
        if not self.spans:
            cap = (length - 1) // size
            eligible = (
                next((i for i in range(cap) if req.block_hashes[i] not in seen), cap)
                * size
            )
            assert start <= eligible
            row.update(
                admit_ms=now,
                wait_ms=now - row["arrival_ms"],
                eligible=eligible,
                hit=start,
                history_loss=eligible - start,
                initial_prefill=length - start,
            )
        elif self.preempted_ms is not None:
            row["resumes"] += 1
            row["resume_hits"] += start
            row["resume_wait_ms"] += now - self.preempted_ms
            self.preempted_ms = None

        # New full blocks are visible in scheduling order in this attention group.
        if start < length:
            row["prefill_steps"] += 1
            row["partial_prefills"] += int(end < length)
            seen.update(req.block_hashes[start // size : min(end, length) // size])
        row["decode_work"] += max(0, end - max(start, length))

        # Restoring a previously cached prefix need not repeat local execution.
        row["preemption_restore"] += max(0, min(end, self.frontier) - start)
        self.frontier = max(self.frontier, end)
        if self.spans and self.spans[-1][1] == start:
            start = self.spans.pop()[0]
        self.spans.append((start, end))

        if req.is_prefill_chunk:
            return []
        row.setdefault("first_token_ms", finish)
        return [self.output[req.num_output_tokens]]

    def complete(self, now: float) -> None:
        if list(self.request.output_token_ids) != self.output:
            raise RuntimeError(
                f"Truncated or mismatched output for {self.request.request_id}"
            )
        assert (
            self.row["resumes"]
            == self.row["preemptions"]
            == self.request.num_preemptions
        )
        # Sum interval lengths minus their union, including multiple preemptions.
        frontier = repeated = repeated_prompt = 0
        length = self.request.num_prompt_tokens
        for start, end in sorted(self.spans):
            overlap_end = min(end, frontier)
            repeated += max(0, overlap_end - start)
            repeated_prompt += max(0, min(overlap_end, length) - start)
            frontier = max(frontier, end)
        assert repeated <= self.row["preemption_restore"]
        self.row.update(
            finish_ms=now,
            preemption_recompute=repeated,
            repeated_prompt=repeated_prompt,
            repeated_decode=repeated - repeated_prompt,
        )


def _batch_work(scheduled: dict[str, int], active: dict[str, _Progress]):
    """Keep prompt attribution separate from actual work on resumed outputs."""
    chunks, ds = [], []
    tokens = 0
    depth = 0.0
    for rid, count in scheduled.items():
        state = active[rid]
        req = state.request
        end = req.num_computed_tokens
        start = end - count
        if (
            count == 1
            and req.num_output_tokens
            and not req.is_prefill_chunk
            and state.preempted_ms is None
            and start >= state.frontier
        ):
            ds.append(start)
        else:
            chunks.append((start, count))
        stop = min(end, req.num_prompt_tokens)
        if start < stop:
            work = (stop - start) * (start + stop) / 2
            state.row["prompt_work"] += stop - start
            state.row["attention_work"] += work
            tokens += stop - start
            depth += work
    return chunks, ds, tokens, depth


def simulate_scheduler(
    plan: ReplayPlan,
    capacity_tokens: int,
    options: ScheduleOptions,
    *,
    eviction_policy: str = "lru",
) -> CacheResult:
    plan.validate()
    size = plan.requests[0].block_size
    slots = capacity_tokens // size
    if slots < 1:
        raise ValueError("Capacity must fit at least one block")
    # A single request must eventually run to completion without further preemption.
    for req in plan.requests:
        required = (req.input_len + req.output_len - 1 + size - 1) // size
        if required > slots:
            return CacheResult(
                capacity_tokens,
                size,
                [],
                {
                    "reason": "request_too_large",
                    "request_id": req.request_id,
                    "required_tokens": required * size,
                },
            )
    scheduler = create_scheduler(
        max_len=plan.config.max_model_len,
        block_size=size,
        slots=slots,
        budget=options.max_num_batched_tokens,
        max_seqs=options.max_num_seqs,
        vocab_size=plan.config.tokens.stop,
        eviction_policy=eviction_policy,
    )
    try:
        return _run(plan, capacity_tokens, options, scheduler)
    finally:
        scheduler.shutdown()


def _run(
    plan: ReplayPlan,
    capacity_tokens: int,
    options: ScheduleOptions,
    scheduler: Scheduler,
) -> CacheResult:
    size = plan.requests[0].block_size
    pool = scheduler.kv_cache_manager.block_pool
    queue = ArrivalQueue(plan.requests)
    mapper = TokenMapper(plan.config)
    init_none_hash(sha256)
    hasher = get_request_block_hasher(size, sha256)
    seen: set[BlockHash] = set()
    active: dict[str, _Progress] = {}
    rows = []
    now = 0.0
    if pool.prefix_index is not None:
        pool.prefix_index.clock = lambda: now / 1000
    steps = peak = mixed = max_batch = prefill_batches = 0
    extra_prefill_ms = 0.0
    gpu_busy = cpu_busy = queued = longest = 0.0
    streak = 0.0
    peak_queue = multi = 0
    while queue.next_ms is not None or active:
        if not active and queue.next_ms is not None and queue.next_ms > now:
            now = queue.next_ms
            streak = 0.0
        for due, source in queue.arrivals(now):
            rid = source.request_id
            payload = mapper.materialize(source)
            req = Request(
                request_id=rid,
                prompt_token_ids=payload.prompt_token_ids,
                sampling_params=SamplingParams(
                    ignore_eos=True, max_tokens=source.output_len
                ),
                pooling_params=None,
                arrival_time=due / 1000,
                block_hasher=hasher,
            )
            scheduler.add_request(req)
            label = plan.labels[rid]
            row = dict(
                request_id=rid,
                session_id=source.session_id,
                turn_id=source.turn_id,
                phase=label.phase,
                trigger=label.trigger,
                depth=label.depth,
                arrival_ms=due,
                input_len=source.input_len,
                output_len=source.output_len,
                prefill_steps=0,
                partial_prefills=0,
                preemption_restore=0,
                resume_wait_ms=0.0,
                prompt_work=0,
                attention_work=0.0,
                decode_work=0,
                preemptions=0,
                resumes=0,
                resume_hits=0,
            )
            active[rid] = _Progress(req, payload.trace_decode_token_ids, row)
            rows.append(row)

        batch = scheduler.schedule()
        if not batch.total_num_scheduled_tokens:
            raise RuntimeError("Scheduler stalled with unfinished requests")
        for rid in batch.preempted_req_ids or ():
            active[rid].row["preemptions"] += 1
            active[rid].preempted_ms = now
        steps += 1
        max_batch = max(max_batch, batch.total_num_scheduled_tokens)
        used = (capacity_tokens // size - pool.get_num_free_blocks()) * size
        peak = max(peak, used)
        chunks, ds, tokens, depth = _batch_work(batch.num_scheduled_tokens, active)
        prefill_batches += bool(chunks)
        mixed += bool(chunks and ds)
        multi += len(chunks) > 1
        if options.clock:
            forward = gpu_ms(options.clock, chunks, ds)
            overhead = options.overhead
            cpu = overhead.prefill_ms if chunks else overhead.decode_ms
        else:
            extra = options.prefill_alpha * tokens + options.prefill_beta * depth
            extra_prefill_ms += extra
            forward = options.step_ms + extra
            cpu = 0.0
        elapsed = forward + cpu
        gpu_busy += forward
        cpu_busy += cpu
        streak += elapsed
        longest = max(longest, streak)
        waiting = len(scheduler.waiting)
        peak_queue = max(peak_queue, waiting)
        if waiting:
            queued += elapsed
        finish = now + elapsed
        if not math.isfinite(finish) or finish <= now:
            raise ValueError("step_ms cannot advance this virtual clock")
        ids = list(batch.num_scheduled_tokens)
        sampled = []
        for rid, count in batch.num_scheduled_tokens.items():
            sampled.append(active[rid].execute(count, now, finish, size, seen))
        # Finishing requests release their KV inside update_from_output().
        now = finish
        outputs = scheduler.update_from_output(
            batch, ModelRunnerOutput(req_ids=ids, sampled_token_ids=sampled)
        )
        for client in outputs.values():
            for response in client.outputs:
                if not response.finished:
                    continue
                rid = response.request_id
                active.pop(rid).complete(now)
                queue.complete(rid, now)
    assert len(rows) == len(plan.requests)
    assert pool.get_num_free_blocks() == capacity_tokens // size
    return CacheResult(
        capacity_tokens,
        size,
        rows,
        scheduler_stats={
            "steps": steps,
            "active_peak": peak,
            "mixed_steps": mixed,
            "prefill_batches": prefill_batches,
            "multi_prefill_batches": multi,
            "wall_ms": now,
            "busy_ms": gpu_busy + cpu_busy,
            "busy_pct": 100 * (gpu_busy + cpu_busy) / now,
            "longest_busy_ms": longest,
            "queue_peak": peak_queue,
            "queued_ms": queued,
            "queued_pct": 100 * queued / now,
            **(
                {
                    "gpu_busy_ms": gpu_busy,
                    "gpu_busy_pct": 100 * gpu_busy / now,
                    "cpu_ms": cpu_busy,
                }
                if options.clock
                else {"extra_prefill_ms": extra_prefill_ms}
            ),
            "max_batch_tokens": max_batch,
        },
    )
