# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident prefix metadata for full-block KV eviction."""

from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator
from time import monotonic
from typing import TYPE_CHECKING

from vllm.v1.core.kv_cache_utils import (
    BlockHashWithGroupId,
    FreeKVCacheBlockQueue,
    KVCacheBlock,
)

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockHashToBlockMap


class PrefixIndex:
    """Count logical edges once, even when a prefix has physical copies."""

    def __init__(
        self, cache: "BlockHashToBlockMap", clock: Callable[[], float] = monotonic
    ):
        self.cache = cache
        self.clock = clock
        self.parent: dict[BlockHashWithGroupId, BlockHashWithGroupId | None] = {}
        self.children: Counter[BlockHashWithGroupId] = Counter()
        self.idle_since: dict[int, float] = {}
        self.leaves: OrderedDict[BlockHashWithGroupId, int] = OrderedDict()

    def insert(
        self, key: BlockHashWithGroupId, parent: BlockHashWithGroupId | None
    ) -> None:
        if key in self.parent:
            return
        self.parent[key] = parent
        if parent is not None:
            self.children[parent] += 1
            self.leaves.pop(parent, None)

    def _offer(self, key: BlockHashWithGroupId) -> None:
        if key not in self.children:
            block = self.cache.get_one_block(key)
            if block is not None and block.ref_cnt == 0:
                self.leaves.setdefault(key, 0)

    def release(self, blocks: list[KVCacheBlock]) -> None:
        now = self.clock()
        for block in blocks:
            if block.block_hash is not None:
                self.idle_since[block.block_id] = now
                self._offer(block.block_hash)

    def touch(self, block: KVCacheBlock) -> None:
        self.idle_since.pop(block.block_id, None)
        if block.block_hash is not None:
            self.leaves.pop(block.block_hash, None)

    def remove(self, key: BlockHashWithGroupId, block_id: int) -> None:
        self.idle_since.pop(block_id, None)
        self.leaves.pop(key, None)
        if self.cache.get_one_block(key) is not None:
            self._offer(key)
            return
        parent = self.parent.pop(key)
        if parent is not None:
            self.children[parent] -= 1
            if not self.children[parent]:
                del self.children[parent]
                self._offer(parent)

    def clear(self) -> None:
        self.parent.clear()
        self.children.clear()
        self.idle_since.clear()
        self.leaves.clear()


class RoundRobin(PrefixIndex):
    """Rotate idle suffixes after at most 1,024 tokens of reclamation."""

    def __init__(self, cache: "BlockHashToBlockMap", block_size: int):
        super().__init__(cache)
        self.chunk_blocks = max(1, 1024 // block_size)

    def _pop_leaf(self) -> tuple[BlockHashWithGroupId, int]:
        return self.leaves.popitem(last=False)

    def take(self, queue: FreeKVCacheBlockQueue, count: int) -> Iterator[KVCacheBlock]:
        """The pool unmaps each yielded block before we choose the next."""
        for _ in range(count):
            head = queue.fake_free_list_head.next_free_block
            assert head is not None
            if head.block_hash is None:
                yield queue.popleft()
                continue
            spare = self.cache.get_idle_duplicate()
            if spare is not None:
                queue.remove(spare)
                yield spare
                continue

            key, used = self._pop_leaf()
            block = self.cache.get_one_block(key)
            assert block is not None and block.ref_cnt == 0
            parent = self.parent[key]
            queue.remove(block)
            yield block
            # The exposed parent inherits the turn even across decode allocations.
            if (
                used + 1 < self.chunk_blocks
                and parent is not None
                and parent in self.leaves
            ):
                self.leaves[parent] = used + 1
                self.leaves.move_to_end(parent, last=False)


class TieredRoundRobin(RoundRobin):
    """Prefer old idle leaves, preserving round-robin order within each tier."""

    idle_threshold_s = 30.0

    def _pop_leaf(self) -> tuple[BlockHashWithGroupId, int]:
        now = self.clock()
        # An exposed parent can be younger than the tail we just removed.
        for key in self.leaves:
            block = self.cache.get_one_block(key)
            assert block is not None
            if now > self.idle_since[block.block_id] + self.idle_threshold_s:
                return key, self.leaves.pop(key)
        return super()._pop_leaf()
