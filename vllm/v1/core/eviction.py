# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident prefix metadata for full-block KV eviction."""

from collections import Counter, OrderedDict
from collections.abc import Callable
from time import monotonic
from typing import TYPE_CHECKING

from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock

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
        if self.cache.get_one_block(key) is not None:
            self._offer(key)
            return
        self.leaves.pop(key, None)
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
