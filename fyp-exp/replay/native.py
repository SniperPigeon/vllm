# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synchronous text-only vLLM scheduler. Model metadata only, no weights."""

from tempfile import TemporaryDirectory

import torch
from transformers import LlamaConfig

from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.structured_output import StructuredOutputManager


def create_scheduler(
    *,
    max_len: int,
    block_size: int,
    slots: int,
    budget: int,
    max_seqs: int,
    vocab_size: int,
    eviction_policy: str = "lru",
) -> Scheduler:
    with TemporaryDirectory() as model_dir:
        LlamaConfig(
            architectures=["LlamaForCausalLM"],
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            hidden_size=128,
            max_position_embeddings=max_len,
            vocab_size=vocab_size,
        ).save_pretrained(model_dir)
        model = ModelConfig(
            model=model_dir,
            skip_tokenizer_init=True,
            max_model_len=max_len,
            dtype="float32",
            enforce_eager=True,
        )
        config = VllmConfig(
            model_config=model,
            scheduler_config=SchedulerConfig(
                max_model_len=max_len,
                max_num_batched_tokens=budget,
                max_num_seqs=max_seqs,
                enable_chunked_prefill=True,
                async_scheduling=False,
                is_encoder_decoder=False,
            ),
            cache_config=CacheConfig(block_size=block_size, enable_prefix_caching=True),
        )
        config.cache_config.num_gpu_blocks = slots + 1  # Reserved null block.
        spec = AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=128, dtype=torch.float32
        )
        group = KVCacheGroup(
            {"layer": spec}, FullAttentionManager.config(), block_size, spec.dcp_sharded
        )
        kv = KVCacheConfig(
            num_blocks=slots + 1,
            kv_cache_tensors=[],
            kv_cache_groups=[group],
            eviction_policy=eviction_policy,
        )
        return Scheduler(
            config, kv, StructuredOutputManager(config), block_size=block_size
        )
