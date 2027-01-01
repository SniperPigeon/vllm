# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Short AsyncLLM runs with real APC, forced outputs, and synchronous scheduling."""

import asyncio
import json
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from tqdm import tqdm

from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.inputs import tokens_input
from vllm.sampling_params import RequestOutputKind
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.async_llm import AsyncLLM

from . import BLOCK, BLOCKS, BUDGET, MAX_LEN, SEQS


class TimedScheduler(Scheduler):
    """Single synchronous EngineCore. Buffer observations until a batch drains."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.path = Path(self.vllm_config.additional_config["calibration_file"])
        self.pending = []
        self.step_number = 0

    def schedule(self, *args, **kwargs):
        self.start = perf_counter_ns()
        batch = super().schedule(*args, **kwargs)
        self.scheduled = perf_counter_ns()
        return batch

    def update_from_output(self, scheduler_output, model_runner_output):
        ready = perf_counter_ns()
        batch = scheduler_output
        refs = [
            (self.requests[rid], u) for rid, u in batch.num_scheduled_tokens.items()
        ]
        result = super().update_from_output(batch, model_runner_output)
        end = perf_counter_ns()
        if refs:
            details = batch.iteration_details
            w = details.scheduled_workload
            # These synthetic requests never resume. A prefill ends at or before
            # the original prompt, even when this chunk produces the first token.
            terms = [
                (r.num_computed_tokens - u, u)
                for r, u in refs
                if r.num_computed_tokens <= r.num_prompt_tokens
            ]
            if (
                sum(u for _, u in terms) != details.num_ctx_tokens
                or batch.preempted_req_ids
            ):
                raise RuntimeError("Unexpected preemption or phase in validation")
            graph = model_runner_output.cudagraph_stats
            row = dict(
                step=self.step_number,
                phase=refs[0][0].sampling_params.extra_args["phase"],
                kind=("mixed" if details.num_generation_requests else "prefill")
                if terms
                else "decode",
                c=w.sum_prefill_kv_tokens,
                p=details.num_ctx_tokens,
                a=sum(u * (c + u / 2) for c, u in terms),
                d=details.num_generation_requests,
                k=w.sum_decode_kv_tokens,
                prefills=terms,
                graph=graph.runtime_mode if graph else None,
                padded=graph.num_padded_tokens if graph else None,
                schedule_ms=(self.scheduled - self.start) / 1e6,
                exec_ms=(ready - self.scheduled) / 1e6,
                update_ms=(end - ready) / 1e6,
                core_ms=(end - self.start) / 1e6,
            )
            self.pending.append(row)
            self.step_number += 1
        for rec in model_runner_output.iteration_records:
            if rec.is_dummy:
                raise RuntimeError("Unexpected dummy iteration in single-GPU run")
            self.pending.append(
                dict(
                    index=rec.iteration_index,
                    elapsed=rec.elapsed_ms,
                    p=rec.num_ctx_tokens,
                    d=rec.num_generation_requests,
                    c=rec.scheduled_workload.sum_prefill_kv_tokens,
                    k=rec.scheduled_workload.sum_decode_kv_tokens,
                )
            )
        if not self.running and self.pending:
            with self.path.open("a") as f:
                for item in self.pending:
                    f.write(json.dumps(item) + "\n")
            self.pending.clear()
        return result


def join_steps(path, cpu):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    steps = [e for e in events if "step" in e]
    for row in steps:
        row["gpu_ms"] = None
    for e in events:
        if "index" not in e:
            continue
        i = e["index"]
        row = steps[i]
        if (
            row["step"] != i
            or row["gpu_ms"] is not None
            or any(e[k] != row[k] for k in ("p", "d", "c", "k"))
        ):
            raise ValueError(f"GPU timing mismatch at step {i}")
        row["gpu_ms"] = e["elapsed"]
    measured = [row for row in steps if row["phase"] == "measure"]
    if {row["kind"] for row in measured} != {"prefill", "decode", "mixed"}:
        raise ValueError("Validation did not exercise all three batch types")
    if not cpu and not all(
        r["gpu_ms"] and math.isfinite(r["gpu_ms"]) and r["gpu_ms"] > 0 for r in measured
    ):
        raise ValueError("Missing or invalid CUDA events on measured engine steps")
    return steps


async def requests(engine, cpu, quick):
    block = engine.vllm_config.cache_config.block_size
    rng = random.Random(42)
    rows = []

    def prompt(length):
        return rng.choices(range(50, 700), k=length)

    async def send(name, ids, count, phase, expected_hit=None):
        expected = rng.choices(range(720, 960), k=count)
        params = SamplingParams(
            max_tokens=count,
            trace_decode_token_ids=expected,
            detokenize=False,
            extra_args={"phase": phase},
            output_kind=RequestOutputKind.DELTA,
        )
        tokens, first, hit = [], None, None
        start = perf_counter_ns()
        async for out in engine.generate(tokens_input(ids), params, name):
            if out.num_cached_tokens is not None:
                hit = out.num_cached_tokens
            for part in out.outputs:
                tokens.extend(part.token_ids)
            if tokens and first is None:
                first = perf_counter_ns()
        stop = perf_counter_ns()
        if tokens != expected or (expected_hit is not None and hit != expected_hit):
            raise ValueError(
                f"{name}: output {len(tokens)}/{count}, APC {hit}/{expected_hit}"
            )
        rows.append(
            dict(
                name=name,
                phase=phase,
                prompt=len(ids),
                output=count,
                hit=hit,
                ttft_ms=(first - start) / 1e6,
                total_ms=(stop - start) / 1e6,
            )
        )

        bar.set_postfix_str(name, refresh=False)
        bar.update()

    async def wave(label, phase, lengths, n):
        # Long prompts keep prefilling while shorter ones begin to decode.
        await asyncio.gather(
            *(
                send(f"{label}-{i}", prompt(length), n, phase)
                for i, length in enumerate(lengths)
            )
        )

    warm = (64, 256) if cpu else (2048, 4096, 6144, 8192)
    short = (64, 256, 384, 512) if cpu else (4096, 8192, 12288, 16384)
    long = () if quick or cpu else (32768, 65536, 81920, 98304)
    total = len(warm) + len(short) + len(long) + 4  # cold, repeat, extend, drain
    with tqdm(total=total, desc="AsyncLLM", unit="req", dynamic_ncols=True) as bar:
        await wave("warm", "warmup", warm, 24)
        if not await engine.reset_prefix_cache():
            raise RuntimeError("APC reset failed")
        base = prompt(4 * block if cpu else (8192 if quick else 65536))
        await send("cold", base, 24, "measure", 0)
        await send("repeat", base, 24, "measure", len(base) - block)
        await send("extend", base + prompt(block * 4), 24, "measure", len(base))
        if not await engine.reset_prefix_cache():
            raise RuntimeError("APC reset failed")
        await wave("short", "measure", short, 64)
        if long:
            if not await engine.reset_prefix_cache():
                raise RuntimeError("APC reset failed")
            await wave("long", "measure", long, 192)
        # The worker returns completed events with a later output.
        await send("drain", prompt(block), 4, "drain")
    return rows


async def run_engine(out, model_path, quick, cpu=False):
    with TemporaryDirectory() as tmp:
        if cpu:
            from transformers import Qwen3Config

            Qwen3Config(
                architectures=["Qwen3ForCausalLM"],
                vocab_size=1024,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=64,
                max_position_embeddings=1024,
            ).save_pretrained(tmp)
            model_path = tmp
        raw = out / "iterations.jsonl"
        args = AsyncEngineArgs(
            model=str(model_path),
            generation_config="vllm",
            load_format="dummy" if cpu else "auto",
            dtype="float32" if cpu else "bfloat16",
            max_model_len=1024 if cpu else MAX_LEN,
            block_size=32 if cpu else BLOCK,
            max_num_seqs=SEQS,
            max_num_batched_tokens=128 if cpu else BUDGET,
            kv_cache_memory_bytes=(32 << 20) if cpu else None,
            num_gpu_blocks_override=None if cpu else BLOCKS,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            enable_trace_replay=True,
            enable_logging_iteration_details=True,
            cudagraph_metrics=not cpu,
            enforce_eager=cpu,
            async_scheduling=False,
            skip_tokenizer_init=True,
            disable_log_stats=False,
            scheduler_cls="calibration.engine.TimedScheduler",
            additional_config={"calibration_file": str(raw.resolve())},
            seed=42,
        )
        engine = AsyncLLM.from_engine_args(args)
        try:
            cfg = engine.vllm_config
            cache = cfg.cache_config
            if not cpu and (
                not cfg.gpu_iteration_timing
                or cache.num_gpu_blocks != BLOCKS
                or cache.block_size != BLOCK
            ):
                raise RuntimeError(
                    f"Unexpected engine timing or KV configuration: {cache}"
                )
            rows = await requests(engine, cpu, quick)
        finally:
            engine.shutdown()
        steps = join_steps(raw, cpu)
        report = dict(
            cpu_smoke=cpu,
            blocks=cache.num_gpu_blocks,
            block_size=cache.block_size,
            requests=rows,
            steps=steps,
        )
        (out / ("cpu_smoke.json" if cpu else "engine.json")).write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        print(f"Validated {len(rows)} exact outputs and {len(steps)} engine steps.")
