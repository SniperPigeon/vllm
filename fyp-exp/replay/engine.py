# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-card synchronous vLLM with concurrent, causally released P3 requests."""

import asyncio
import csv
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from service_time import gpu_ms
from workload.plan import ReplayPlan
from workload.tokens import TokenMapper

import vllm
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.inputs import tokens_input
from vllm.sampling_params import RequestOutputKind
from vllm.utils.system_utils import set_env_var
from vllm.v1.core.eviction import RoundRobin, TieredRoundRobin
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.async_llm import AsyncLLM

from .cache import _History
from .events import ArrivalQueue
from .report import _percentile, _worst_1pct_avg

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


class ObservedScheduler(Scheduler):
    """Buffer admission, preemption and prefill shape records until idle."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cache = self.vllm_config.cache_config
        if (
            self.kv_cache_config.eviction_policy != cache.eviction_policy
            or self.kv_cache_config.num_blocks != cache.num_gpu_blocks_override
        ):
            raise RuntimeError("Policy or block budget did not reach the scheduler")
        index = self.kv_cache_manager.block_pool.prefix_index
        if (
            type(index)
            is not {"lru": type(None), "rr": RoundRobin, "tiered_rr": TieredRoundRobin}[
                cache.eviction_policy
            ]
        ):
            raise RuntimeError("Unexpected eviction index")
        self.trace = Path(os.environ["FYP_REPLAY_TRACE"])
        self.pending = []
        self.prefill_steps = []
        self.step_id = 0
        self.peak = self.busy_ns = self.queued_ns = 0
        self.queued_at = {}

    def add_request(self, request):
        super().add_request(request)
        self.queued_at[request.request_id] = time.monotonic_ns()

    def schedule(self, *args, **kwargs):
        self.step_start = time.monotonic_ns()
        batch = super().schedule(*args, **kwargs)
        self.backlog = bool(self.waiting)
        for rid in batch.preempted_req_ids or ():
            extra = self.requests[rid].sampling_params.extra_args
            if extra:
                self.pending.append([extra["rid"], -1])
        chunks, decode = [], []
        for rid, count in batch.num_scheduled_tokens.items():
            req = self.requests[rid]
            if not req.sampling_params.extra_args:
                continue
            end = req.num_computed_tokens
            start = end - count
            key = req.sampling_params.extra_args["rid"]
            if (
                start >= req.num_prompt_tokens
                and count == 1
                and not req.is_prefill_chunk
                and all(new.req_id != rid for new in batch.scheduled_new_reqs)
            ):
                decode.append(start)
                continue
            chunks.append((key, start, count))
            if start >= req.num_prompt_tokens:
                continue
            self.pending.append(
                [
                    key,
                    start,
                    min(end, req.num_prompt_tokens),
                    self.queued_at[rid],
                    self.step_start,
                ]
            )
        self.batch_shape = (chunks, decode)
        pool = self.kv_cache_manager.block_pool
        self.peak = max(self.peak, pool.num_gpu_blocks - 1 - pool.get_num_free_blocks())
        return batch

    def update_from_output(self, scheduler_output, model_runner_output):
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        if scheduler_output.total_num_scheduled_tokens:
            elapsed = time.monotonic_ns() - self.step_start
            self.step_id += 1
            chunks, decode = self.batch_shape
            if chunks:
                self.prefill_steps.append(
                    (self.step_id, self.step_start, elapsed, chunks, decode)
                )
            self.busy_ns += elapsed
            if self.backlog:
                self.queued_ns += elapsed
        if not self.running:
            if self.pending:
                with self.trace.open("a") as stream:
                    stream.write(
                        json.dumps(
                            [
                                self.peak,
                                self.busy_ns,
                                self.queued_ns,
                                self.pending,
                                self.prefill_steps,
                            ]
                        )
                        + "\n"
                    )
                self.pending.clear()
                self.prefill_steps.clear()
            self.peak = self.busy_ns = self.queued_ns = 0
        return outputs


async def submit(engine, name, payload, due, epoch, warm=False):
    expected = payload.trace_decode_token_ids
    params = SamplingParams(
        max_tokens=len(expected),
        trace_decode_token_ids=expected,
        output_kind=RequestOutputKind.DELTA,
        detokenize=False,
        extra_args=None if warm else {"rid": name},
    )
    tokens, hit, first = [], None, None
    prompt = tokens_input(payload.prompt_token_ids)
    start = time.monotonic_ns()
    async for item in engine.generate(prompt, params, name):
        if hit is None and item.num_cached_tokens is not None:
            hit = item.num_cached_tokens
        for part in item.outputs:
            tokens.extend(part.token_ids)
        if tokens and first is None:
            first = time.monotonic_ns()
    finish = time.monotonic_ns()
    if tokens != expected or hit is None or first is None:
        raise RuntimeError(f"{name}: incomplete output or missing APC counters")
    return dict(
        request_id=name,
        arrival_ms=due,
        submit_ms=(start - epoch) / 1e6,
        first_token_ms=(first - epoch) / 1e6,
        finish_ms=(finish - epoch) / 1e6,
        num_cached_tokens=hit,
        preemptions=0,
        prompt_work=0,
        attention_work=0.0,
        prefill_steps=0,
        output_len=len(tokens),
    )


async def drive(engine, plan, payloads):
    queue = ArrivalQueue(plan.requests)
    rows = {}
    epoch = time.monotonic_ns()
    active = set()
    try:
        while active or queue.next_ms is not None:
            for due, req in queue.arrivals((time.monotonic_ns() - epoch) / 1e6):
                rid = req.request_id
                active.add(
                    asyncio.create_task(
                        submit(engine, rid, payloads.pop(rid), due, epoch)
                    )
                )
            delay = None
            if queue.next_ms is not None:
                delay = max(
                    0, queue.next_ms / 1000 - (time.monotonic_ns() - epoch) / 1e9
                )
            if not active:
                await asyncio.sleep(delay)
                continue
            done, _ = await asyncio.wait(
                active, timeout=delay, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                row = task.result()
                active.remove(task)
                rid = row["request_id"]
                rows[rid] = row
                queue.complete(rid, row["finish_ms"])
                if len(rows) % 25 == 0 or len(rows) == len(plan.requests):
                    print(
                        f"Completed {len(rows)}/{len(plan.requests)} requests",
                        flush=True,
                    )
    finally:
        for task in active:
            task.cancel()
        await asyncio.gather(*active, return_exceptions=True)
    if len(rows) != len(plan.requests):
        raise RuntimeError("Incomplete plan")
    return epoch, rows


def annotate(plan, trace, epoch, rows):
    """Rebuild unlimited prompt history offline in this run's publication order."""
    requests = {r.request_id: r for r in plan.requests}
    history = _History()
    paths = {}
    seen = set()
    peak = busy = queued_ns = 0
    size = plan.requests[0].block_size
    batches = []
    for line in trace.read_text().splitlines():
        blocks, busy_span, queued_span, events, steps = json.loads(line)
        for step, start_ns, elapsed, chunks, ds in steps:
            queries = [(c, u) for _, c, u in chunks]
            batches.append(
                dict(
                    step=step,
                    start_ms=(start_ns - epoch) / 1e6,
                    core_ms=elapsed / 1e6,
                    chunks=chunks,
                    decode_contexts=ds,
                    predicted_gpu_ms=gpu_ms("hinge_gap", queries, ds),
                    isolated_prefill_ms=gpu_ms("hinge_gap", queries, []),
                )
            )
        busy += busy_span
        queued_ns += queued_span
        peak = max(peak, blocks * size)
        for rid, start, *rest in events:
            row = rows[rid]
            if start < 0:
                row["preemptions"] += 1
                continue
            end, queued, admitted = rest
            row["prompt_work"] += end - start
            row["attention_work"] += (end * end - start * start) / 2
            row["prefill_steps"] += 1
            if rid not in paths:
                req = requests[rid]
                path = paths[rid] = history.path(req, publish=True)
                cap = (req.input_len - 1) // size
                eligible = (
                    next(
                        (i for i, key in enumerate(path[:cap]) if key not in seen), cap
                    )
                    * size
                )
                if start > eligible or start != row["num_cached_tokens"]:
                    raise ValueError(
                        f"Admission mismatch for {rid}, H={start}, E={eligible}"
                    )
                label = plan.labels[rid]
                row.update(
                    phase=label.phase,
                    session_id=req.session_id,
                    turn_id=req.turn_id,
                    trigger=label.trigger,
                    input_len=req.input_len,
                    eligible=eligible,
                    hit=start,
                    history_loss=eligible - start,
                    initial_prefill=req.input_len - start,
                    enqueue_ms=(queued - epoch) / 1e6,
                    admit_ms=(admitted - epoch) / 1e6,
                    wait_ms=(admitted - queued) / 1e6,
                    frontend_ms=(queued - epoch) / 1e6 - row["submit_ms"],
                    pre_admit_ms=(admitted - epoch) / 1e6 - row["arrival_ms"],
                    post_admit_ms=row["first_token_ms"] - (admitted - epoch) / 1e6,
                    lag_ms=row["submit_ms"] - row["arrival_ms"],
                    ttft_ms=row["first_token_ms"] - row["arrival_ms"],
                    driver_ttft_ms=row["first_token_ms"] - row["submit_ms"],
                )
            seen.update(paths[rid][start // size : end // size])
    if paths.keys() != rows.keys():
        raise RuntimeError("Missing admission events")
    return peak, busy / 1e6, queued_ns / 1e6, batches


async def run_engine(
    plan: ReplayPlan, capacity: int, policy: str, out: Path, model=None, cpu=False
):
    plan.validate()
    size = plan.requests[0].block_size
    if (
        size != (32 if cpu else 16)
        or capacity % size
        or capacity < plan.config.max_model_len
    ):
        raise ValueError("Align plan and capacity with the backend block size")
    if model and not Path(model).is_dir():
        raise ValueError("Expected a local model snapshot")
    if not cpu:
        from vllm.platforms import current_platform

        if not current_platform.is_cuda():
            raise RuntimeError("Real P3 replay requires CUDA")
    engine_model = model or MODEL
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as tmp:
        if cpu:
            from transformers import Qwen3Config

            Qwen3Config(
                architectures=["Qwen3ForCausalLM"],
                vocab_size=plan.config.tokens.stop,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=64,
                max_position_embeddings=plan.config.max_model_len,
            ).save_pretrained(tmp)
            engine_model = tmp
        trace = Path(tmp) / "admissions.jsonl"
        args = AsyncEngineArgs(
            model=engine_model,
            revision=None if model or cpu else REVISION,
            load_format="dummy" if cpu else "auto",
            dtype="float32" if cpu else "bfloat16",
            generation_config="vllm",
            skip_tokenizer_init=True,
            enforce_eager=cpu,
            block_size=size,
            kv_cache_memory_bytes=(32 << 20) if cpu else None,
            num_gpu_blocks_override=capacity // size + 1,
            eviction_policy=policy,
            enable_trace_replay=True,
            enable_prefix_caching=True,
            async_scheduling=False,
            enable_chunked_prefill=True,
            max_num_seqs=4,
            max_num_batched_tokens=128 if cpu else 2048,
            max_model_len=plan.config.max_model_len,
            scheduler_cls="replay.engine.ObservedScheduler",
            disable_log_stats=True,
            seed=42,
        )
        # A per-run path in additional_config would invalidate the compile cache.
        with set_env_var("FYP_REPLAY_TRACE", str(trace)):
            engine = AsyncLLM.from_engine_args(args)
        try:
            cache = engine.vllm_config.cache_config
            if cache.num_gpu_blocks != capacity // size + 1 or cache.block_size != size:
                raise RuntimeError("Effective KV budget differs from plan")
            mapper = TokenMapper(plan.config)
            payloads = {r.request_id: mapper.materialize(r) for r in plan.requests}
            warm = []
            for i, req in enumerate(plan.requests[:4]):
                item = mapper.materialize(req)
                item.prompt_token_ids = item.prompt_token_ids[
                    : (i + 1) * args.max_num_batched_tokens
                ]
                item.trace_decode_token_ids = item.trace_decode_token_ids[:16]
                warm.append(submit(engine, f"warm-{i}", item, 0, 0, True))
            await asyncio.gather(*warm)
            if not await engine.reset_prefix_cache():
                raise RuntimeError("Warmup reset failed")
            epoch, rows = await drive(engine, plan, payloads)
        finally:
            engine.shutdown()
        (out / "events.jsonl").write_bytes(trace.read_bytes())
        peak, busy, queued, batches = annotate(plan, trace, epoch, rows)
    with (out / "prefill_steps.jsonl").open("x") as f:
        for batch in batches:
            f.write(json.dumps(batch) + "\n")
    with (out / "requests.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows[r.request_id] for r in plan.requests)
    measured = [r for r in rows.values() if r["phase"] == "measure"]
    summary = dict(
        policy=policy,
        status="ok",
        prediction_clock="hinge_gap",
        prefill_batches=len(batches),
        mixed_batches=sum(bool(b["decode_contexts"]) for b in batches),
        max_model_len=plan.config.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        version=vllm.__version__,
        revision=REVISION if not cpu and not model else None,
        gpu_blocks=cache.num_gpu_blocks,
        busy_ms=busy,
        queued_ms=queued,
        capacity_tokens=capacity,
        active_peak=peak,
        block_size=size,
        model="dummy" if cpu else engine_model,
        source=vllm.__file__,
        completed=len(rows),
        measured=len(measured),
        wall_ms=max(r["finish_ms"] for r in rows.values()),
    )
    summary["history_worst_1pct_avg"] = _worst_1pct_avg(
        sorted(r["history_loss"] for r in measured)
    )
    summary["busy_pct"] = 100 * busy / summary["wall_ms"]
    summary["queued_pct"] = 100 * queued / summary["wall_ms"]
    for key in (
        "history_loss",
        "eligible",
        "hit",
        "preemptions",
        "prompt_work",
        "attention_work",
    ):
        summary[key] = sum(r[key] for r in measured)
    for key in ("wait", "ttft", "driver_ttft", "lag", "history_loss"):
        values = sorted(
            r[key if key == "history_loss" else key + "_ms"] for r in measured
        )
        for p in (50, 95, 99):
            suffix = "" if key == "history_loss" else "_ms"
            summary[f"{key}_p{p}{suffix}"] = _percentile(values, p)
        if key == "ttft":
            summary["ttft_worst_1pct_avg_ms"] = _worst_1pct_avg(values)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
