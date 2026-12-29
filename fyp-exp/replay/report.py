# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep full request diagnostics and aggregate the P3 measurement cohort only."""

from __future__ import annotations

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import msgspec
from workload.plan import ReplayPlan

from .cache import CacheResult, simulate

if TYPE_CHECKING:
    from .scheduler import ScheduleOptions


def summarize(result: CacheResult) -> dict:
    size = result.block_size
    summary = {
        "capacity_tokens": result.capacity_tokens,
        "usable_tokens": result.capacity_tokens // size * size,
        "block_size": size,
    }
    if result.failure is not None:
        return {**summary, "status": "infeasible", **result.failure}

    measured = [r for r in result.rows if r["phase"] == "measure"]
    loss = sorted(
        (r["history_loss"] for r in measured if r["trigger"] == "tool"), reverse=True
    )
    worst = (len(loss) + 99) // 100
    if result.scheduler_stats is None:
        summary["active_peak"] = max(r["active_tokens"] for r in result.rows)
        summary["evicted_blocks"] = sum(r["evicted_blocks"] for r in measured)
    else:
        summary.update(result.scheduler_stats)
        summary["preempted_requests"] = sum(r["preemptions"] > 0 for r in measured)
        summary["chunked_requests"] = sum(r["partial_prefills"] > 0 for r in measured)
        for key in (
            "prefill_steps",
            "prompt_work",
            "decode_work",
            "preemptions",
            "resumes",
            "resume_hits",
            "preemption_restore",
            "preemption_recompute",
            "repeated_prompt",
            "repeated_decode",
        ):
            summary[key] = sum(r[key] for r in measured)
    return {
        **summary,
        "status": "ok",
        "measured": len(measured),
        "all_measured_hits": sum(r["hit"] for r in measured),
        "history_loss": sum(r["history_loss"] for r in measured),
        "initial_prefill": sum(r["initial_prefill"] for r in measured),
        "tool_returns": len(loss),
        "tool_eligible": sum(r["eligible"] for r in measured if r["trigger"] == "tool"),
        "tool_loss": sum(loss),
        "tool_nonzero": sum(v > 0 for v in loss),
        "tool_ge32k": sum(v >= 32768 for v in loss),
        # Nearest-rank P99 in descending order, including zero losses.
        "tool_loss_p99": loss[len(loss) // 100] if loss else None,
        "worst_1pct_avg": sum(loss[:worst]) / worst if worst else None,
    }


def run_sweep(
    plan: ReplayPlan,
    capacities: list[int],
    output: Path,
    *,
    scheduling: ScheduleOptions | None = None,
) -> dict:
    """Run each capacity independently and publish the complete sweep together."""
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if not capacities or len(set(capacities)) != len(capacities):
        raise ValueError("Specify one or more distinct token capacities")
    backend = {"backend": "cache", "clock": "source_intervals"}
    if scheduling is not None:
        from .scheduler import simulate_scheduler

        priced = scheduling.prefill_alpha or scheduling.prefill_beta
        backend = {
            "backend": "scheduler",
            "clock": "prefill_cost" if priced else "fixed_step",
            "scheduling": scheduling,
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp)
        for capacity in capacities:
            result = (
                simulate(plan, capacity)
                if scheduling is None
                else simulate_scheduler(plan, capacity, scheduling)
            )
            runs.append(summarize(result))
            if result.failure is not None:
                continue
            with (path / f"requests-{capacity}.csv").open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(result.rows[0]))
                writer.writeheader()
                writer.writerows(result.rows)
        report = {
            **backend,
            "policy": "vllm_default",
            "plan_config": plan.config,
            "shift_ms": plan.shift_ms,
            "runs": runs,
        }
        encoded = msgspec.json.encode(report)
        (path / "summary.json").write_bytes(msgspec.json.format(encoded))
        path.rename(output)
    return msgspec.json.decode(encoded)
