# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep full request diagnostics and aggregate the P3 measurement cohort only."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import msgspec
from workload.plan import ReplayPlan

from .cache import CacheResult, simulate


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
    return {
        **summary,
        "status": "ok",
        "active_peak": max(r["active_tokens"] for r in result.rows),
        "measured": len(measured),
        "all_measured_hits": sum(r["hit"] for r in measured),
        "history_loss": sum(r["history_loss"] for r in measured),
        "initial_prefill": sum(r["initial_prefill"] for r in measured),
        "evicted_blocks": sum(r["evicted_blocks"] for r in measured),
        "tool_returns": len(loss),
        "tool_eligible": sum(r["eligible"] for r in measured if r["trigger"] == "tool"),
        "tool_loss": sum(loss),
        "tool_nonzero": sum(v > 0 for v in loss),
        "tool_ge32k": sum(v >= 32768 for v in loss),
        # Nearest-rank P99 in descending order, including zero losses.
        "tool_loss_p99": loss[len(loss) // 100] if loss else None,
        "worst_1pct_avg": sum(loss[:worst]) / worst if worst else None,
    }


def run_sweep(plan: ReplayPlan, capacities: list[int], output: Path) -> dict:
    """Run each capacity independently and publish the complete sweep together."""
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if not capacities or len(set(capacities)) != len(capacities):
        raise ValueError("Specify one or more distinct token capacities")
    output.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp)
        for capacity in capacities:
            result = simulate(plan, capacity)
            runs.append(summarize(result))
            if result.failure is not None:
                continue
            with (path / f"requests-{capacity}.csv").open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(result.rows[0]))
                writer.writeheader()
                writer.writerows(result.rows)
        report = {
            "backend": "cache",
            "clock": "source_intervals",
            "policy": "vllm_default",
            "plan_config": plan.config,
            "shift_ms": plan.shift_ms,
            "runs": runs,
        }
        encoded = msgspec.json.encode(report)
        (path / "summary.json").write_bytes(msgspec.json.format(encoded))
        path.rename(output)
    return msgspec.json.decode(encoded)
