# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import csv
import json
from dataclasses import replace

import pytest
from replay.cache import simulate
from replay.report import run_sweep, summarize
from workload import WorkloadRequest, WorkloadSession
from workload.generator import generate_plan
from workload.plan import PlanConfig, ReplayPlan, TokenConfig, Window


def make_plan(*intervals, size=16, sharing="pool"):
    """Each interval is one independent session sharing the configured block domain."""
    roots = []
    for i, (start, end, blocks, output) in enumerate(intervals):
        req = WorkloadRequest(
            step=0,
            turn_id=0,
            trigger="user",
            start_ms=start,
            end_ms=end,
            model="m",
            input_len=len(blocks) * size,
            output_len=output,
            block_ids=list(blocks),
            tool_count=0,
        )
        roots.append(
            WorkloadSession(
                "fixture", "week", str(i), start, end, size, "observed", [req]
            )
        )
    config = PlanConfig(
        dataset="fixture",
        model="m",
        provider=None,
        max_model_len=4096,
        windows=(Window(0, max(r.end_ms for r in roots) + 1),),
        tokens=TokenConfig(1, 100, 200),
        sharing=sharing,
    )
    return generate_plan(roots, config)


@pytest.mark.parametrize("size", [8, 16, 32])
def test_finish_precedes_arrival_and_inflight_cold_copies_remain_private(size):
    first = [1, 2]
    longer = first + [3]
    plan = make_plan((0, 2, first, 1), (1, 3, first, 1), (2, 4, longer, 1), size=size)
    # The new arrival reuses the first copy while the second remains active.
    peak = (len(first) + len(longer)) * size
    a, b, c = simulate(plan, peak).rows
    assert a["hit"] == b["hit"] == b["eligible"] == 0
    assert c["hit"] == c["eligible"] == a["input_len"]
    assert c["active_tokens"] == peak
    failed = simulate(plan, peak - 1)
    assert failed.failure["required_tokens"] == peak
    assert failed.failure["request_id"] == c["request_id"]


def test_referenced_blocks_are_shared_and_survive_one_release():
    plan = make_plan(
        (0, 1, [1, 2], 1), (1, 4, [1, 2, 3], 1), (2, 5, [1, 2, 4], 1), (4, 6, [9], 1)
    )
    size = plan.requests[0].block_size
    seed, first, second, unrelated = simulate(plan, 4 * size).rows
    assert first["hit"] == second["hit"] == seed["input_len"]
    assert second["active_tokens"] == unrelated["active_tokens"] == 4 * size
    assert unrelated["evicted_blocks"] == 1


def test_domain_branch_identity_and_last_block_limit():
    plan = make_plan(
        (0, 1, [1, 2, 3], 1),
        (1, 2, [1, 2, 3], 1),
        (2, 3, [4, 2, 3, 5], 1),
        (3, 4, [1, 2, 3, 5], 1),
    )
    size = plan.requests[0].block_size
    cold, repeat, fork, back = simulate(plan, 12 * size).rows
    assert repeat["hit"] == cold["input_len"] - size
    assert repeat["initial_prefill"] == size
    assert fork["eligible"] == fork["hit"] == 0
    assert back["hit"] == cold["input_len"]
    isolated = make_plan((0, 1, [1, 2], 1), (1, 2, [1, 2, 3], 1), sharing="session")
    assert simulate(isolated, 5 * size).rows[-1]["eligible"] == 0


def test_lru_reclaims_suffix_and_infinite_reference_survives_eviction():
    plan = make_plan(
        (0, 1, [1, 2, 3], 1), (1, 2, [4, 5, 6], 1), (2, 3, [1, 2, 3, 7], 1)
    )
    size = plan.requests[0].block_size
    rid = plan.requests[-1].request_id
    plan.labels[rid] = replace(plan.labels[rid], trigger="tool")
    result = simulate(plan, 4 * size)
    first, competing, back = result.rows
    assert competing["evicted_blocks"] == 2
    assert back["hit"] == size
    assert back["eligible"] == first["input_len"]
    assert back["history_loss"] == competing["evicted_blocks"] * size
    assert back["initial_prefill"] == back["history_loss"] + size
    summary = summarize(result)
    assert summary["tool_loss_p99"] == summary["worst_1pct_avg"] == back["history_loss"]


def test_last_sample_and_uncached_tail_slot_have_different_lifetimes():
    size = 16
    plan = make_plan((0, 1, [1], size), (1, 2, [2], 1), (2, 3, [1, 3], 1), size=size)
    first, second, back = simulate(plan, 2 * size).rows
    assert first["active_tokens"] == 2 * size
    assert second["evicted_blocks"] == 0
    assert back["hit"] == size
    plan.requests[0].output_len += 1
    assert simulate(plan, 2 * size).rows[1]["evicted_blocks"] == 1


def test_source_clock_ignores_dependencies_and_keeps_plan_order():
    plan = make_plan((0, 2, [1], 1), (0, 1, [1], 1), (1_000_000, 1_000_001, [1, 2], 1))
    a, b, c = plan.requests
    c.dependencies = {a.request_id: 0}
    c.release_ms = None
    rows = simulate(plan, 4 * a.block_size).rows
    assert [r["request_id"] for r in rows] == [a.request_id, b.request_id, c.request_id]
    assert rows[-1]["arrival_ms"] == c.arrival_ms
    assert rows[-1]["finish_ms"] == c.arrival_ms + c.source_duration_ms
    assert rows[-1]["hit"] == a.input_len


def test_sweep_keeps_phases_separate_and_reports_only_complete_runs(tmp_path):
    plan = make_plan((0, 1, [1, 2], 1), (1, 2, [1, 2, 3], 1), (2, 3, [4, 5, 6], 1))
    a, b, c = plan.requests
    for r, phase in zip([a, b, c], ["warmup", "measure", "drain"]):
        plan.labels[r.request_id] = replace(
            plan.labels[r.request_id], phase=phase, trigger="tool"
        )
    plan.save(tmp_path / "plan")
    out = tmp_path / "results"
    small = b.input_len - 1
    large = b.input_len + 1
    report = run_sweep(ReplayPlan.load(tmp_path / "plan"), [small, large], out)
    assert json.loads((out / "summary.json").read_bytes()) == report
    failed, ok = report["runs"]
    assert failed["status"] == "infeasible" and "tool_loss" not in failed
    assert not (out / f"requests-{small}.csv").exists()
    assert ok["usable_tokens"] == b.input_len
    assert ok["tool_returns"] == ok["measured"] == 1
    assert ok["tool_loss"] == ok["tool_loss_p99"] == 0
    assert ok["all_measured_hits"] == a.input_len
    assert ok["evicted_blocks"] == 0
    with (out / f"requests-{large}.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["phase"] for r in rows] == ["warmup", "measure", "drain"]
    assert int(rows[-1]["evicted_blocks"]) > 0
    assert ok == summarize(simulate(plan, large))
    with pytest.raises(FileExistsError):
        run_sweep(plan, [large], out)


def test_no_returns_and_invalid_intervals(tmp_path):
    plan = make_plan((0, 1, [1], 1))
    size = plan.requests[0].block_size
    assert summarize(simulate(plan, size))["tool_loss_p99"] is None
    with pytest.raises(ValueError, match="one block"):
        simulate(plan, size - 1)
    plan.requests[0].source_duration_ms = 0
    with pytest.raises(ValueError, match="duration"):
        run_sweep(plan, [size], tmp_path / "out")
    assert not (tmp_path / "out").exists()
