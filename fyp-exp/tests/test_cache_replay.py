# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import csv
import json
import math
from dataclasses import replace

import pytest
from replay.cache import simulate
from replay.report import run_sweep, summarize
from replay.scheduler import ScheduleOptions, simulate_scheduler
from service_time import CLOCKS, StepOverhead, gpu_ms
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
    return generate_plan(roots, plan_config(max(r.end_ms for r in roots), sharing))


def plan_config(end_ms, sharing="pool"):
    return PlanConfig(
        dataset="fixture",
        model="m",
        provider=None,
        max_model_len=4096,
        windows=(Window(0, end_ms + 1),),
        tokens=TokenConfig(1, 100, 200),
        cohort="all",
        sharing=sharing,
    )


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
    isolated = make_plan((0, 1, [1, 2], 1), (1, 2, [1, 2, 3], 1), sharing="disabled")
    assert simulate(isolated, 5 * size).rows[-1]["eligible"] == 0


@pytest.mark.parametrize("trigger", ["user", "tool"])
def test_lru_reclaims_suffix_and_infinite_reference_survives_eviction(trigger):
    plan = make_plan(
        (0, 1, [1, 2, 3], 1), (1, 2, [4, 5, 6], 1), (2, 3, [1, 2, 3, 7], 1)
    )
    size = plan.requests[0].block_size
    rid = plan.requests[-1].request_id
    plan.labels[rid] = replace(plan.labels[rid], trigger=trigger)
    result = simulate(plan, 4 * size)
    first, competing, back = result.rows
    assert competing["evicted_blocks"] == 2
    assert back["hit"] == size
    assert back["eligible"] == first["input_len"]
    assert back["history_loss"] == competing["evicted_blocks"] * size
    assert back["initial_prefill"] == back["history_loss"] + size
    summary = summarize(result)
    assert (
        summary["history_loss"] == summary["history_loss_p99"] == back["history_loss"]
    )
    assert summary["history_worst_1pct_avg"] == back["history_loss"]
    tool_loss = back["history_loss"] if trigger == "tool" else None
    assert summary["tool_loss_p99"] == summary["worst_1pct_avg"] == tool_loss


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
    c.predecessor_id = a.request_id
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


@pytest.mark.parametrize("policy", ["lru", "rr", "tiered_rr"])
@pytest.mark.parametrize("scheduled", [False, True])
def test_decode_growth_and_bulk_reservation_evict_the_same_suffix(
    policy, scheduled, tmp_path
):
    size = 16
    quantum = 1024 // size
    length = quantum + 3
    # One input block plus a decode long enough to cross the rotation boundary.
    decode = quantum * size + 2
    pressure = 1 + math.ceil((decode - 1) / size)
    first = [1] * length
    # Only the first history is over 30 seconds old during the pressure request.
    start = 31_000
    plan = make_plan(
        (0, 1, first, 1),
        (start - 100, start - 99, [2] * length, 1),
        (start, start + 1, [3], decode),
        (start + decode, start + decode + 1, first + [4], 1),
        size=size,
    )
    options = ScheduleOptions(step_ms=1, max_num_batched_tokens=2 * size)
    report = run_sweep(
        plan,
        [2 * size * length],
        tmp_path / "out",
        scheduling=options if scheduled else None,
        eviction_policy=policy,
    )
    assert report["policy"] == policy
    lost = quantum if policy == "rr" else pressure
    assert report["runs"][0]["history_loss"] == lost * size


@pytest.mark.parametrize("budget", [10, 16, 32, 64])
def test_chunk_budget_controls_first_output_and_decode(budget):
    plan = make_plan((100, 101, [1, 2, 3, 4], 5))
    req = plan.requests[0]
    options = ScheduleOptions(step_ms=2.5, max_num_batched_tokens=budget)
    run = simulate_scheduler(plan, req.input_len + req.block_size, options)
    (row,) = run.rows
    chunks = math.ceil(req.input_len / budget)
    assert row["prefill_steps"] == chunks
    assert row["partial_prefills"] == chunks - 1
    assert row["first_token_ms"] == req.arrival_ms + chunks * options.step_ms
    assert (
        row["finish_ms"]
        == row["first_token_ms"] + (req.output_len - 1) * options.step_ms
    )
    assert row["prompt_work"] == req.input_len
    assert row["decode_work"] == req.output_len - 1
    assert summarize(run)["max_batch_tokens"] <= budget


def test_native_preemption_reuses_surviving_prefix_and_counts_only_redone_tokens():
    plan = make_plan((0, 1, [1, 2], 4), (0, 1, [3, 4], 4))
    a, b = plan.requests
    capacity = a.input_len + b.input_len
    options = ScheduleOptions(step_ms=1, max_num_batched_tokens=capacity)
    run = simulate_scheduler(plan, capacity, options)
    first, victim = run.rows
    assert first["preemptions"] == 0
    assert victim["preemptions"] == victim["resumes"] == 1
    assert victim["resume_hits"] == b.input_len - b.block_size
    assert victim["history_loss"] == victim["hit"] == 0
    assert victim["preemption_recompute"] == b.input_len - victim["resume_hits"]
    assert (
        victim["prompt_work"]
        == victim["initial_prefill"] + victim["preemption_recompute"]
    )
    assert victim["decode_work"] == b.output_len - 1
    assert victim["resume_wait_ms"] > 0
    assert victim["finish_ms"] > first["finish_ms"]
    assert summarize(run)["active_peak"] == capacity
    # With one fewer block, full-input admission queues the second request.
    queued = simulate_scheduler(plan, capacity - b.block_size, options)
    arow, brow = queued.rows
    assert brow["admit_ms"] == arow["finish_ms"]
    assert summarize(queued)["preemptions"] == 0


@pytest.mark.parametrize("size", [4, 16])
def test_restore_includes_previously_hit_blocks_without_counting_them_twice(size):
    seed = [8, 9]
    plan = make_plan(
        (0, 1, seed, 1),
        (1, 2, [1, 2], size + 2),
        (1, 2, seed + [10], 4),
        size=size,
    )
    # The first decoder grows by two blocks, evicting one adopted and one
    # locally computed block from the victim.
    capacity = 5 * size
    options = ScheduleOptions(step_ms=1, max_num_batched_tokens=capacity)
    _, _, victim = simulate_scheduler(plan, capacity, options).rows
    assert victim["hit"] == len(seed) * size
    assert victim["resume_hits"] == victim["hit"] - size
    assert victim["preemption_restore"] == 2 * size
    assert victim["preemption_recompute"] == victim["repeated_prompt"] == size
    assert victim["repeated_decode"] == 0


def test_preemption_can_repeat_decode_positions_without_repeating_prompt():
    size = 16
    plan = make_plan((0, 1, [1], size + 2), (0, 1, [2], size + 2), size=size)
    capacity = 4 * size
    options = ScheduleOptions(step_ms=1, max_num_batched_tokens=capacity)
    run = simulate_scheduler(plan, capacity, options)
    _, victim = run.rows
    assert victim["resume_hits"] == victim["input_len"]
    assert victim["repeated_prompt"] == 0
    assert victim["preemption_recompute"] == victim["repeated_decode"] == size
    assert victim["decode_work"] == victim["output_len"] - 1 + size
    assert summarize(run)["repeated_decode"] == size


def test_chunks_publish_before_completion_and_full_resume_can_avoid_recompute():
    prefix = [1, 2, 3, 4]
    plan = make_plan((0, 1, prefix, 3), (0, 1, prefix, 3))
    req = plan.requests[0]
    capacity = req.input_len + 2 * req.block_size
    options = ScheduleOptions(step_ms=1, max_num_batched_tokens=capacity)
    run = simulate_scheduler(plan, capacity, options)
    first, other = run.rows
    assert other["admit_ms"] < first["finish_ms"]
    assert other["hit"] == other["eligible"] == req.input_len - req.block_size
    assert other["preemptions"] == 1
    assert other["resume_hits"] == req.input_len
    assert other["preemption_recompute"] == 0


def test_mixed_batches_and_sequence_limit():
    plan = make_plan((0, 1, [1, 2], 4), (1, 2, [3, 4, 5], 2))
    options = ScheduleOptions(
        step_ms=1, max_num_batched_tokens=plan.requests[0].input_len
    )
    capacity = sum(r.input_len + r.block_size for r in plan.requests)
    together = simulate_scheduler(plan, capacity, options)
    alone = simulate_scheduler(plan, capacity, replace(options, max_num_seqs=1))
    assert summarize(together)["mixed_steps"] > 0
    assert summarize(alone)["mixed_steps"] == 0
    assert together.rows[1]["wait_ms"] < alone.rows[1]["wait_ms"]


@pytest.mark.parametrize("step_ms", [1, 12])
def test_scheduler_moves_whole_chain_while_preserving_gaps_and_other_roots(step_ms):
    first = WorkloadRequest(
        step=0,
        turn_id=0,
        trigger="user",
        start_ms=0,
        end_ms=8,
        model="m",
        input_len=16,
        output_len=2,
        block_ids=[1],
        tool_count=1,
    )
    tool = replace(first, step=1, trigger="tool", start_ms=11, end_ms=19, tool_count=0)
    user = replace(first, step=2, turn_id=1, start_ms=32, end_ms=40, tool_count=0)
    session = WorkloadSession(
        "fixture", "week", "a", 0, user.end_ms, 16, "observed", [first, tool, user]
    )
    external = replace(user, step=0, turn_id=0, start_ms=2, end_ms=10)
    other = replace(session, session_id="b", start_ms=2, end_ms=10, requests=[external])
    plan = generate_plan([session, other], plan_config(user.end_ms))
    run = simulate_scheduler(
        plan, 4 * first.input_len, ScheduleOptions(step_ms=step_ms)
    )
    a, root, b, c = run.rows
    assert root["arrival_ms"] == external.start_ms
    assert b["arrival_ms"] == a["finish_ms"] + (tool.start_ms - first.end_ms)
    assert c["arrival_ms"] == b["finish_ms"] + (user.start_ms - tool.end_ms)
    assert (c["arrival_ms"] < user.start_ms) == (a["finish_ms"] < first.end_ms)
    fixed = simulate(plan, 4 * first.input_len)
    assert [r["arrival_ms"] for r in fixed.rows] == [
        first.start_ms,
        external.start_ms,
        tool.start_ms,
        user.start_ms,
    ]


def test_scheduled_sweep_reports_infeasible_and_is_reproducible(tmp_path):
    plan = make_plan((0, 1, [1, 2, 3], 2))
    req = plan.requests[0]
    cap = req.input_len + req.block_size
    options = ScheduleOptions(step_ms=1, max_num_batched_tokens=req.block_size)
    report = run_sweep(plan, [cap - 1, cap], tmp_path / "sweep", scheduling=options)
    first, second = report["runs"]
    assert first["status"] == "infeasible" and first["reason"] == "request_too_large"
    assert second["status"] == "ok"
    assert report["clock"] == "session_open_step_closed"
    assert second == summarize(simulate_scheduler(plan, cap, options))
    assert second["chunked_requests"] == 1
    with pytest.raises(ValueError, match="step_ms"):
        replace(options, step_ms=0)


@pytest.mark.parametrize("budget", [10, 64])
def test_prefill_cost_charges_only_executed_input_at_its_depth(budget):
    plan = make_plan((0, 1, [1, 2], 1), (500, 501, [1, 2, 3, 4], 3))
    options = ScheduleOptions(
        step_ms=1, max_num_batched_tokens=budget, prefill_alpha=0.5, prefill_beta=0.125
    )
    run = simulate_scheduler(plan, plan.requests[1].input_len * 2, options)
    cold, warm = run.rows
    assert warm["hit"] == cold["input_len"]
    assert summarize(run)["attention_work"] == warm["input_len"] ** 2 / 2
    for r in run.rows:
        start, end = r["hit"], r["input_len"]
        work = end - start
        extra = (
            options.prefill_alpha * work
            + options.prefill_beta * (end**2 - start**2) / 2
        )
        assert r["first_token_ms"] - r["admit_ms"] == (
            math.ceil(work / budget) * options.step_ms + extra
        )
        assert (
            r["finish_ms"] - r["first_token_ms"]
            == (r["output_len"] - 1) * options.step_ms
        )


def test_prefill_cost_is_shared_by_entire_batch(tmp_path):
    plan = make_plan((0, 1, [1], 2), (0, 1, [2, 3], 1), (1, 2, [4], 1))
    options = ScheduleOptions(step_ms=1, prefill_alpha=0.25)
    capacity = sum(r.input_len + r.block_size for r in plan.requests)
    run = simulate_scheduler(plan, capacity, options)
    a, b, c = run.rows
    start = options.step_ms + (a["input_len"] + b["input_len"]) * options.prefill_alpha
    assert a["first_token_ms"] == b["finish_ms"] == c["admit_ms"] == start
    assert (
        a["finish_ms"]
        == c["finish_ms"]
        == (start + options.step_ms + c["input_len"] * options.prefill_alpha)
    )
    report = run_sweep(plan, [capacity], tmp_path / "sweep", scheduling=options)
    assert report["clock"] == "session_open_step_closed"
    summary = report["runs"][0]
    assert summary["prefill_batches"] == summary["steps"] == 2
    assert summary["prefill_steps"] == len(plan.requests)
    assert summary["mixed_steps"] == 1


def test_scheduler_summary_includes_queueing_and_only_measured_prefill():
    plan = make_plan((0, 1, [1], 3), (1, 2, [2, 3], 1), (2, 3, [4], 1))
    first, measured, last = plan.requests
    plan.labels[first.request_id].phase = "warmup"
    plan.labels[last.request_id].phase = "drain"
    options = ScheduleOptions(step_ms=1, max_num_seqs=1)
    run = simulate_scheduler(plan, measured.input_len, options)
    row = run.rows[1]
    assert row["wait_ms"] > 0
    summary = summarize(run)
    for p in (50, 95, 99):
        assert summary[f"ttft_p{p}_ms"] == row["first_token_ms"] - row["arrival_ms"]
    assert summary["attention_work"] == measured.input_len**2 / 2


@pytest.mark.parametrize("clock", CLOCKS)
def test_gap_is_continuous_across_short_queries_and_uses_longest_decode(clock):
    for p in (16, 255, 256, 257, 496, 511, 512, 513):
        chunks = [(100, p)]
        alone = gpu_ms(clock, chunks, [])
        assert gpu_ms(clock, chunks, [1, 100]) == alone
        extra = gpu_ms(clock, chunks, [200]) - alone
        assert extra > 0
        assert gpu_ms(clock, chunks, [200, 150]) == gpu_ms(clock, chunks, [200])
        assert gpu_ms(clock, chunks, [300]) - alone == pytest.approx(2 * extra)
    assert gpu_ms(clock, [], [300]) == pytest.approx(gpu_ms(clock, [], [100, 200]))


@pytest.mark.parametrize("clock", CLOCKS)
def test_chunks_share_one_base_but_not_each_others_depth(clock):
    short, long = (65536, 16), (0, 2032)
    chunks = [short, long]
    cost = gpu_ms(clock, chunks, [])
    shared = gpu_ms(clock, [(0, 16)], []) * 2 - gpu_ms(clock, [(0, 32)], [])
    if clock == "sum_c_gap":
        # The quadratic term remains per chunk, recover the intercept by differences.
        f = lambda p: gpu_ms(clock, [(0, p)], [])
        shared = 3 * f(16) - 3 * f(32) + f(48)
    assert cost == pytest.approx(
        gpu_ms(clock, [short], []) + gpu_ms(clock, [long], []) - shared
    )
    covered = short[0] * short[1] // sum(u for _, u in chunks)
    assert gpu_ms(clock, chunks, [covered]) == cost
    assert gpu_ms(clock, chunks[::-1], [covered + 1]) > cost


@pytest.mark.parametrize("clock", CLOCKS)
def test_calibrated_timing_and_wait_counters_exclude_idle_gaps(clock):
    plan = make_plan((0, 1, [1], 3), (0, 1, [2], 2), (1000, 1001, [3], 1))
    opts = ScheduleOptions(clock=clock, max_num_seqs=1)
    cap = plan.requests[0].input_len * 4
    run = simulate_scheduler(plan, cap, opts)
    a, b, c = run.rows
    summary = summarize(run)
    assert b["wait_ms"] == a["finish_ms"]
    assert summary["queued_ms"] == pytest.approx(b["wait_ms"])
    assert summary["wait_p99_ms"] == b["wait_ms"]
    assert summary["cpu_ms"] == pytest.approx(
        3 * opts.overhead.prefill_ms + 3 * opts.overhead.decode_ms
    )
    assert summary["busy_ms"] == pytest.approx(
        b["finish_ms"] + c["finish_ms"] - c["arrival_ms"]
    )
    assert summary["gpu_busy_pct"] < summary["busy_pct"] < 100
    no_cpu = simulate_scheduler(plan, cap, replace(opts, overhead=StepOverhead(0, 0)))
    assert summarize(no_cpu)["busy_ms"] == pytest.approx(summary["gpu_busy_ms"])


def test_recovery_of_generated_tokens_charges_a_prefill_chunk():
    plan = make_plan((0, 1, [1], 18), (0, 1, [2], 18))
    opts = ScheduleOptions()
    result = simulate_scheduler(plan, 4 * plan.requests[0].block_size, opts)
    assert summarize(result)["repeated_decode"] > 0
    assert summarize(result)["prefill_batches"] > 1
    with pytest.raises(ValueError):
        replace(opts, step_ms=10)
    with pytest.raises(ValueError):
        replace(opts, clock="unknown")
