# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace
from graphlib import CycleError

import pytest
from workload import WorkloadRequest, WorkloadSession
from workload.dependencies import ready_ms
from workload.generator import generate_plan
from workload.plan import PlanConfig, ReplayPlan, TokenConfig, Window
from workload.tokens import TokenMapper


def request(step, start, *, turn=0, trigger="user", blocks=(1, 2), tools=0):
    return WorkloadRequest(
        step=step,
        turn_id=turn,
        trigger=trigger,
        start_ms=start,
        end_ms=start + 3,
        model="m",
        provider="p",
        input_len=4 * len(blocks),
        output_len=3,
        block_ids=list(blocks),
        tool_count=tools,
        subagents={},
        finish_reason="tool_calls" if tools else "stop",
    )


def root(*requests, name="sensitive-id", namespace="source", harness="agent"):
    return WorkloadSession(
        dataset="fixture",
        namespace=namespace,
        session_id=name,
        start_ms=requests[0].start_ms,
        end_ms=requests[-1].end_ms,
        block_size=4,
        prefix_origin="observed",
        requests=list(requests),
        harness=harness,
    )


@pytest.fixture
def cfg():
    return PlanConfig(
        dataset="fixture",
        model="m",
        provider="p",
        max_model_len=24,
        windows=(Window(100, 200),),
        tokens=TokenConfig(2, 51, 81, (4, 7, 53)),
    )


@pytest.fixture
def chain():
    return root(
        request(0, 100, tools=2),
        request(1, 105, trigger="tool", blocks=(1, 2, 3)),
        request(2, 120, turn=1, blocks=(1, 4)),
    )


def test_two_clocks_share_one_plan_and_only_charge_one_tool_gap(cfg, chain):
    first, tool, user = generate_plan([chain], cfg).requests
    assert first.release_ms == first.arrival_ms == 0
    gap = chain.requests[1].start_ms - chain.requests[0].end_ms
    assert tool.dependencies == {first.request_id: gap}
    assert tool.release_ms is None
    assert ready_ms(tool, "closed", {}) is None
    assert ready_ms(tool, "open", {}) == tool.arrival_ms
    for finish in [first.source_duration_ms / 2, first.source_duration_ms * 2]:
        done = {first.request_id: finish}
        assert ready_ms(tool, "closed", done) == finish + gap
        assert ready_ms(user, "closed", done) is None
    assert user.release_ms == user.arrival_ms
    assert user.dependencies == {tool.request_id: 0}
    for finish in (user.arrival_ms - 1, user.arrival_ms + 1):
        done = {tool.request_id: finish}
        assert ready_ms(user, "closed", done) == max(user.arrival_ms, finish)
        assert ready_ms(user, "open", done) == user.arrival_ms
    sequential = generate_plan([chain], replace(cfg, user_turns="sequential"))
    last = sequential.requests[-1]
    think = chain.requests[-1].start_ms - chain.requests[-2].end_ms
    assert last.release_ms is None and last.dependencies == {tool.request_id: think}


def test_external_keeps_source_overlap_but_orders_touching_turns(cfg):
    a = request(0, 100)
    overlap = request(1, a.end_ms - 1, turn=1)
    next_turn = request(2, overlap.end_ms, turn=2)
    _, b, c = generate_plan([root(a, overlap, next_turn)], cfg).requests
    assert ready_ms(b, "closed", {}) == b.arrival_ms
    assert c.dependencies == {b.request_id: 0}
    assert c.release_ms == c.arrival_ms


def test_release_and_multiple_predecessors_are_all_lower_bounds(cfg, chain):
    a, b, c = generate_plan([chain], cfg).requests
    join = replace(c, dependencies={a.request_id: 9, b.request_id: 4})
    assert ready_ms(join, "closed", {a.request_id: 50}) is None
    for x, y in [(2, 4), (40, 7), (1, 50)]:
        expected = max(join.release_ms, x + 9, y + 4)
        assert ready_ms(join, "closed", {a.request_id: x, b.request_id: y}) == expected


@pytest.mark.parametrize(
    "bad",
    [
        {"model": "other"},
        {"provider": "other"},
        {"output_len": None},
        {"output_len": 0},
        {"output_len": 100},
        {"block_ids": []},
        {"start_ms": 102},
        {"end_ms": 101},
        {"step": 3},
    ],
)
def test_gap_keeps_external_time_and_waits_only_for_last_kept_turn(cfg, chain, bad):
    earlier = request(0, 100, turn=-1)
    first, second, last = chain.requests
    history = root(
        earlier,
        replace(first, step=1, start_ms=103, end_ms=104),
        replace(replace(second, step=2), **bad),
        replace(last, step=3),
    )
    plan = generate_plan([history], replace(cfg, user_turns="sequential"))
    a, b = plan.requests
    assert b.release_ms == b.arrival_ms
    assert b.dependencies == {a.request_id: 0}
    assert ready_ms(b, "closed", {a.request_id: b.arrival_ms + 1}) == b.arrival_ms + 1
    assert plan.labels[b.request_id].history_gap and a.session_id == b.session_id
    with pytest.raises(ValueError, match="eligible"):
        generate_plan([history], replace(cfg, whole_session=True))


def test_window_keeps_both_boundaries_and_original_deltas(cfg):
    rows = [
        request(0, 95, tools=1),
        request(1, 100, trigger="tool", tools=1),
        request(2, 110, trigger="tool"),
    ]
    plan = generate_plan([root(*rows)], replace(cfg, windows=(Window(100, 110),)))
    assert [plan.labels[r.request_id].phase for r in plan.requests] == [
        "warmup",
        "measure",
        "drain",
    ]
    assert [r.arrival_ms for r in plan.requests] == [
        r.start_ms - rows[0].start_ms for r in rows
    ]
    assert plan.shift_ms == cfg.windows[0].start_ms - rows[0].start_ms


def test_cohort_explicit_and_seeded_selection(cfg):
    roots = [
        root(request(0, 100 + k), name=str(k), harness=h)
        for k, h in enumerate(["agent", "eval:x", "cli", None])
    ]
    assert len(generate_plan(roots, replace(cfg, cohort="non_eval")).requests) == 2
    assert len(generate_plan(roots, replace(cfg, cohort="eval_only")).requests) == 1
    assert len(generate_plan(roots, cfg).requests) == len(roots)
    selected = roots[-1]
    single = generate_plan(
        roots, cfg, session_ids={(selected.namespace, selected.session_id)}
    )
    assert single.requests[0].arrival_ms == selected.start_ms - cfg.windows[0].start_ms
    config = replace(cfg, sample_size=2, seed=123)
    sample = generate_plan(iter(roots), config)
    assert sample == generate_plan(iter(roots), config)
    assert len({r.arrival_ms for r in sample.requests}) == config.sample_size


def test_window_multiplex_preserves_gaps_and_separates_copies(cfg, chain):
    config = replace(
        cfg, sharing="pool", windows=(Window(100, 200), Window(100, 200, 7))
    )
    plan = generate_plan([chain], config)
    streams = [
        [r for r in plan.requests if plan.labels[r.request_id].stream == i]
        for i in range(2)
    ]
    for a, b in zip(*streams, strict=True):
        assert b.arrival_ms - a.arrival_ms == config.windows[1].offset_ms
        assert a.session_id != b.session_id and a.mapping_scope != b.mapping_scope
        assert list(a.dependencies.values()) == list(b.dependencies.values())
        assert a.dependencies.keys().isdisjoint(b.dependencies)


@pytest.mark.parametrize("sharing", [None, "session", "pool", "disabled"])
def test_token_mapping_preserves_only_allowed_prefixes(cfg, chain, sharing):
    config = cfg if sharing is None else replace(cfg, sharing=sharing)
    twin = replace(chain, session_id="twin")
    foreign = replace(twin, namespace="other-week")
    plan = generate_plan([chain, twin, foreign], config)
    mapper = TokenMapper(config)
    payloads = {r.request_id: mapper.materialize(r) for r in reversed(plan.requests)}
    prompts = []
    for r in plan.requests:
        p = payloads[r.request_id]
        assert p == TokenMapper(config).materialize(r)
        assert len(p.prompt_token_ids) == r.input_len
        assert len(p.trace_decode_token_ids) == r.output_len
        assert all(cfg.tokens.first <= i < cfg.tokens.split for i in p.prompt_token_ids)
        assert all(
            cfg.tokens.split <= i < cfg.tokens.stop for i in p.trace_decode_token_ids
        )
        assert set(p.prompt_token_ids + p.trace_decode_token_ids).isdisjoint(
            cfg.tokens.exclude
        )
        prompts.append(p.prompt_token_ids)
    a, b, c, more, _, _, fork, *_ = prompts
    assert (a == b) == (sharing in (None, "pool"))
    assert a != c
    assert (a == more[: len(a)]) == (sharing != "disabled")
    assert (a[: chain.block_size] == fork[: chain.block_size]) == (
        sharing != "disabled"
    )
    assert a[chain.block_size :] != fork[chain.block_size :]


def test_independent_children_keep_their_launchers_and_do_not_gate_parent(cfg, chain):
    launch = chain.requests[0]
    child = request(0, 102, tools=1)
    child.subagents = {2: root(request(0, 109))}
    launch.subagents = {0: root(child), 1: root(request(0, 115))}
    roots = [chain, root(request(0, 130), name="second")]
    plain = generate_plan(roots, cfg)
    plan = generate_plan(roots, replace(cfg, subagents="independent"))
    labels = plan.labels
    parents = [r for r in plan.requests if not labels[r.request_id].depth]
    assert parents == plain.requests
    children = [r for r in plan.requests if labels[r.request_id].depth]
    assert [labels[r.request_id].depth for r in children] == [1, 2, 1]
    for r in children:
        label = labels[r.request_id]
        assert set(r.dependencies) == {label.launcher}
    assert children[0].dependencies == {parents[0].request_id: 0}
    assert labels[children[0].request_id].launch_clipped
    assert children[1].dependencies == {children[0].request_id: 109 - child.end_ms}
    assert children[-1].dependencies == {parents[0].request_id: 115 - launch.end_ms}


def test_plan_round_trip_is_reproducible_and_labels_stay_offline(cfg, chain, tmp_path):
    plan = generate_plan([chain], cfg)
    p, q = tmp_path / "one", tmp_path / "two"
    plan.save(p)
    generate_plan([chain], cfg).save(q)
    assert plan == ReplayPlan.load(p)
    for f in p.iterdir():
        assert f.read_bytes() == (q / f.name).read_bytes()
    assert all(not hasattr(r, "finish_reason") for r in plan.requests)
    with pytest.raises(FileExistsError):
        plan.save(p)
    plan.requests[0].dependencies = {plan.requests[1].request_id: 0}
    with pytest.raises(CycleError):
        plan.validate()


def test_filtered_launcher_does_not_leave_an_orphan_child(cfg, chain):
    first, _, user = chain.requests
    first.subagents = {0: root(request(0, 104))}
    first.output_len = cfg.max_model_len
    plan = generate_plan([chain], replace(cfg, subagents="independent"))
    (remaining,) = plan.requests
    assert remaining.arrival_ms == user.start_ms - cfg.windows[0].start_ms
    assert plan.labels[remaining.request_id].history_gap
    assert plan.summary["selection"]["unselected_parent"] == 1


def test_warmup_takes_previous_turn_without_changing_measurement(cfg):
    old = request(0, 90)
    now = request(1, 101, turn=1)
    data = root(old, now)
    cold = generate_plan([data], cfg)
    warm = generate_plan([data], replace(cfg, warmup_ms=10))
    assert warm.summary["phases"] == {"warmup": 1, "measure": 1}
    assert warm.requests[1].arrival_ms - warm.shift_ms == cold.requests[0].arrival_ms
    assert not warm.labels[warm.requests[1].request_id].history_gap


def test_multiplex_distinct_weeks_uses_each_windows_origin(cfg):
    one = root(request(0, 101), namespace="a")
    two = root(request(0, 401), namespace="b")
    config = replace(
        cfg, windows=(Window(100, 180, namespace="a"), Window(400, 480, namespace="b"))
    )
    plan = generate_plan([two, one], config)
    a, b = plan.requests
    assert a.arrival_ms == b.arrival_ms
    assert plan.labels[a.request_id].namespace == one.namespace
    assert plan.labels[b.request_id].namespace == two.namespace


def test_undersized_alphabet_rejects_aliasing(cfg):
    config = replace(cfg, tokens=TokenConfig(0, 2, 3))
    with pytest.raises(ValueError, match="alphabet"):
        generate_plan([root(request(0, 100, blocks=(2**4,)))], config)
