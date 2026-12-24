# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from parsers.freeinference import BLOCK_TOKENS, Request, Session, TokenUsage, ToolCall
from workload import WorkloadRequest, WorkloadSession, walk_sessions
from workload.freeinference import adapt_session
from workload_stats import (
    concurrency_ms,
    request_rows,
    session_intervals,
    shared_tokens,
    waiting_peers,
)


def test_chained_prefix_stops_at_a_branch_or_the_shorter_input():
    path = list(range(9))
    for cut in range(len(path) + 1):
        for other in (path[:cut], path[:cut] + [len(path)]):
            assert shared_tokens(path, other, BLOCK_TOKENS) == cut * BLOCK_TOKENS
            assert shared_tokens(other, path, BLOCK_TOKENS) == cut * BLOCK_TOKENS


def test_multiple_children_share_one_parent_gap_and_only_one_overlaps():
    early = Session("a", "week", "day", "agent", 0, 20, [])
    late = replace(early, session_id="b", end_ms=early.end_ms + 1)
    calls = [
        ToolCall(i, "agent", "tool", None, None, None, child)
        for i, child in enumerate((early, late))
    ]
    first = Request(
        0,
        0,
        "user",
        None,
        0,
        10,
        None,
        "m",
        "p",
        [1, 2],
        TokenUsage(5, 1, None),
        None,
        None,
        "tool_calls",
        calls,
    )
    second = replace(
        first,
        step=1,
        step_trigger="tool",
        start_ms=early.end_ms,
        end_ms=late.end_ms,
        tool_calls=[],
        block_ids=[1, 3],
    )
    parent = replace(early, requests=[first, second])
    before, after = request_rows(adapt_session(parent))
    assert before["children"] == len(calls)
    assert before["overlap"] == 1
    assert after["gap_ms"] == second.start_ms - first.end_ms
    assert after["shared"] == BLOCK_TOKENS
    second.provider = "other"
    assert list(request_rows(adapt_session(parent)))[1]["shared"] is None


def test_concurrency_includes_idle_and_splits_at_window_edges():
    starts = np.array([1, 3, 5, 5, 7])
    ends = np.array([5, 7, 5, 6, 9])
    edges = np.array([0, 4, 7, 10])
    observed = concurrency_ms(starts, ends, edges)
    # Use integer millisecond sampling as an independent reference.
    for counts, left, right in zip(observed, edges, edges[1:]):
        active = [sum((starts <= t) & (t < ends)) for t in range(left, right)]
        np.testing.assert_array_equal(
            counts, np.bincount(active, minlength=len(counts))
        )
    assert observed.sum(axis=0) @ np.arange(observed.shape[1]) == (ends - starts).sum()


def test_empty_window_and_reversed_interval():
    empty = np.array([], dtype=int)
    edges = np.array([5, 9])
    np.testing.assert_array_equal(concurrency_ms(empty, empty, edges), [np.diff(edges)])
    with pytest.raises(ValueError, match="ends before"):
        concurrency_ms(edges[1:], edges[:1], edges)


def test_distinct_sessions_merge_nested_overlaps_but_keep_idle_gaps():
    frame = pd.DataFrame(
        {
            "sid": [1, 1, 2, 1, 1],
            "start_ms": [5, 3, 3, 1, 10],
            "end_ms": [8, 4, 4, 6, 12],
        }
    )
    spans = session_intervals(frame)
    assert len(spans) == 3
    for t in range(frame.end_ms.max()):
        busy = frame[(frame.start_ms <= t) & (t < frame.end_ms)]
        active = spans[(spans.start_ms <= t) & (t < spans.end_ms)]
        assert sorted(active.sid) == sorted(busy.sid.unique())


@pytest.mark.parametrize("age", [None, 5])
def test_waiting_peers_excludes_busy_sessions_and_ends_at_return(age):
    frame = pd.DataFrame(
        {
            "sid": [1, 1, 1, 2, 2, 3, 3, 3, 3],
            "start_ms": [0, 6, 12, 1, 10, 2, 7, 8, 12],
            "end_ms": [2, 8, 13, 2, 11, 3, 8, 9, 13],
            "gap_ms": [None, None, 10, None, 8, None, None, None, None],
            "shared": [None, None, 16, None, 0, None, None, None, None],
        }
    )
    expected = []
    for t in frame.start_ms:
        waiting = set()
        busy = set()
        for r in frame.itertuples():
            if r.start_ms <= t < r.end_ms:
                busy.add(r.sid)
            elapsed = t - (r.start_ms - r.gap_ms)
            if (
                r.shared > 0
                and 0 <= elapsed < r.gap_ms
                and (age is None or elapsed < age)
            ):
                waiting.add(r.sid)
        expected.append(len(waiting - busy))
    np.testing.assert_array_equal(waiting_peers(frame, age), expected)


def test_unobserved_child_links_are_distinct_from_no_children():
    req = WorkloadRequest(
        step=0,
        turn_id="turn",
        trigger="user",
        start_ms=0,
        end_ms=1,
        model="model",
        input_len=19,
        output_len=2,
        block_ids=[7],
        tool_count=1,
    )
    tree = WorkloadSession(
        dataset="synthetic",
        namespace="scope",
        session_id="root",
        start_ms=req.start_ms,
        end_ms=req.end_ms,
        block_size=16,
        prefix_origin="reconstructed",
        requests=[req],
    )
    assert list(walk_sessions(tree, include_subagents=True)) == [(tree, ())]
    assert next(request_rows(tree))["children"] is None
    known = replace(tree, requests=[replace(req, subagents={})])
    assert next(request_rows(known))["children"] == 0
