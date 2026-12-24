# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from parser import Request, Session, TokenUsage, ToolCall
from workload_stats import (
    BLOCK_TOKENS,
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
            assert shared_tokens(path, other) == cut * BLOCK_TOKENS
            assert shared_tokens(other, path) == cut * BLOCK_TOKENS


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
    before, after = request_rows(parent)
    assert before["children"] == len(calls)
    assert before["overlap"] == 1
    assert after["gap_ms"] == second.start_ms - first.end_ms
    assert after["shared"] == BLOCK_TOKENS
    second.provider = "other"
    assert list(request_rows(parent))[1]["shared"] is None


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
