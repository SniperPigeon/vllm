# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace

import numpy as np
import pytest
from parser import Request, Session, TokenUsage, ToolCall
from workload_stats import BLOCK_TOKENS, concurrency_ms, request_rows, shared_tokens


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
