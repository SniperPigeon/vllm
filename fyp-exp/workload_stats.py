# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Project FreeInference trees into scalar rows for offline workload analysis."""

import csv
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from parser import Request, Session, iter_sessions, iter_shards

BLOCK_TOKENS = 16


def shared_tokens(left: list[int], right: list[int]) -> int:
    """Chained IDs encode the entire prefix, so equality is monotone by depth."""
    lo, hi = 0, min(len(left), len(right))
    while lo < hi:
        mid = (lo + hi) // 2
        if left[mid] == right[mid]:
            lo = mid + 1
        else:
            hi = mid
    return BLOCK_TOKENS * lo


def _walk(session: Session, depth: int = 0) -> Iterator[tuple[Session, int]]:
    yield session, depth
    for req in session.requests:
        for call in req.tool_calls:
            if call.subagent is not None:
                yield from _walk(call.subagent, depth + 1)


def _return_gap(prev: Request, curr: Request) -> int | None:
    gap = curr.start_ms - prev.end_ms
    if (
        curr.step_trigger == "tool"
        and prev.tool_calls
        and prev.turn_index == curr.turn_index
        and prev.step + 1 == curr.step
        and gap >= 0
    ):
        return gap
    return None


def request_rows(session: Session) -> Iterator[dict]:
    """Emit one row per request; compare only adjacent requests in this session."""
    reqs = session.requests
    for i, req in enumerate(reqs):
        children = [c.subagent for c in req.tool_calls if c.subagent is not None]
        overlap = gap = shared = prior = None
        if children and i + 1 < len(reqs):
            nxt = reqs[i + 1]
            if _return_gap(req, nxt) is not None:
                overlap = sum(child.end_ms > nxt.start_ms for child in children)
        if i:
            prev = reqs[i - 1]
            gap = _return_gap(prev, req)
            if (
                gap is not None
                and (prev.model, prev.provider) == (req.model, req.provider)
                and prev.block_ids
                and req.block_ids
            ):
                prior = BLOCK_TOKENS * len(prev.block_ids)
                shared = shared_tokens(prev.block_ids, req.block_ids)
        yield {
            "week": session.week,
            "turn": req.turn_index,
            "step": req.step,
            "trigger": req.step_trigger,
            "model": req.model,
            "provider": req.provider,
            "start_ms": req.start_ms,
            "end_ms": req.end_ms,
            "ttft_ms": req.ttft_ms,
            "input": BLOCK_TOKENS * len(req.block_ids),
            "prompt": req.provider_tokens.prompt,
            "output": req.provider_tokens.completion,
            "cached": req.provider_tokens.cached,
            "tools": len(req.tool_calls),
            "children": len(children),
            "overlap": overlap,
            "gap_ms": gap,
            "prior": prior,
            "shared": shared,
        }


def extract(root: Path, output: Path) -> None:
    """Stream to a local CSV without source IDs, block paths or tool payloads."""
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".tmp")
    sid = rid = 0
    writer = None
    with partial.open("w", newline="", encoding="utf-8") as stream:
        for shard in iter_shards(root):
            for tree in iter_sessions(shard):
                rid += 1
                for session, depth in _walk(tree):
                    sid += 1
                    for row in request_rows(session):
                        row.update(sid=sid, root=rid, depth=depth)
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                del session, tree
    if writer is None:
        raise ValueError(f"No requests under {root}")
    partial.replace(output)


def concurrency_ms(
    starts: np.ndarray, ends: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """Return time at each in-flight count per window, including idle intervals.

    Windows and requests are half-open. Tied starts and ends take effect together.
    """
    if len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("Window edges must increase")
    if np.any(ends < starts):
        raise ValueError("A request ends before it starts")
    t = np.union1d(np.union1d(starts, ends), edges)
    t = t[(t >= edges[0]) & (t <= edges[-1])]
    active = np.searchsorted(np.sort(starts), t[:-1], side="right")
    active -= np.searchsorted(np.sort(ends), t[:-1], side="right")
    window = np.searchsorted(edges, t[:-1], side="right") - 1
    result = np.zeros((len(edges) - 1, active.max() + 1), dtype=np.int64)
    np.add.at(result, (window, active), np.diff(t))
    return result


def session_intervals(frame: pd.DataFrame) -> pd.DataFrame:
    """Union overlapping or adjacent intervals separately for each session."""
    rows = frame[["sid", "start_ms", "end_ms"]].sort_values(["sid", "start_ms"])
    end = rows.groupby("sid", sort=False).end_ms.cummax()
    split = rows.sid.ne(rows.sid.shift()) | rows.start_ms.gt(end.shift())
    return rows.groupby(split.cumsum(), sort=False).agg(
        sid=("sid", "first"), start_ms=("start_ms", "first"), end_ms=("end_ms", "max")
    )


def _active_at(intervals: pd.DataFrame, at: np.ndarray) -> np.ndarray:
    starts = np.sort(intervals.start_ms)
    ends = np.sort(intervals.end_ms)
    return np.searchsorted(starts, at, "right") - np.searchsorted(ends, at, "right")


def waiting_peers(requests: pd.DataFrame, age_ms: int | None = None) -> np.ndarray:
    """Count other idle sessions with a later prefix match at each arrival.

    Pass complete turns for one replay pool. Future matches are offline labels.
    """
    gaps = requests.loc[requests.shared.gt(0) & requests.gap_ms.gt(0)]
    wait = gaps[["sid", "start_ms"]].rename(columns={"start_ms": "end_ms"})
    wait["start_ms"] = wait.end_ms - gaps.gap_ms.astype("int64")
    if age_ms is not None:
        wait["end_ms"] = np.minimum(wait.end_ms, wait.start_ms + age_ms)
    running = session_intervals(requests)
    combined = session_intervals(pd.concat([running, wait], ignore_index=True))
    at = requests.start_ms.to_numpy()
    # Subtract busy sessions, including the arrival itself, even for overlapping turns.
    return _active_at(combined, at) - _active_at(running, at)
