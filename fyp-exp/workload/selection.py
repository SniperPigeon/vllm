# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select intact turns before linking requests or moving the source timeline."""

import math
from collections import Counter
from dataclasses import dataclass
from itertools import groupby

from .plan import PlanConfig, Window
from .records import CallPath, WorkloadRequest, WorkloadSession, walk_sessions


@dataclass(slots=True)
class Turn:
    requests: list[WorkloadRequest]
    history_gap: bool


@dataclass(slots=True)
class SelectedSession:
    path: CallPath
    namespace: str
    block_size: int
    prefix_origin: str
    turns: list[Turn]
    is_eval: bool | None


def _reject(turn: list[WorkloadRequest], size: int, config: PlanConfig) -> str | None:
    for i, r in enumerate(turn):
        if (r.model, r.provider) != (config.model, config.provider):
            return "model_or_provider"
        if (
            not math.isfinite(r.start_ms)
            or not math.isfinite(r.end_ms)
            or r.end_ms < r.start_ms
        ):
            return "invalid_time"
        if not r.block_ids or size <= 0 or r.input_len != len(r.block_ids) * size:
            return "invalid_input"
        if r.output_len is None or r.output_len <= 0:
            return "invalid_output"
        if r.input_len + r.output_len > config.max_model_len:
            return "context_limit"
        if i == 0:
            if r.trigger != "user":
                return "missing_turn_start"
        else:
            prev = turn[i - 1]
            if (
                r.trigger != "tool"
                or not prev.tool_count
                or r.step != prev.step + 1
                or r.start_ms < prev.end_ms
            ):
                return "broken_chain"
    return None


def select_tree(
    tree: WorkloadSession,
    window: Window,
    config: PlanConfig,
    counts: Counter,
) -> list[SelectedSession]:
    """Cohorts apply to the root. A child is eligible only with its launching step."""
    if window.namespace is not None and tree.namespace != window.namespace:
        return []
    counts["roots_seen"] += 1
    if tree.dataset != config.dataset:
        raise ValueError("Dataset mismatch")
    is_eval = tree.harness.startswith("eval:") if tree.harness else None
    if config.cohort != "all":
        if is_eval is None:
            counts["unknown_harness"] += 1
            return []
        if is_eval != (config.cohort == "eval_only"):
            counts["other_cohort"] += 1
            return []
    lower = window.start_ms - config.warmup_ms
    if not any(lower <= r.start_ms < window.end_ms for r in tree.requests):
        counts["outside_window"] += 1
        return []

    selected = []
    kept_steps = {}
    for session, path in walk_sessions(
        tree, include_subagents=config.subagents == "independent"
    ):
        if path and path[-1][0] not in kept_steps.get(path[:-1], set()):
            counts["unselected_parent"] += 1
            continue
        turns = []
        gap = False
        rejected = False
        for _, group in groupby(session.requests, key=lambda r: r.turn_id):
            rows = list(group)
            if (
                not path
                and not config.whole_session
                and not any(lower <= r.start_ms < window.end_ms for r in rows)
            ):
                gap = True
                continue
            counts["turns_considered"] += 1
            counts["requests_considered"] += len(rows)
            reason = _reject(rows, session.block_size, config)
            expected = turns[-1].requests[-1].step + 1 if turns else 0
            if rows[0].step != expected:
                gap = True
            if (
                not reason
                and turns
                and not gap
                and config.user_turns == "sequential"
                and rows[0].start_ms < turns[-1].requests[-1].end_ms
            ):
                reason = "overlapping_user_turn"
            if reason:
                counts[reason] += 1
                gap = rejected = True
                continue
            turns.append(Turn(rows, gap))
            gap = False
        if config.whole_session and rejected:
            counts["whole_session_rejected"] += 1
            continue
        if turns:
            kept_steps[path] = {r.step for turn in turns for r in turn.requests}
            selected.append(
                SelectedSession(
                    path,
                    session.namespace,
                    session.block_size,
                    session.prefix_origin,
                    turns,
                    is_eval,
                )
            )
    return selected
