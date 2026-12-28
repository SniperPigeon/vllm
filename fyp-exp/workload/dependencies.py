# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve plan clocks without sleeping or submitting any inference requests."""

from collections.abc import Mapping
from typing import Literal

from .plan import ReplayRequest


def ready_ms(
    request: ReplayRequest,
    mode: Literal["open", "closed"],
    finished_ms: Mapping[str, float],
) -> float | None:
    """Return None while a closed-loop predecessor has not completed."""
    if mode == "open":
        return request.arrival_ms
    if mode != "closed":
        raise ValueError(f"Unknown replay mode: {mode}")
    due = request.release_ms
    for parent, gap in request.dependencies.items():
        if parent not in finished_ms:
            return None
        t = finished_ms[parent] + gap
        due = t if due is None else max(due, t)
    return due


def dependencies(
    start_ms: float,
    previous: tuple[str, float] | None,
    launcher: tuple[str, float] | None,
) -> tuple[dict[str, float], bool]:
    """Only the child depends on its launcher. Parent gaps remain unchanged."""
    if previous is not None:
        key, end = previous
        return {key: start_ms - end}, False
    if launcher is not None:
        key, end = launcher
        return {key: max(0, start_ms - end)}, start_ms < end
    return {}, False
