# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Source-independent inputs for workload selection, before scheduling."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal


@dataclass(slots=True)
class WorkloadRequest:
    step: int
    turn_id: int | str
    trigger: str
    start_ms: float
    end_ms: float
    model: str
    input_len: int
    output_len: int | None
    block_ids: list[int] = field(repr=False)
    tool_count: int
    # Keyed by tool call index. None means the source does not expose child links.
    subagents: dict[int, WorkloadSession] | None = None
    provider: str | None = None
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    ttft_ms: float | None = None
    finish_reason: str | None = None


@dataclass(slots=True)
class WorkloadSession:
    dataset: str
    namespace: str
    session_id: str
    start_ms: float
    end_ms: float
    block_size: int
    prefix_origin: Literal["observed", "reconstructed"]
    requests: list[WorkloadRequest]
    harness: str | None = None


# Each edge identifies the launching request and the tool within that request.
CallPath = tuple[tuple[int, int], ...]


def walk_sessions(
    root: WorkloadSession, *, include_subagents: bool = False
) -> Iterator[tuple[WorkloadSession, CallPath]]:
    """Yield each selected session with its path relative to this root."""
    yield root, ()
    if not include_subagents:
        return
    for req in root.requests:
        if not req.subagents:
            continue
        for index, child in req.subagents.items():
            for session, path in walk_sessions(child, include_subagents=True):
                yield session, ((req.step, index), *path)
