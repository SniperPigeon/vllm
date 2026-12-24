# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read FreeInference traces, keeping subagents on their originating tool calls."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from io import BufferedReader
from pathlib import Path

import msgspec
import zstandard as zstd

BLOCK_TOKENS = 16


@dataclass(slots=True)
class TokenUsage:
    prompt: int | None
    completion: int | None
    cached: int | None


@dataclass(slots=True)
class ToolCall:
    call_index: int
    name: str
    category: str
    latency_ms: int | None
    outcome: str | None
    result_tokens: int | None
    subagent: Session | None


@dataclass(slots=True)
class Request:
    step: int
    turn_index: int
    step_trigger: str
    link_reason: str | None
    start_ms: int
    end_ms: int
    ttft_ms: int | None
    model: str
    provider: str
    block_ids: list[int]
    provider_tokens: TokenUsage
    mutation_transition: str | None
    mutation_cause: str | None
    finish_reason: str
    tool_calls: list[ToolCall]


@dataclass(slots=True)
class Session:
    session_id: str
    week: str
    day: str
    harness: str
    start_ms: int
    end_ms: int
    requests: list[Request]


def iter_shards(root: Path) -> Iterator[Path]:
    """Yield compressed trace paths in week and file order under root/release."""
    manifests = sorted((root / "release").glob("*/manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No FreeInference manifests under {root / 'release'}")
    for manifest in manifests:
        files = msgspec.json.decode(manifest.read_bytes())["files"]
        for name in sorted(files):
            if name.startswith("traces/") and name.endswith(".jsonl"):
                yield manifest.parent / f"{name}.zst"


def iter_sessions(shard: Path) -> Iterator[Session]:
    """Stream one top-level session per JSONL record in file order."""
    with BufferedReader(zstd.open(shard, "rb"), buffer_size=1 << 20) as lines:
        number = 1
        while True:
            try:
                line = lines.readline()
                if not line:
                    return
                session = parse_session(msgspec.json.decode(line))
            except (zstd.ZstdError, msgspec.DecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"{shard}:{number}: {exc}") from exc
            # A single JSONL record can exceed 1 GiB.
            del line
            yield session
            del session
            number += 1


def parse_session(data: dict) -> Session:
    """Parse one session tree. Only the root carries the block namespace."""
    return _parse_session(data, data["week"], data["day"])


def _parse_session(data: dict, week: str, day: str) -> Session:
    return Session(
        session_id=data["session_id"],
        week=week,
        day=day,
        harness=data["harness"],
        start_ms=data["start_ms"],
        end_ms=data["end_ms"],
        requests=[_parse_request(r, week, day) for r in data["requests"]],
    )


def _parse_request(data: dict, week: str, day: str) -> Request:
    usage = data["provider_tokens"]
    mutation = data["mutation"]
    return Request(
        step=data["step"],
        turn_index=data["turn_index"],
        step_trigger=data["step_trigger"],
        link_reason=data["link_reason"],
        start_ms=data["start_ms"],
        end_ms=data["end_ms"],
        ttft_ms=data["ttft_ms"],
        model=data["model"],
        provider=data["provider"],
        block_ids=data["block_ids"],
        provider_tokens=TokenUsage(
            prompt=usage["prompt"],
            completion=usage["completion"],
            cached=usage["cached"],
        ),
        mutation_transition=mutation["transition"] if mutation is not None else None,
        mutation_cause=mutation["cause"] if mutation is not None else None,
        finish_reason=data["finish_reason"],
        tool_calls=[_parse_tool_call(c, week, day) for c in data["tool_calls"]],
    )


def _parse_tool_call(data: dict, week: str, day: str) -> ToolCall:
    child = data["subagent"]
    return ToolCall(
        call_index=data["call_index"],
        name=data["name"],
        category=data["category"],
        latency_ms=data["latency_ms"],
        outcome=data["outcome"],
        result_tokens=data["result_tokens"],
        subagent=_parse_session(child, week, day) if child is not None else None,
    )
