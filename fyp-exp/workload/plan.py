# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Portable replay requests. Times are milliseconds relative to plan start."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from graphlib import TopologicalSorter
from io import BufferedReader
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import msgspec
import zstandard as zstd


@dataclass(frozen=True, slots=True)
class Window:
    start_ms: float
    end_ms: float
    offset_ms: float = 0
    namespace: str | None = None

    def __post_init__(self):
        if (
            not all(map(math.isfinite, (self.start_ms, self.end_ms, self.offset_ms)))
            or self.start_ms >= self.end_ms
            or self.offset_ms < 0
        ):
            raise ValueError("Expected a nonempty window and a nonnegative offset")


@dataclass(frozen=True, slots=True)
class TokenConfig:
    """Allowed target IDs in [first, split) for input and [split, stop) for decode."""

    first: int
    split: int
    stop: int
    exclude: tuple[int, ...] = ()

    def __post_init__(self):
        if not 0 <= self.first < self.split < self.stop:
            raise ValueError("Expected 0 <= first < split < stop")
        excluded = set(self.exclude)
        if self.input_base < 2:
            raise ValueError("Need at least two input token IDs")
        if self.stop - self.split <= sum(self.split <= i < self.stop for i in excluded):
            raise ValueError("Empty decode alphabet")

    @property
    def input_base(self) -> int:
        return (
            self.split
            - self.first
            - sum(self.first <= i < self.split for i in set(self.exclude))
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class PlanConfig:
    dataset: str
    model: str
    provider: str | None
    max_model_len: int
    windows: tuple[Window, ...]
    tokens: TokenConfig
    seed: int = 0
    warmup_ms: float = 0
    cohort: Literal["all", "non_eval", "eval_only"] = "all"
    whole_session: bool = False
    sample_size: int | None = None
    sharing: Literal["session", "pool", "disabled"] = "session"
    user_turns: Literal["external", "sequential"] = "external"
    subagents: Literal["ignore", "independent"] = "ignore"

    def __post_init__(self):
        if not self.windows or self.max_model_len <= 0:
            raise ValueError("A source window and positive context limit are required")
        if not math.isfinite(self.warmup_ms) or self.warmup_ms < 0:
            raise ValueError("Invalid warmup_ms")
        if self.sample_size is not None and self.sample_size <= 0:
            raise ValueError("Expected a positive sample_size")
        if (
            self.cohort not in ("all", "non_eval", "eval_only")
            or self.sharing not in ("session", "pool", "disabled")
            or self.user_turns not in ("external", "sequential")
            or self.subagents not in ("ignore", "independent")
        ):
            raise ValueError("Unsupported workload option")


def block_key(scope: int, block: int) -> int:
    """Pair nonnegative integers without collisions, even for repeated streams."""
    n = scope + block
    return n * (n + 1) // 2 + block


@dataclass(slots=True)
class ReplayRequest:
    request_id: str
    session_id: int
    turn_id: int
    arrival_ms: float
    release_ms: float | None
    dependencies: dict[str, float]
    input_len: int
    output_len: int
    block_size: int
    mapping_scope: int
    source_duration_ms: float
    block_ids: list[int] = field(repr=False)


@dataclass(slots=True)
class Label:
    request_id: str
    stream: int
    namespace: str
    phase: Literal["warmup", "measure", "drain"]
    trigger: str
    is_eval: bool | None
    finish_reason: str | None
    tool_count: int
    depth: int
    launcher: str | None
    call_index: int | None
    prefix_origin: str
    history_gap: bool
    censored: bool
    launch_clipped: bool


@dataclass(slots=True)
class ReplayPlan:
    config: PlanConfig
    shift_ms: float
    requests: list[ReplayRequest]
    labels: dict[str, Label]
    summary: dict

    def validate(self) -> None:
        ids = {r.request_id for r in self.requests}
        if not ids or len(ids) != len(self.requests) or ids != self.labels.keys():
            raise ValueError("Empty plan, duplicate request or missing labels")
        graph = TopologicalSorter()
        size = self.requests[0].block_size
        if size <= 0:
            raise ValueError("Invalid source block size")
        space = self.config.tokens.input_base**size
        for r in self.requests:
            if self.labels[r.request_id].request_id != r.request_id:
                raise ValueError("Mismatched offline label")
            if not r.dependencies.keys() <= ids:
                raise ValueError(f"Unknown dependency for {r.request_id}")
            if r.release_ms is None and not r.dependencies:
                raise ValueError("A root needs a release time")
            times = [r.arrival_ms, r.source_duration_ms, *r.dependencies.values()]
            if r.release_ms is not None:
                times.append(r.release_ms)
            if any(t < 0 or not math.isfinite(t) for t in times):
                raise ValueError("Invalid replay time")
            if (
                r.input_len <= 0
                or r.output_len <= 0
                or r.input_len + r.output_len > self.config.max_model_len
                or len(r.block_ids) * r.block_size != r.input_len
            ):
                raise ValueError(f"Invalid lengths for {r.request_id}")
            if (
                r.block_size != size
                or r.mapping_scope < 0
                or min(r.block_ids) < 0
                or block_key(r.mapping_scope, max(r.block_ids)) >= space
            ):
                raise ValueError("Invalid block path or insufficient input alphabet")
            graph.add(r.request_id, *r.dependencies)
        graph.prepare()

    def save(self, directory: Path) -> None:
        self.validate()
        if directory.exists():
            raise FileExistsError(directory)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent) as tmp:
            path = Path(tmp)
            metadata = {"config": self.config, "shift_ms": self.shift_ms}
            for name, obj in [("metadata", metadata), ("summary", self.summary)]:
                (path / f"{name}.json").write_bytes(
                    msgspec.json.format(msgspec.json.encode(obj))
                )
            for name, rows in [
                ("requests", self.requests),
                ("labels", self.labels.values()),
            ]:
                with zstd.open(path / f"{name}.jsonl.zst", "wb") as f:
                    for row in rows:
                        f.write(msgspec.json.encode(row) + b"\n")
            path.rename(directory)

    @classmethod
    def load(cls, directory: Path) -> ReplayPlan:
        def read(name, record_type):
            with BufferedReader(
                zstd.open(directory / f"{name}.jsonl.zst", "rb")
            ) as lines:
                return [msgspec.json.decode(line, type=record_type) for line in lines]

        metadata = msgspec.json.decode((directory / "metadata.json").read_bytes())
        requests = read("requests", ReplayRequest)
        labels = read("labels", Label)
        if len(labels) != len(requests):
            raise ValueError("Request and label counts differ")
        plan = cls(
            msgspec.convert(metadata["config"], type=PlanConfig),
            metadata["shift_ms"],
            requests,
            {x.request_id: x for x in labels},
            msgspec.json.decode((directory / "summary.json").read_bytes()),
        )
        plan.validate()
        return plan
