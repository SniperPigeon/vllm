# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Virtual time for a fixed trace. Plan order breaks ties within each phase."""

import heapq
import math
from collections import defaultdict
from collections.abc import Iterator
from enum import IntEnum
from typing import Literal, NamedTuple

from workload.dependencies import ready_ms
from workload.plan import ReplayRequest


class Phase(IntEnum):
    FINISH = 0
    ARRIVE = 1


class Event(NamedTuple):
    time_ms: float
    phase: Phase
    index: int


def source_events(requests: list[ReplayRequest]) -> list[Event]:
    events = []
    for i, req in enumerate(requests):
        end = req.arrival_ms + req.source_duration_ms
        if not math.isfinite(end) or end <= req.arrival_ms:
            raise ValueError(f"Invalid source duration for {req.request_id}")
        events.append(Event(req.arrival_ms, Phase.ARRIVE, i))
        events.append(Event(end, Phase.FINISH, i))
    events.sort()
    return events


class ArrivalQueue:
    """Open-loop release times or P3 dependencies resolved by virtual completions."""

    def __init__(self, requests: list[ReplayRequest], mode: Literal["open", "closed"]):
        self.requests = requests
        self.mode = mode
        self.pending: list[tuple[float, int]] = []
        self.children: dict[str, list[int]] = defaultdict(list)
        self.finished: dict[str, float] = {}
        for i, req in enumerate(requests):
            if mode == "closed" and req.dependencies:
                for parent in req.dependencies:
                    self.children[parent].append(i)
            else:
                self._release(i)

    def _release(self, index: int) -> None:
        due = ready_ms(self.requests[index], self.mode, self.finished)
        if due is not None:
            heapq.heappush(self.pending, (due, index))

    def complete(self, request_id: str, when: float) -> None:
        self.finished[request_id] = when
        for child in self.children.pop(request_id, ()):
            self._release(child)

    def arrivals(self, now: float) -> Iterator[tuple[float, ReplayRequest]]:
        while self.pending and self.pending[0][0] <= now:
            due, i = heapq.heappop(self.pending)
            yield due, self.requests[i]

    @property
    def next_ms(self) -> float | None:
        return self.pending[0][0] if self.pending else None
