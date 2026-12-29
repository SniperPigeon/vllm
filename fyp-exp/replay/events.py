# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Virtual time for a fixed trace. Plan order breaks ties within each phase."""

import heapq
import math
from collections import defaultdict
from collections.abc import Iterator
from enum import IntEnum
from typing import NamedTuple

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
    """Start sessions on the source clock and successors on completion plus gap."""

    def __init__(self, requests: list[ReplayRequest]):
        self.requests = requests
        self.pending: list[tuple[float, int]] = []
        self.children: dict[str, list[int]] = defaultdict(list)
        for i, req in enumerate(requests):
            if req.predecessor_id is None:
                self.pending.append((req.arrival_ms, i))
            else:
                self.children[req.predecessor_id].append(i)
        heapq.heapify(self.pending)

    def complete(self, request_id: str, when: float) -> None:
        for i in self.children.pop(request_id, ()):
            heapq.heappush(self.pending, (when + self.requests[i].gap_ms, i))

    def arrivals(self, now: float) -> Iterator[tuple[float, ReplayRequest]]:
        while self.pending and self.pending[0][0] <= now:
            due, i = heapq.heappop(self.pending)
            yield due, self.requests[i]

    @property
    def next_ms(self) -> float | None:
        return self.pending[0][0] if self.pending else None
