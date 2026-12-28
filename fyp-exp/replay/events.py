# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Virtual time for a fixed trace. Plan order breaks ties within each phase."""

import math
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
