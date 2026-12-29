# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile normalized trees into a policy-independent replay plan."""

from collections import Counter
from collections.abc import Iterable, Set

from .dependencies import dependencies
from .multiplex import select_streams
from .plan import Label, PlanConfig, ReplayPlan, ReplayRequest
from .records import CallPath, WorkloadSession
from .selection import SelectedSession

Steps = dict[tuple[CallPath, int], tuple[str, float]]


class _Builder:
    def __init__(self, config: PlanConfig):
        self.config = config
        self.requests: list[ReplayRequest] = []
        self.labels: dict[str, Label] = {}
        self.scopes: dict[tuple, int] = {}
        self.sid = 0

    def add_session(self, stream: int, session: SelectedSession, steps: Steps) -> None:
        self.sid += 1
        window = self.config.windows[stream]
        path = session.path
        launcher = steps[path[:-1], path[-1][0]] if path else None
        previous = None
        for turn_id, turn in enumerate(session.turns):
            for i, r in enumerate(turn.requests):
                rid = f"r{len(self.requests)}"
                arrival = r.start_ms - window.start_ms + window.offset_ms
                scope = (stream, session.namespace)
                if self.config.sharing == "session":
                    scope += (self.sid,)
                elif self.config.sharing == "disabled":
                    scope += (rid,)
                external = i == 0 and (
                    turn.history_gap or self.config.user_turns == "external"
                )
                deps, clipped = dependencies(
                    r.start_ms, None if external else previous, launcher
                )
                release = None if deps else arrival
                # Preserve the external clock but never overtake a serial turn.
                if external and previous is not None and r.start_ms >= previous[1]:
                    deps[previous[0]] = 0
                req = ReplayRequest(
                    request_id=rid,
                    session_id=self.sid,
                    turn_id=turn_id,
                    arrival_ms=arrival,
                    release_ms=release,
                    dependencies=deps,
                    input_len=r.input_len,
                    output_len=r.output_len,
                    block_size=session.block_size,
                    block_ids=r.block_ids,
                    mapping_scope=self.scopes.setdefault(scope, len(self.scopes)),
                    source_duration_ms=r.end_ms - r.start_ms,
                )
                previous = (rid, r.end_ms)
                steps[path, r.step] = previous
                self.requests.append(req)
                phase = "measure"
                if r.start_ms < window.start_ms:
                    phase = "warmup"
                elif r.start_ms >= window.end_ms:
                    phase = "drain"
                self.labels[rid] = Label(
                    request_id=rid,
                    stream=stream,
                    namespace=session.namespace,
                    phase=phase,
                    trigger=r.trigger,
                    is_eval=session.is_eval,
                    finish_reason=r.finish_reason,
                    tool_count=r.tool_count,
                    depth=len(path),
                    launcher=launcher[0] if launcher else None,
                    call_index=path[-1][1] if path else None,
                    prefix_origin=session.prefix_origin,
                    history_gap=turn.history_gap and not i,
                    censored=turn.requests[-1].tool_count > 0,
                    launch_clipped=clipped,
                )

    def build(self, counts: Counter) -> ReplayPlan:
        # Move all streams together so that leading partial turns can warm up the pool.
        shift = max(0, -min(r.arrival_ms for r in self.requests))
        for r in self.requests:
            r.arrival_ms += shift
            if r.release_ms is not None:
                r.release_ms += shift
        self.requests.sort(key=lambda r: r.arrival_ms)
        labels = self.labels.values()
        measured = Counter(x.stream for x in labels if x.phase == "measure")
        if len(measured) != len(self.config.windows):
            raise ValueError("Every stream must contain a measurement request")
        lengths = sorted(r.input_len for r in self.requests)
        summary = {
            "selection": dict(counts),
            "multiplex_factor": len(self.config.windows),
            "sessions": self.sid,
            "requests": len(self.requests),
            "turns": len({(r.session_id, r.turn_id) for r in self.requests}),
            "edges": sum(len(r.dependencies) for r in self.requests),
            "phases": dict(Counter(x.phase for x in labels)),
            "history_gaps": sum(x.history_gap for x in labels),
            "clipped_launches": sum(x.launch_clipped for x in labels),
            "input_tokens": sum(lengths),
            "input_length": {
                "min": lengths[0],
                "p50": lengths[(len(lengths) - 1) // 2],
                "p95": lengths[(95 * len(lengths) - 1) // 100],
                "max": lengths[-1],
            },
            "output_tokens": sum(r.output_len for r in self.requests),
        }
        plan = ReplayPlan(self.config, shift, self.requests, self.labels, summary)
        plan.validate()
        return plan


def generate_plan(
    roots: Iterable[WorkloadSession],
    config: PlanConfig,
    *,
    session_ids: Set[tuple[str, str]] | None = None,
) -> ReplayPlan:
    """Explicit root IDs are (namespace, source session ID) pairs, never exported."""
    counts = Counter()
    streams = select_streams(roots, config, counts, session_ids)
    builder = _Builder(config)
    # Assign all root IDs first so enabling subagents leaves parent payloads stable.
    children = []
    for stream_id, stream in enumerate(streams):
        for tree in stream:
            steps: Steps = {}
            builder.add_session(stream_id, tree[0], steps)
            if len(tree) > 1:
                children.append((stream_id, tree[1:], steps))
    for stream_id, descendants, steps in children:
        for session in descendants:
            builder.add_session(stream_id, session, steps)
    return builder.build(counts)
