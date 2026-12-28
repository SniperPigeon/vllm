# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Align complete source windows using one translation per stream."""

from collections import Counter
from collections.abc import Iterable, Set
from random import Random

from .plan import PlanConfig
from .records import WorkloadSession
from .selection import SelectedSession, select_tree

SelectedTree = list[SelectedSession]


def select_streams(
    roots: Iterable[WorkloadSession],
    config: PlanConfig,
    counts: Counter,
    session_ids: Set[tuple[str, str]] | None,
) -> list[list[SelectedTree]]:
    """Sample eligible root trees uniformly per window, in one source pass."""
    limit = config.sample_size
    if limit and session_ids is not None:
        raise ValueError("Choose explicit sessions or random sampling")
    streams: list[list[SelectedTree]] = [[] for _ in config.windows]
    rngs = [Random(f"{config.seed}/sample/{i}") for i in range(len(streams))]
    seen = [0] * len(streams)
    for root in roots:
        if (
            session_ids is not None
            and (root.namespace, root.session_id) not in session_ids
        ):
            continue
        for i, window in enumerate(config.windows):
            selected = select_tree(root, window, config, counts)
            if not selected:
                continue
            seen[i] += 1
            if limit is None or len(streams[i]) < limit:
                streams[i].append(selected)
            else:
                j = rngs[i].randrange(seen[i])
                if j < limit:
                    streams[i][j] = selected
        del root
    for i, stream in enumerate(streams):
        if not stream or (limit and len(stream) < limit):
            raise ValueError(
                f"Insufficient eligible roots in window {i}: {len(stream)}"
            )
    counts["eligible_roots"] = sum(seen)
    counts["sampled_roots"] = sum(map(len, streams))
    return streams
