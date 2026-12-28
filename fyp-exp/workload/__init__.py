# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select a trace source and stream one normalized session tree per record."""

from collections.abc import Iterator, Set
from pathlib import Path

from .records import WorkloadRequest, WorkloadSession, walk_sessions

__all__ = ["WorkloadRequest", "WorkloadSession", "iter_workload", "walk_sessions"]


def iter_workload(
    root: Path, *, dataset: str, namespaces: Set[str] | None = None
) -> Iterator[WorkloadSession]:
    if dataset == "freeinference":
        from .freeinference import iter_roots

        return iter_roots(root, namespaces=namespaces)
    raise ValueError(f"Unsupported dataset: {dataset}")
