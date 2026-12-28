# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapt FreeInference records without copying token block lists."""

from collections.abc import Iterator, Set
from pathlib import Path

from parsers import freeinference as fi

from .records import WorkloadRequest, WorkloadSession


def adapt_session(session: fi.Session) -> WorkloadSession:
    return WorkloadSession(
        dataset="freeinference",
        namespace=session.week,
        session_id=session.session_id,
        start_ms=session.start_ms,
        end_ms=session.end_ms,
        block_size=fi.BLOCK_TOKENS,
        prefix_origin="observed",
        harness=session.harness,
        requests=[_adapt_request(req) for req in session.requests],
    )


def _adapt_request(req: fi.Request) -> WorkloadRequest:
    children = {}
    for call in req.tool_calls:
        if call.subagent is not None:
            if call.call_index in children:
                raise ValueError(f"Duplicate subagent call index {call.call_index}")
            children[call.call_index] = adapt_session(call.subagent)
    return WorkloadRequest(
        step=req.step,
        turn_id=req.turn_index,
        trigger=req.step_trigger,
        start_ms=req.start_ms,
        end_ms=req.end_ms,
        model=req.model,
        provider=req.provider,
        input_len=fi.BLOCK_TOKENS * len(req.block_ids),
        output_len=req.provider_tokens.completion,
        block_ids=req.block_ids,
        tool_count=len(req.tool_calls),
        subagents=children,
        prompt_tokens=req.provider_tokens.prompt,
        cached_tokens=req.provider_tokens.cached,
        ttft_ms=req.ttft_ms,
        finish_reason=req.finish_reason,
    )


def iter_roots(
    root: Path, *, namespaces: Set[str] | None = None
) -> Iterator[WorkloadSession]:
    for shard in fi.iter_shards(root):
        if namespaces is not None and shard.parents[1].name not in namespaces:
            continue
        for tree in fi.iter_sessions(shard):
            yield adapt_session(tree)
            del tree
