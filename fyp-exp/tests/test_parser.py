# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest
import zstandard as zstd
from parsers.freeinference import TokenUsage, iter_sessions, iter_shards, parse_session
from workload import iter_workload, walk_sessions
from workload.freeinference import adapt_session


def session(name, *requests):
    return {
        "session_id": name,
        "harness": "agent",
        "start_ms": 0,
        "end_ms": 100,
        "requests": list(requests),
    }


def request(step, *children):
    return {
        "step": step,
        "turn_index": 0,
        "step_trigger": "tool" if step else "user",
        "link_reason": "tool_call_id" if step else None,
        "start_ms": step * 10,
        "end_ms": step * 10 + 5,
        "ttft_ms": None,
        "model": "model",
        "provider": "provider",
        "block_ids": [],
        "provider_tokens": {"prompt": 0, "completion": 0, "cached": None},
        "mutation": None,
        "finish_reason": "tool_calls" if children else "stop",
        "tool_calls": [
            {
                "call_index": i,
                "name": "agent" if child else "read",
                "category": "tool",
                "latency_ms": None,
                "outcome": None,
                "result_tokens": None,
                "subagent": child,
            }
            for i, child in enumerate(children)
        ],
    }


def root(*requests):
    return dict(session("root", *requests), week="week-a", day="day-a")


def test_preserves_request_order_blocks_and_nullable_counts():
    first, second = request(0, None), request(1)
    first["block_ids"] = [9, 3, 9]
    first["provider_tokens"].update(prompt=57, completion=11)
    second["provider_tokens"]["cached"] = 0
    second["ttft_ms"] = 0
    second["mutation"] = {"transition": "mutation", "cause": "edit"}

    a, b = parse_session(root(first, second)).requests
    assert [a.step, b.step] == [first["step"], second["step"]]
    assert a.block_ids == first["block_ids"]
    assert b.block_ids == []
    assert a.provider_tokens == TokenUsage(**first["provider_tokens"])
    assert b.provider_tokens == TokenUsage(**second["provider_tokens"])
    assert a.ttft_ms is None and b.ttft_ms == 0
    assert a.mutation_transition is None and a.mutation_cause is None
    assert b.mutation_transition == second["mutation"]["transition"]
    assert b.mutation_cause == second["mutation"]["cause"]


def test_subagents_remain_on_their_own_calls_and_inherit_the_shard(tmp_path):
    leaf = session("leaf", request(0))
    branch = session("branch", request(0, leaf))
    sibling = session("sibling", request(0))
    parent_request = request(0, branch, None, sibling)
    call = parent_request["tool_calls"][-1]
    call.update(latency_ms=3, outcome="success", result_tokens=0)
    record = root(parent_request, request(1))
    shard = tmp_path / "nested.jsonl.zst"
    shard.write_bytes(zstd.compress(json.dumps(record).encode() + b"\n"))

    (parent,) = iter_sessions(shard)
    first, plain, last = parent.requests[0].tool_calls
    assert last.call_index == call["call_index"]
    assert last.latency_ms == call["latency_ms"]
    assert last.outcome == call["outcome"]
    assert last.result_tokens == call["result_tokens"]
    assert plain.subagent is None and plain.latency_ms is None
    assert not parent.requests[1].tool_calls
    child = first.subagent
    assert child is not None
    grandchild = child.requests[0].tool_calls[0].subagent
    for parsed, original in [
        (child, branch),
        (grandchild, leaf),
        (last.subagent, sibling),
    ]:
        assert parsed is not None
        assert parsed.session_id == original["session_id"]
        assert (parsed.week, parsed.day) == (record["week"], record["day"])


def test_manifest_order_keeps_same_named_shards_in_distinct_weeks(tmp_path):
    names = ["traces/shared.jsonl", "traces/another.jsonl"]
    files = dict.fromkeys([*names, "processed/requests.parquet"])
    weeks = ["week-b", "week-a"]
    for week in weeks:
        directory = tmp_path / "release" / week
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_bytes(json.dumps({"files": files}).encode())

    assert list(iter_shards(tmp_path)) == sorted(
        tmp_path / "release" / week / f"{name}.zst" for week in weeks for name in names
    )


@pytest.mark.parametrize("bad_record", [b"{", b"{}"])
def test_stream_yields_before_reporting_a_bad_record(tmp_path, bad_record):
    shard = tmp_path / "broken.jsonl.zst"
    valid = [root(request(0)), root()]
    lines = [json.dumps(record).encode() for record in valid]
    shard.write_bytes(zstd.compress(b"\n".join([*lines, bad_record])))

    sessions = iter_sessions(shard)
    for record in valid:
        assert next(sessions) == parse_session(record)
    with pytest.raises(ValueError, match=rf"{shard.name}:{len(valid) + 1}:"):
        next(sessions)


def test_compression_error_reports_the_shard(tmp_path):
    shard = tmp_path / "invalid.jsonl.zst"
    shard.write_bytes(b"invalid zstd")
    with pytest.raises(ValueError, match=shard.name):
        next(iter_sessions(shard))


def test_dataset_reader_keeps_subagents_separate_and_preserves_launch_paths(tmp_path):
    leaf = session("leaf", request(0))
    branch = session("branch", request(0), request(1, leaf))
    sibling = session("sibling", request(0))
    parent = request(1, None, branch, sibling)
    parent["block_ids"] = [9, 3, 9]
    parent["provider_tokens"]["prompt"] = 123
    first = root(request(0), parent)
    second = dict(first, week="week-b")
    for row in [first, second]:
        directory = tmp_path / "release" / row["week"]
        (directory / "traces").mkdir(parents=True)
        name = "traces/day.jsonl"
        (directory / "manifest.json").write_text(json.dumps({"files": {name: {}}}))
        (directory / f"{name}.zst").write_bytes(zstd.compress(json.dumps(row).encode()))

    tree, other = iter_workload(tmp_path, dataset="freeinference")
    assert tree.namespace != other.namespace
    assert tree.prefix_origin == other.prefix_origin == "observed"
    assert tree.requests[1].input_len == tree.block_size * len(parent["block_ids"])
    assert tree.requests[1].prompt_tokens == parent["provider_tokens"]["prompt"]
    assert tree.requests[1].finish_reason == parent["finish_reason"]
    assert tree.requests[0].subagents == {}
    assert list(walk_sessions(tree)) == [(tree, ())]
    paths = {
        node.session_id: path
        for node, path in walk_sessions(tree, include_subagents=True)
    }
    assert paths == {
        "root": (),
        "branch": ((1, 1),),
        "leaf": ((1, 1), (1, 0)),
        "sibling": ((1, 2),),
    }
    assert len(tree.requests) == len(first["requests"])


def test_unsupported_dataset_does_not_fall_back_to_freeinference(tmp_path):
    with pytest.raises(ValueError, match="Unsupported dataset"):
        iter_workload(tmp_path, dataset="unknown")


def test_duplicate_child_call_indices_cannot_silently_drop_a_session():
    parent = request(0, session("one"), session("two"))
    first, second = parent["tool_calls"]
    second["call_index"] = first["call_index"]
    with pytest.raises(ValueError, match="Duplicate subagent"):
        adapt_session(parse_session(root(parent)))
