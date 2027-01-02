# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small offline CPU replay through the real multiprocess AsyncLLM."""

import csv
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from workload import WorkloadRequest, WorkloadSession
from workload.generator import generate_plan
from workload.plan import PlanConfig, TokenConfig, Window


def pressure_plan():
    size = 32
    cfg = PlanConfig(
        dataset="fixture",
        model="dummy",
        provider=None,
        max_model_len=512,
        windows=(Window(0, 1000),),
        tokens=TokenConfig(10, 600, 1024),
        cohort="all",
    )
    prefix = list(range(6))
    paths = [prefix, prefix, prefix + [6], list(range(20, 33)), prefix]
    roots = []
    for session, prompts in enumerate((paths, [list(range(10, 15))])):
        requests = [
            WorkloadRequest(
                step=i,
                turn_id=0,
                trigger="tool" if i else "user",
                start_ms=i * 60,
                end_ms=i * 60 + 40,
                model="dummy",
                input_len=size * len(blocks),
                output_len=size + 3,
                block_ids=blocks,
                tool_count=int(i + 1 < len(prompts)),
            )
            for i, blocks in enumerate(prompts)
        ]
        roots.append(
            WorkloadSession(
                "fixture",
                "week",
                str(session),
                0,
                requests[-1].end_ms,
                size,
                "observed",
                requests,
            )
        )
    return generate_plan(roots, cfg)


@pytest.mark.parametrize("policy", ["lru", "rr", "tiered_rr"])
def test_engine_checks_closed_loop_hits_and_pressure(tmp_path, policy):
    plan = pressure_plan()
    plan.save(tmp_path / "plan")
    out = tmp_path / policy
    capacity = plan.config.max_model_len
    subprocess.run(
        [
            sys.executable,
            "-m",
            "replay",
            "engine",
            "--cpu-dummy",
            "--plan",
            str(tmp_path / "plan"),
            "--eviction-policy",
            policy,
            "--capacity",
            str(capacity),
            "--out",
            str(out),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            VLLM_NO_USAGE_STATS="1",
            VLLM_WORKER_MULTIPROC_METHOD="spawn",
            OMP_NUM_THREADS="2",
        ),
        check=True,
        timeout=180,
    )
    summary = json.loads((out / "summary.json").read_text())
    with (out / "requests.csv").open() as f:
        rows = {r["request_id"]: r for r in csv.DictReader(f)}
    assert len(rows) == summary["completed"] == len(plan.requests)
    assert summary["policy"] == policy
    assert (summary["gpu_blocks"] - 1) * summary["block_size"] == capacity
    assert 0 < summary["active_peak"] <= capacity
    assert 0 < summary["history_loss"] == summary["eligible"] - summary["hit"]
    steps = [
        json.loads(line)
        for line in (out / "prefill_steps.jsonl").read_text().splitlines()
    ]
    assert len(steps) == summary["prefill_batches"]
    assert len(steps) == len({s["step"] for s in steps})
    work = Counter()
    area = Counter()
    for s in steps:
        assert s["core_ms"] > 0
        assert s["predicted_gpu_ms"] >= s["isolated_prefill_ms"] > 0
        for rid, c, u in s["chunks"]:
            length = int(rows[rid]["input_len"])
            stop = min(c + u, length)
            if c < stop:
                work[rid] += stop - c
                area[rid] += (stop**2 - c**2) / 2
    for req in plan.requests:
        row = rows[req.request_id]
        assert int(row["prompt_work"]) == work[req.request_id]
        assert float(row["attention_work"]) == area[req.request_id]
        assert float(row["ttft_ms"]) == pytest.approx(
            sum(
                float(row[k])
                for k in ("lag_ms", "frontend_ms", "wait_ms", "post_admit_ms")
            )
        )
        assert float(row["ttft_ms"]) == pytest.approx(
            float(row["pre_admit_ms"]) + float(row["post_admit_ms"])
        )
        due = (
            float(rows[req.predecessor_id]["finish_ms"]) + req.gap_ms
            if req.predecessor_id
            else req.arrival_ms
        )
        assert float(row["arrival_ms"]) == pytest.approx(due)
        assert (
            due
            <= float(row["submit_ms"])
            <= float(row["first_token_ms"])
            <= float(row["finish_ms"])
        )
        assert int(row["num_cached_tokens"]) == int(row["hit"]) <= int(row["eligible"])
        assert int(row["output_len"]) == req.output_len
    chain = [rows[r.request_id] for r in plan.requests if r.predecessor_id]
    assert int(chain[0]["hit"]) > 0
    assert int(chain[-1]["history_loss"]) > 0
