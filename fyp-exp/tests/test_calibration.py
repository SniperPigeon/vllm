# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import csv
import json
from zipfile import ZipFile

import pytest
from calibration import BLOCK, BLOCKS, BUDGET, MAX_LEN, SEQS, round2
from calibration.__main__ import export, plan, save
from calibration.cases import design
from calibration.fit import fit, predict, train


@pytest.mark.parametrize("quick", [True, False])
def test_cases_fit_physical_and_query_budgets(quick):
    shapes = design(quick)
    assert len({r.name for r in shapes}) == len(shapes)
    for shape in shapes:
        requests = shape.requests()
        assert 0 < len(requests) <= SEQS
        assert sum(r["query_len"] for r in requests) <= BUDGET
        assert all(0 < r["query_len"] <= r["kv_len"] <= MAX_LEN for r in requests)
        assert sum((r["kv_len"] + BLOCK - 1) // BLOCK for r in requests) < BLOCKS
    depths = {r.c for r in shapes if r.p and r.split == "test"}
    assert not depths.intersection(r.c for r in shapes if r.split == "train")


def latency_ms(shape):
    f = shape.features()
    return 2 + f["p"] * 0.03 + f["a"] * 2e-6 + f["d"] * 0.1 + f["k"] * 1e-4


@pytest.mark.parametrize("quick", [True, False])
def test_mixed_cost_recovery_and_no_test_leakage(quick):
    rows = [
        dict(**r.features(), kind=r.kind, split=r.split, actual_ms=latency_ms(r))
        for r in design(quick)
    ]
    model = train(rows)
    for row in rows:
        if row["split"] == "test":
            preds = predict(model, row)
            for name in ("shared", "subtract_base", "split_phase", "piecewise_phase"):
                assert preds[name] == pytest.approx(row["actual_ms"])
            row["actual_ms"] *= 10
    assert train(rows) == model


@pytest.mark.parametrize("cost", ["shared_c", "roofline"])
def test_recover_distinct_depth_costs_on_unseen_prefixes(cost):
    rows = []
    for r in design():
        f = r.features()
        area, read = 2e-6 * f["a"], 128e-6 * f["c"]
        attention = area + read if cost == "shared_c" else max(area, read)
        ms = latency_ms(r) - area + attention
        rows.append(dict(**f, kind=r.kind, split=r.split, actual_ms=ms))
    model = train(rows)
    for r in rows:
        if r["split"] == "test":
            pred = predict(model, r)
            assert pred[cost] == pytest.approx(r["actual_ms"])
            if r["kind"] == "decode":
                assert pred["sum_c"] == pred["sum"]
            elif cost == "shared_c" and r["kind"] == "prefill":
                assert pred["sum_c"] == pytest.approx(r["actual_ms"])


def measurement(name, shape, us, count):
    requests = [{"chunked": False, "num_draft_tokens": 0, **r} for r in shape]
    rank = dict(
        finite=True,
        timing_scope="target_and_sampler",
        num_tokens_after_padding=sum(r["query_len"] for r in requests),
        latency_us=dict(count=count, samples_us=[us] * count, sample_spread_pct=0),
    )
    return dict(case=name, requests=requests, median_us=us, ranks=[rank])


def synthetic_forward(out):
    plan(out, quick=True)
    manifest = json.loads((out / "manifest.json").read_text())
    count = manifest["iters"] * manifest["samples"]
    results = [
        measurement(r.name, r.requests(), latency_ms(r) * 1000, count)
        for r in design(True)
    ]
    save(out / "forward.json", results)
    return results


def test_export_and_transfer_metrics(tmp_path):
    out = tmp_path / "synthetic"
    out.mkdir()
    synthetic_forward(out)
    step = dict(
        phase="measure",
        kind="mixed",
        p=1000,
        c=1024,
        a=1524000,
        d=1,
        k=1024,
        step=0,
        gpu_ms=25,
        exec_ms=27,
        core_ms=30,
    )
    save(out / "engine.json", dict(steps=[step, dict(step, phase="warmup")]))
    (out / "unrelated.txt").touch()
    fit(out)
    export(out)
    with ZipFile(tmp_path / "synthetic.zip") as z:
        assert not any("unrelated" in path for path in z.namelist())
        metrics = list(
            csv.DictReader(z.read("synthetic/metrics.csv").decode().splitlines())
        )
        deltas = list(
            csv.DictReader(z.read("synthetic/prefill_deltas.csv").decode().splitlines())
        )
        pairs = list(
            csv.DictReader(z.read("synthetic/depth_pairs.csv").decode().splitlines())
        )
    assert deltas and all(abs(float(r["delta_error_ms"])) < 1e-8 for r in deltas)
    assert pairs and all(abs(float(r["difference_ms"])) < 1e-9 for r in pairs)
    engine = [r for r in metrics if r["split"].startswith("engine_")]
    assert {r["split"] for r in engine} == {"engine_gpu", "engine_exec", "engine_core"}
    assert all(int(r["n"]) == 1 for r in engine)


def test_reject_changed_shape_or_missing_replays(tmp_path):
    results = synthetic_forward(tmp_path)
    results[0]["requests"][0]["kv_len"] += 1
    save(tmp_path / "forward.json", results)
    with pytest.raises(ValueError, match="shape"):
        fit(tmp_path)
    results[0]["requests"][0]["kv_len"] -= 1
    results[0]["ranks"][0]["latency_us"]["samples_us"].pop()
    save(tmp_path / "forward.json", results)
    with pytest.raises(ValueError, match="Invalid forward"):
        fit(tmp_path)


def test_round2_preserves_frozen_predictions_and_scores_groups_separately(tmp_path):
    out = tmp_path / "round2"
    out.mkdir()
    total = round2.plan(out)
    save(out / "environment.json", {})
    frozen = (out / "frozen.csv").read_bytes()
    with (out / "frozen.csv").open() as f:
        inputs = {row["case"]: row for row in csv.DictReader(f)}
    cases = json.loads((out / "shapes.json").read_text())["cases"]
    cfg = json.loads((out / "manifest.json").read_text())
    assert total == len(cases) == len(inputs)
    results = []
    for case in cases:
        name, requests = case["name"], case["requests"]
        row = inputs[name]
        if row["group"] == "full":
            assert sum(r["query_len"] for r in requests) == BUDGET
        if row["group"] == "decode":
            assert len({row[m] for m in round2.MODELS}) == 1
        results.append(
            measurement(
                name,
                requests,
                float(row["hinge_gap"]) * 1000,
                cfg["iters"] * cfg["samples"],
            )
        )
    save(out / "forward.json", results[::-1])
    round2.score(out)
    with ZipFile(tmp_path / "round2.zip") as z:
        assert z.read("round2/frozen.csv") == frozen
        observed = list(
            csv.DictReader(z.read("round2/observed.csv").decode().splitlines())
        )
        scores = list(
            csv.DictReader(z.read("round2/comparison.csv").decode().splitlines())
        )
    assert len(observed) == total
    assert all(abs(float(r["hinge_gap_err_ms"])) < 1e-9 for r in observed)
    assert {(r["group"], r["model"]) for r in scores} == {
        (group, model) for group in round2.GROUPS for model in round2.MODELS
    }
    for r in scores:
        assert int(r["n"]) == sum(x["group"] == r["group"] for x in inputs.values())

    save(out / "forward.json", results[:-1])
    with pytest.raises(ValueError, match="Missing"):
        round2.score(out)
    save(out / "forward.json", results)
    first = next(iter(inputs.values()))
    old = first["hinge_gap"].encode()
    (out / "frozen.csv").write_bytes(frozen.replace(old, b"0", 1))
    with pytest.raises(ValueError, match="Frozen input"):
        round2.score(out)
