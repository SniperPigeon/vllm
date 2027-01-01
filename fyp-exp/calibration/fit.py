# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One median per training shape. Hold out entire shapes and engine runs."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from .cases import HELD_DEPTHS, design


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_measurements(out: Path, manifest: dict, expected_cases: dict):
    """Match native results by name and verify shape and timing scope."""
    results = json.loads((out / "forward.json").read_text())
    by_name = {r["case"]: r for r in results}
    if len(results) != len(expected_cases) or set(by_name) != set(expected_cases):
        raise ValueError("Missing, duplicate or unexpected forward cases")
    rows = {}
    for name, expected_requests in expected_cases.items():
        record = by_name[name]
        requests = record["requests"]
        if len(requests) != len(expected_requests) or any(
            actual["kv_len"] != expected["kv_len"]
            or actual["query_len"] != expected["query_len"]
            or actual["chunked"] != expected.get("chunked", False)
            or actual["num_draft_tokens"]
            for actual, expected in zip(requests, expected_requests)
        ):
            raise ValueError(f"Unexpected shape for {name}")
        (rank,) = record["ranks"]
        latency = rank["latency_us"]
        samples = np.asarray(latency["samples_us"])
        if (
            not rank["finite"]
            or rank["timing_scope"] != "target_and_sampler"
            or samples.size != manifest["iters"] * manifest["samples"]
            or samples.size != latency["count"]
            or not samples.size
            or not np.all(np.isfinite(samples) & (samples > 0))
            or not math.isclose(np.median(samples), record["median_us"], abs_tol=0.01)
        ):
            raise ValueError(f"Invalid forward results for {name}")
        rows[name] = dict(
            actual_ms=record["median_us"] / 1000,
            spread_pct=latency["sample_spread_pct"],
            padded=rank["num_tokens_after_padding"],
        )
    return rows


def read_forward(out: Path, manifest: dict):
    cases = design(manifest["quick"])
    if {r.name: r.split for r in cases} != manifest["split"]:
        raise ValueError("Sampling design differs from the recorded split")
    measurements = read_measurements(
        out, manifest, {r.name: r.requests() for r in cases}
    )
    return [
        dict(
            case=r.name,
            split=r.split,
            kind=r.kind,
            **r.features(),
            **measurements[r.name],
        )
        for r in cases
    ]


def features(row):
    p, a, d, k = (row[key] for key in ("p", "a", "d", "k"))
    return dict(b=1, p=p, a=a, c=row["c"], d=d, k=k, hinge=max(0, p - 256))


def regress(rows, keys):
    x = np.array([[features(r)[k] for k in keys] for r in rows], dtype=float)
    scale = np.linalg.norm(x, axis=0)
    if np.linalg.matrix_rank(x) < len(keys):
        raise ValueError(f"Not enough independent shapes for {keys}")
    coef, _ = nnls(x / scale, [r["actual_ms"] for r in rows])
    return dict(zip(keys, (coef / scale).tolist()))


def linear(coeffs, row):
    f = features(row)
    return sum(f[k] * v for k, v in coeffs.items())


def components(model, row):
    p = linear(model["prefill"], row) if row["p"] else 0.0
    d = linear(model["decode"], row) if row["d"] else 0.0
    return max(p, d), min(p, d)


def roofline(rows):
    # max(beta*A, eta*C) = beta*max(A, knee*C). Fit on pure training
    # shapes only. Zero nests the shared model without a read floor.
    candidates = []
    for knee in (0, 16, 32, 64, 128, 256, 512):
        adjusted = [dict(r, a=max(r["a"], knee * r["c"])) for r in rows]
        coeffs = regress(adjusted, "bpadk")
        loss = sum((linear(coeffs, r) - r["actual_ms"]) ** 2 for r in adjusted)
        candidates.append((loss, knee, coeffs))
    _, knee, coeffs = min(candidates)
    return dict(coeffs, c=coeffs["a"] * knee), knee


def train(rows):
    pure = [r for r in rows if r["split"] == "train" and r["kind"] != "mixed"]
    prefills = [r for r in pure if r["p"]]
    decodes = [r for r in pure if r["d"]]
    mixed = [r for r in rows if r["split"] == "train" and r["kind"] == "mixed"]
    model = {
        "constant": regress(pure, "b"),
        "linear": regress(pure, "bp"),
        "depth": regress(pure, "bpa"),
        "shared": regress(pure, "bpadk"),
        "shared_c": regress(pure, "bpacdk"),
        "prefill": regress(prefills, "bpa"),
        "prefill_c": regress(prefills, "bpac"),
        "decode": regress(decodes, "bdk"),
        "split_prefill": regress(prefills + mixed, "bpadk"),
        "piecewise_prefill": regress(
            prefills + mixed, ["b", "p", "a", "d", "k", "hinge"]
        ),
    }
    model["roofline"], model["knee_tokens"] = roofline(pure)
    # Fit only the overlap and intercept correction on mixed training shapes.
    high, low = np.array([components(model, r) for r in mixed]).T
    actual = np.array([r["actual_ms"] for r in mixed])
    denom = low @ low
    if not denom:
        raise ValueError("Zero predicted component cost")
    model["overlap_lambda"] = float(np.clip(low @ (actual - high) / denom, 0, 1))
    model["shared_ms"] = float(
        np.clip(
            np.mean(high + low - actual),
            0,
            min(model["prefill"]["b"], model["decode"]["b"]),
        )
    )
    return model


def predict(model, row):
    high, low = components(model, row)
    preds = {
        k: linear(model[k], row)
        for k in ("constant", "linear", "depth", "shared", "shared_c")
    }
    roof = model["roofline"]
    preds["roofline"] = (
        roof["b"]
        + sum(roof[k] * row[k] for k in ("p", "d", "k"))
        + max(roof["a"] * row["a"], roof["c"] * row["c"])
    )
    preds["sum"] = high + low
    preds["sum_c"] = (linear(model["prefill_c"], row) if row["p"] else 0) + (
        linear(model["decode"], row) if row["d"] else 0
    )
    preds["subtract_base"] = high + low - (model["shared_ms"] if low else 0)
    preds["overlap"] = high + model["overlap_lambda"] * low
    for name in ("split", "piecewise"):
        params = model[name + "_prefill"] if row["p"] else model["decode"]
        preds[name + "_phase"] = linear(params, row)
    return preds


def metrics(rows, name):
    actual = np.array([r["actual_ms"] for r in rows])
    error = np.array([r[name] for r in rows]) - actual
    ape = np.abs(error / actual) * 100
    total = np.sum((actual - actual.mean()) ** 2)
    return dict(
        model=name,
        n=len(rows),
        mae_ms=np.mean(np.abs(error)),
        mean_ape_pct=np.mean(ape),
        p95_ape_pct=np.percentile(ape, 95),
        bias_pct=error.sum() / actual.sum() * 100,
        r2=(1 - error @ error / total) if total > 0 else None,
    )


def prefill_deltas(rows):
    # Compare slopes at fixed query size. Base and per-token costs cancel.
    low, high = HELD_DEPTHS
    held = {
        (r["c"], r["p"]): r
        for r in rows
        if r["kind"] == "prefill" and r["split"] == "test"
    }
    deltas = []
    for p in sorted({p for c, p in held}):
        shallow, deep = held[low, p], held[high, p]
        for model in ("sum", "sum_c", "shared", "shared_c", "roofline"):
            actual = deep["actual_ms"] - shallow["actual_ms"]
            predicted = deep[model] - shallow[model]
            deltas.append(
                dict(
                    p=p,
                    c_low=low,
                    c_high=high,
                    model=model,
                    actual_delta_ms=actual,
                    predicted_delta_ms=predicted,
                    delta_error_ms=predicted - actual,
                    deep_error_ms=deep[model] - deep["actual_ms"],
                )
            )
    return deltas


def depth_pairs(rows):
    by_shape = {(r["c"], r["p"], r["d"], r["k"]): r["actual_ms"] for r in rows}
    pairs = []
    low, high = HELD_DEPTHS
    for r in rows:
        if r["kind"] != "mixed" or r["split"] != "test" or r["c"] != low:
            continue
        p, d, k = r["p"], r["d"], r["k"]
        pure = by_shape[high, p, 0, 0] - by_shape[low, p, 0, 0]
        mixed = by_shape[high, p, d, k] - by_shape[low, p, d, k]
        base = by_shape[0, 0, d, k]
        pairs.append(
            dict(
                c_low=low,
                c_high=high,
                p=p,
                d=d,
                k=k,
                pure_delta_ms=pure,
                mixed_delta_ms=mixed,
                difference_ms=mixed - pure,
                marginal_low_ms=by_shape[low, p, d, k] - base,
                marginal_high_ms=by_shape[high, p, d, k] - base,
            )
        )
    return pairs


def fit(out):
    manifest = json.loads((out / "manifest.json").read_text())
    rows = read_forward(out, manifest)
    model = train(rows)
    report = dict(
        units="ms, raw token counts, a=sum(c*p+p*p/2), hinge=max(0,p-256)",
        source="forward graph with sampling, one median per training shape",
        engine_validation=(
            "engine_gpu measures the worker stream, engine_exec is schedule-return "
            "to update-entry, engine_core also includes schedule and update. "
            "Engine rows are only used to score transfer."
        ),
        models={
            "shared": "single regression on pure prefills and decodes",
            "shared_c": "shared plus c, the sum of prefill prefix lengths",
            "roofline": "b + p*P + d*D + k*K + max(a*A,c*C), training-only knee",
            "sum": "independent prefill and decode models added",
            "sum_c": "sum with c added to independent prefill regression",
            "subtract_base": "sum minus shared_ms on mixed steps",
            "overlap": "max plus overlap_lambda times min",
            "split_phase": "split_prefill when p > 0, otherwise decode",
            "piecewise_phase": "piecewise_prefill when p > 0, otherwise decode",
        },
        parameters=model,
        unstable_cases=[r["case"] for r in rows if r["spread_pct"] > 2],
    )
    write_csv(out / "depth_pairs.csv", depth_pairs(rows))
    engine = out / "engine.json"
    if engine.exists():
        for step in json.loads(engine.read_text())["steps"]:
            if step["phase"] != "measure":
                continue
            for source in ("gpu", "exec", "core"):
                actual = step[source + "_ms"]
                if actual is not None:
                    rows.append(
                        dict(
                            case=step["step"],
                            split="engine_" + source,
                            kind=step["kind"],
                            **{k: step[k] for k in ("c", "p", "a", "d", "k")},
                            actual_ms=actual,
                        )
                    )
    groups = defaultdict(list)
    names = list(predict(model, rows[0]))
    for r in rows:
        r.update(predict(model, r))
        groups[r["split"], r["kind"]].append(r)
    summary = []
    for (split, kind), group in groups.items():
        for name in names:
            summary.append(dict(split=split, kind=kind, **metrics(group, name)))
        if split != "train":
            best = min(summary[-len(names) :], key=lambda r: r["mae_ms"])
            print(
                f"{split:12} {kind:8} n={len(group):4}  lowest MAE: "
                f"{best['model']} {best['mae_ms']:.3f} ms, "
                f"mean APE {best['mean_ape_pct']:.2f}%"
            )
    write_csv(out / "prefill_deltas.csv", prefill_deltas(rows))
    write_csv(out / "predictions.csv", rows)
    write_csv(out / "metrics.csv", summary)
    (out / "models.json").write_text(json.dumps(report, indent=2, allow_nan=False))
