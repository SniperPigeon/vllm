# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test four frozen timing models on a second set of forward shapes."""

import argparse
import csv
import json
import math
import os
import random
from pathlib import Path

import numpy as np

from . import BLOCK, BLOCKS, BUDGET, MAX_LEN, MODEL, REVISION, SEQS
from .cases import Case
from .fit import metrics, read_measurements, write_csv
from .forward import archive, forward_command, gpu_info, run_forward, save

MODELS = ("sum_c", "sum_c_gap", "hinge_gap", "table_gap")
GROUPS = ("full", "mixed", "prefill", "decode", "anchor")
QUERIES = (
    16,
    128,
    240,
    256,
    272,
    384,
    496,
    512,
    528,
    768,
    1008,
    1024,
    1040,
    1536,
    1792,
    2045,
    2048,
)


def design():
    """Vary max decode depth, total KV and concurrency separately, in Ki tokens."""
    backgrounds = [(64, 64), (32, 96), (16, 112), (16, 96), (16, 16, 96)]
    for depth in (40, 88):
        for p in QUERIES:
            yield "prefill", depth, p, ()
        for ds in backgrounds:
            for p in (496, 512, 2045):
                yield "mixed", depth, p, ds
    for depth in (8, 40, 72, 104):
        for ds in [(80,), (64, 96), (32, 64, 104), (48, 72, 80)]:
            yield "full", depth, BUDGET - len(ds), ds
    for ds in backgrounds:
        yield "decode", 0, 0, ds
    yield "anchor", 96, 16, ()
    yield "anchor", 64, 2048, ()
    yield "anchor", 16, 2045, (32, 64, 96)


def predictions(case, cfg):
    c, p, ds = case.c, case.p, case.decode
    pre, dec = cfg["prefill_c"], cfg["decode"]
    cost = (
        pre["b"] + pre["p"] * p + pre["c"] * c + pre["a"] * p * (c + p / 2) if p else 0
    )
    decode = dec["b"] + dec["k"] * sum(ds) + dec["d"] * len(ds) if ds else 0
    base = cost + decode
    if not p or (ds and p < 512):
        return dict.fromkeys(MODELS, base)

    depth = c / 1024
    gap = cfg["gamma"] * max(0, max(ds, default=0) - c) / 1024
    hinge = np.dot((1, p, depth, depth * max(0, p - 256)), cfg["hinge"])
    lengths, intercepts, slopes = np.asarray(cfg["table"]).T
    table = np.interp(p, lengths, intercepts + slopes * depth)
    return dict(
        sum_c=base, sum_c_gap=cost + gap, hinge_gap=hinge + gap, table_gap=table + gap
    )


def targets(cfg):
    if (cfg["model"], cfg["revision"]) != (MODEL, REVISION):
        raise ValueError("Frozen model or revision does not match the benchmark")
    shapes, rows = [], []
    for group, depth, p, ds in design():
        name = f"{group}_{depth}K_{p}_" + ("_".join(map(str, ds)) or "none")
        case = Case(depth * 1024, p, tuple(k * 1024 for k in ds), "test")
        requests = case.requests()
        if (
            p + len(ds) > BUDGET
            or len(requests) > SEQS
            or max(r["kv_len"] for r in requests) > MAX_LEN
            or sum(-(-r["kv_len"] // BLOCK) for r in requests) >= BLOCKS
        ):
            raise ValueError(f"Shape outside the engine budget: {name}")
        shapes.append(dict(name=name, requests=requests))
        rows.append(
            dict(
                case=name,
                group=group,
                c=case.c,
                p=p,
                decode_contexts=",".join(map(str, case.decode)),
                **predictions(case, cfg),
            )
        )
    if len({s["name"] for s in shapes}) != len(shapes):
        raise ValueError("Duplicate case name")
    random.Random(733).shuffle(shapes)
    return shapes, rows


def plan(out):
    cfg = json.loads(Path(__file__).with_suffix(".json").read_text())
    shapes, rows = targets(cfg)
    save(out / "manifest.json", cfg)
    save(out / "shapes.json", {"cases": shapes})
    write_csv(out / "frozen.csv", rows)
    print(
        f"Round 2: {len(shapes)} shapes, "
        f"{cfg['iters'] * cfg['samples']} samples each in {out}",
        flush=True,
    )
    return len(shapes)


def score(out):
    cfg = json.loads((out / "manifest.json").read_text())
    shapes, expected = targets(cfg)
    if json.loads((out / "shapes.json").read_text())["cases"] != shapes:
        raise ValueError("Saved shapes differ from the round 2 plan")
    with (out / "frozen.csv").open() as f:
        rows = list(csv.DictReader(f))
    measured = read_measurements(out, cfg, {s["name"]: s["requests"] for s in shapes})
    for row, reference in zip(rows, expected, strict=True):
        for key, value in reference.items():
            if key in MODELS:
                row[key] = float(row[key])
                if math.isclose(row[key], value, rel_tol=1e-12):
                    continue
            elif row[key] == str(value):
                continue
            raise ValueError(f"Frozen input changed for {reference['case']}: {key}")
        result = measured[row["case"]]
        row.update(actual_ms=result["actual_ms"], spread_pct=result["spread_pct"])
        for model in MODELS:
            row[model + "_err_ms"] = row[model] - row["actual_ms"]
    write_csv(out / "observed.csv", rows)
    summary = []
    for group in GROUPS:
        subset = [r for r in rows if r["group"] == group]
        for model in MODELS:
            item = metrics(subset, model)
            summary.append(dict(group=group, **item))
            print(
                f"{group:9} {model:12} MAE {item['mae_ms']:6.2f} ms, "
                f"mean APE {item['mean_ape_pct']:6.2f}%, bias {item['bias_pct']:+6.2f}%"
            )
    write_csv(out / "comparison.csv", summary)
    archive(
        out,
        (
            "environment.json",
            "manifest.json",
            "shapes.json",
            "frozen.csv",
            "forward.json",
            "observed.csv",
            "comparison.csv",
        ),
    )


def main():
    cli = argparse.ArgumentParser(prog="calibrate-round2.sh", description=__doc__)
    cli.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Run directory (relative to fyp-exp/ or absolute)",
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan-only",
        action="store_true",
        help="Save inputs without a GPU or model download",
    )
    mode.add_argument(
        "--score-only", action="store_true", help="Rescore an existing run offline"
    )
    args = cli.parse_args()
    out = args.out.resolve()
    if args.score_only:
        for name in (
            "frozen.csv",
            "shapes.json",
            "manifest.json",
            "forward.json",
            "environment.json",
        ):
            if not (out / name).is_file():
                cli.error(f"Missing round 2 input: {out / name}")
    else:
        if out.exists() or (out.parent / (out.name + ".zip")).exists():
            cli.error("Choose a fresh output path")
        out.mkdir(parents=True)
        total = plan(out)
        if args.plan_only:
            return
        from .weights import download

        info = gpu_info()
        save(out / "environment.json", info)
        print(f"GPU: {info['gpu']}, CUDA {info['cuda']}", flush=True)
        model_path = download()
        os.environ["HF_HUB_OFFLINE"] = "1"
        run_forward(forward_command(out, model_path), total)
    score(out)


if __name__ == "__main__":
    main()
