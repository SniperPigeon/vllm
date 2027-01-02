# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Audit both fixed clocks on existing exports without running or fitting a model."""

import argparse
import csv
import json
import math
import shutil
from dataclasses import asdict
from pathlib import Path
from statistics import median

from service_time import CLOCKS, StepOverhead, decode_gpu_ms, gpu_ms

from . import MODEL, REVISION
from .cases import design
from .fit import metrics, read_forward, read_measurements, write_csv
from .forward import save
from .round2 import targets


def engine_rows(engine):
    """Recover decode lengths only for the two recorded staggered admission waves."""
    rows = []
    overhead = StepOverhead()
    ds = []
    for r in engine["steps"]:
        if r["phase"] != "measure":
            continue
        chunks = r["prefills"]
        if not chunks:
            ds = []
        else:
            ds = [c + 1 for c in ds]
            if len(ds) < r["d"]:
                ds.append(r["k"] - sum(ds))
            if len(ds) != r["d"] or sum(ds) != r["k"] or any(c <= 0 for c in ds):
                raise ValueError("Cannot infer contexts outside the calibration waves")
        row = dict(case=r["step"], group=r["kind"], actual_ms=r["core_ms"])
        cpu = overhead.prefill_ms if chunks else overhead.decode_ms
        for clock in CLOCKS:
            gpu = gpu_ms(clock, chunks, ds) if chunks else decode_gpu_ms(r["k"])
            row[clock] = gpu + cpu
        rows.append(row)
    return rows


def audit(first, second, out):
    def manifest(path):
        cfg = json.loads((path / "manifest.json").read_text())
        if (cfg["model"], cfg["revision"]) != (MODEL, REVISION):
            raise ValueError("Incompatible model")
        return cfg

    engine = json.loads((first / "engine.json").read_text())
    measured = [s for s in engine["steps"] if s["phase"] == "measure"]
    deltas = [s["core_ms"] - s["gpu_ms"] for s in measured]
    observed = StepOverhead(
        *(
            median(t for t, s in zip(deltas, measured) if bool(s["p"]) == has_prefill)
            for has_prefill in (False, True)
        )
    )
    if observed != StepOverhead():
        raise ValueError("Engine export differs from the frozen overhead source")
    cases = {c.name: c for c in design()}
    test = []
    for r in read_forward(first, manifest(first)):
        if r["split"] == "test":
            case = cases[r["case"]]
            chunks = [(case.c, case.p)] if case.p else []
            test.append(
                dict(
                    case=case.name,
                    group=case.kind,
                    actual_ms=r["actual_ms"],
                    **{k: gpu_ms(k, chunks, case.decode) for k in CLOCKS},
                )
            )

    cfg = manifest(second)
    shapes, final = targets(cfg)
    measured2 = read_measurements(
        second, cfg, {s["name"]: s["requests"] for s in shapes}
    )
    with (second / "frozen.csv").open() as f:
        blind = {r["case"]: r for r in csv.DictReader(f)}
    for r in final:
        name = r["case"]
        r["actual_ms"] = measured2[name]["actual_ms"]
        for clock in CLOCKS:
            r["blind_" + clock] = float(blind[name][clock])
            if (
                not r["p"] or not r["decode_contexts"] or r["p"] >= 512
            ) and not math.isclose(r[clock], r["blind_" + clock], rel_tol=1e-12):
                raise ValueError(f"Unexpected coefficient change for {name}")
    groups = {
        "round1_test": test,
        "round1_engine_core": engine_rows(engine),
        "round2": final,
    }
    out.mkdir(parents=True, exist_ok=False)
    summary = []
    for split, rows in groups.items():
        write_csv(out / (split + ".csv"), rows)
        for group in dict.fromkeys(r["group"] for r in rows):
            g = [r for r in rows if r["group"] == group]
            for clock in CLOCKS:
                summary.append(dict(split=split, group=group, **metrics(g, clock)))
    write_csv(out / "final_errors.csv", summary)
    shutil.copyfile(second / "comparison.csv", out / "round2_blind.csv")
    save(
        out / "overhead.json",
        dict(
            median_ms=asdict(observed),
            n=len(measured),
            note=(
                "Round 1 measure only. Applied once to engine_core, never to forward. "
                "Round 2 rescored after removing the short-query branch."
            ),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.first, args.second, args.out)
