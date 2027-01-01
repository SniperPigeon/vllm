# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the forward sweep, fit costs and check transfer to a real engine."""

import argparse
import asyncio
import json
import os
import random
from pathlib import Path

from . import BLOCK, BLOCKS, BUDGET, MAX_LEN, MODEL, REVISION, SEQS
from .cases import design
from .forward import archive, forward_command, gpu_info, run_forward, save


def plan(out, quick):
    cases = design(quick)
    random.Random(42).shuffle(cases)
    shapes = [dict(name=r.name, requests=r.requests()) for r in cases]
    save(out / "shapes.json", {"cases": shapes})
    save(
        out / "manifest.json",
        dict(
            quick=quick,
            model=MODEL,
            revision=REVISION,
            max_len=MAX_LEN,
            max_seqs=SEQS,
            budget=BUDGET,
            block=BLOCK,
            blocks=BLOCKS,
            iters=2 if quick else 5,
            samples=3 if quick else 5,
            split={r.name: r.split for r in cases},
        ),
    )
    print(f"{len(cases)} shapes in {out}", flush=True)


def export(out):
    files = (
        "manifest.json",
        "environment.json",
        "shapes.json",
        "forward.json",
        "iterations.jsonl",
        "engine.json",
        "models.json",
        "metrics.csv",
        "predictions.csv",
        "depth_pairs.csv",
        "prefill_deltas.csv",
    )
    archive(out, files)


def main():
    cli = argparse.ArgumentParser(
        prog="calibrate.sh",
        description=__doc__,
        epilog="Run setup once on the Pod, then run --out /workspace/cal-01. "
        "The forward stage saves a ZIP before AsyncLLM validation. "
        "Use engine --out DIR to add that validation to a forward-only run.",
    )
    cli.add_argument(
        "command",
        choices=[
            "plan",
            "download",
            "run",
            "forward",
            "engine",
            "fit",
            "export",
            "cpu-smoke",
        ],
    )
    cli.add_argument(
        "--out",
        type=Path,
        help="New output directory, or existing run for engine/fit/export",
    )
    cli.add_argument(
        "--quick",
        action="store_true",
        help="Smaller forward sweep and short engine validation",
    )
    args = cli.parse_args()
    command = args.command
    if command == "download":
        from .weights import download

        print(download())
        return
    if not args.out:
        cli.error("--out is required")
    out = args.out.resolve()
    if command in ("fit", "export", "engine"):
        if not (out / "forward.json").is_file():
            cli.error("Expected an existing forward run in --out")
        if args.quick:
            cli.error("The existing run already specifies its sampling plan")
    else:
        if (out.parent / (out.name + ".zip")).exists():
            cli.error("Export already exists. Choose a new output directory.")
        out.mkdir(parents=True, exist_ok=False)
    if command == "cpu-smoke":
        from .engine import run_engine

        asyncio.run(run_engine(out, None, True, cpu=True))
        return
    if command in ("plan", "run", "forward"):
        plan(out, args.quick)
        if command == "plan":
            return
    if command == "export":
        export(out)
        return
    from .fit import fit

    if command == "fit":
        fit(out)
        export(out)
        return

    info = gpu_info()
    if command == "engine":
        original = json.loads((out / "environment.json").read_text())
        for key in ("commit", "cuda", "gpu", "packages", "capability", "nvidia_smi"):
            if original[key] != info[key]:
                raise RuntimeError(f"Cannot mix different {key} configurations")
        if (out / "engine.json").exists():
            raise FileExistsError("Engine validation is already complete")
        if (out / "iterations.jsonl").exists():
            raise FileExistsError("Move incomplete iterations.jsonl aside before retry")
    else:
        save(out / "environment.json", info)
        print(f"GPU: {info['gpu']}, CUDA {info['cuda']}", flush=True)
    from .weights import download

    model_path = download()
    print(f"Validated model: {model_path}", flush=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    if command != "engine":
        print("Starting exact forward benchmarks", flush=True)
        run_forward(forward_command(out, model_path), len(design(args.quick)))
        fit(out)
        export(out)
    if command in ("run", "engine"):
        from .engine import run_engine

        quick = json.loads((out / "manifest.json").read_text())["quick"]
        print("Starting AsyncLLM validation", flush=True)
        asyncio.run(run_engine(out, model_path, quick))
        fit(out)
        export(out)


if __name__ == "__main__":
    main()
