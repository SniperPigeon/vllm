# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the forward sweep, fit costs and check transfer to a real engine."""

import argparse
import asyncio
import importlib.metadata as metadata
import json
import os
import random
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from . import BLOCK, BLOCKS, BUDGET, MAX_LEN, MODEL, REVISION, SEQS, VERSION
from .cases import design


def download():
    from vllm.transformers_utils.repo_utils import hf_api

    return hf_api().snapshot_download(
        MODEL,
        revision=REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.model", "merges.txt"],
    )


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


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


def gpu_info():
    import torch

    import vllm
    from vllm.platforms import current_platform

    if metadata.version("vllm").split("+")[0] != VERSION:
        raise RuntimeError(f"Expected vLLM {VERSION}. Run setup in a fresh checkout.")
    if (
        not current_platform.is_cuda()
        or torch.bfloat16 not in current_platform.supported_dtypes
    ):
        raise RuntimeError("Expected a CUDA device with BF16 support")
    if torch.accelerator.device_count() != 1:
        raise RuntimeError("Select one card with CUDA_VISIBLE_DEVICES")
    total = current_platform.get_device_total_memory()
    if total < (BLOCKS * BLOCK * 147456 + (10 << 30)):
        raise RuntimeError("Insufficient VRAM for 350K KV, weights and workspace")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    )
    gpu = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,power.limit",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    )
    return dict(
        started_utc=datetime.now(UTC).isoformat(),
        commit=commit.stdout.strip(),
        python=sys.version,
        vllm_source=vllm.__file__,
        packages={
            k: metadata.version(k)
            for k in ("torch", "vllm", "numpy", "scipy", "transformers")
        },
        cuda=torch.version.cuda,
        gpu=current_platform.get_device_name(),
        memory=total,
        capability=list(current_platform.get_device_capability()),
        nvidia_smi=gpu.stdout.strip(),
    )


def forward_command(out, model_path):
    cfg = json.loads((out / "manifest.json").read_text())
    return [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "bench",
        "forward",
        "--model",
        model_path,
        "--load-format",
        "auto",
        "--generation-config",
        "vllm",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(MAX_LEN),
        "--block-size",
        str(BLOCK),
        "--max-num-batched-tokens",
        str(BUDGET),
        "--max-num-seqs",
        str(SEQS),
        "--num-gpu-blocks-override",
        str(BLOCKS),
        "--no-async-scheduling",
        "--shapes",
        str(out / "shapes.json"),
        "--kv-len-jitter",
        "0",
        "--iters",
        str(cfg["iters"]),
        "--samples",
        str(cfg["samples"]),
        "--seed",
        "42",
        "--output-json",
        str(out / "forward.json"),
    ]


def run_forward(command, total):
    from tqdm import tqdm

    # vLLM prints one flushed summary per shape, outside the CUDA timing scope.
    with (
        subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as proc,
        tqdm(total=total, desc="Forward", unit="case", dynamic_ncols=True) as bar,
    ):
        for line in proc.stdout:
            _, marker, detail = line.partition("[forward] ")
            if marker:
                bar.set_postfix_str(detail.partition(":")[0], refresh=False)
                bar.update()
                if sys.stdout.isatty():
                    continue
            bar.write(line, end="")
        if code := proc.wait():
            raise subprocess.CalledProcessError(code, command)


def export(out):
    path = out.parent / (out.name + ".zip")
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
    tmp = path.with_suffix(".zip.part")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for file in files:
            if (out / file).is_file():
                z.write(out / file, f"{out.name}/{file}")
    tmp.replace(path)
    print(f"Exported {path}", flush=True)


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
    model_path = download()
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
