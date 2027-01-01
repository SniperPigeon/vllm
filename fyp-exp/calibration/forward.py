# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared CUDA forward benchmark and run archive helpers."""

import importlib.metadata as metadata
import json
import subprocess
import sys
from datetime import UTC, datetime
from zipfile import ZIP_DEFLATED, ZipFile

from . import BLOCK, BLOCKS, BUDGET, MAX_LEN, SEQS, VERSION


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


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


def archive(out, files):
    path = out.parent / (out.name + ".zip")
    tmp = path.with_suffix(".zip.part")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for file in files:
            if (out / file).is_file():
                z.write(out / file, f"{out.name}/{file}")
    tmp.replace(path)
    print(f"Exported {path}", flush=True)
