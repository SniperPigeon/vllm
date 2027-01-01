#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Run from a clone on a single CUDA Pod. Relative paths start at fyp-exp/.
set -euo pipefail
cd "$(dirname "$0")"
venv="${CALIBRATION_VENV:-$PWD/../.venv}"
# RunPod volumes can reject chmod on native libraries, even as root.
if [[ $(pwd -P) == /workspace/* && -z ${CALIBRATION_VENV:-} && ! -x "$venv/bin/vllm" ]]; then
    venv="$HOME/.local/share/fyp-calibration/.venv"
fi
# Keep download scratch files off the volume when repairing a broken Hub cache.
export HF_XET_CACHE="${HF_XET_CACHE:-$HOME/.local/share/fyp-calibration/xet}"
export VLLM_NO_USAGE_STATS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"

if [[ ${1:-} == setup ]]; then
    command -v uv >/dev/null || { echo "Install uv first." >&2; exit 1; }
    cache=$(uv cache dir)
    if [[ -d $cache ]]; then
        cache=$(cd "$cache" && pwd -P)
    fi
    if [[ $cache == /workspace || $cache == /workspace/* ]]; then
        export UV_CACHE_DIR="/tmp/fyp-uv-cache-$UID"
    fi
    if [[ ${TMPDIR:-} == /workspace || ${TMPDIR:-} == /workspace/* ]]; then
        export TMPDIR=/tmp
    fi
    echo "[1/3] Installing into $venv with uv cache $(uv cache dir)"
    if [[ ! -x "$venv/bin/python" ]]; then
        uv venv "$venv" --python 3.12
    fi
    # The calibration branch has no vLLM patches. Use the matching release wheel.
    # FlashInfer uses python -m pip download to select the visible GPU's provider.
    uv pip install --python "$venv/bin/python" 'vllm==0.35.0' scipy pip --torch-backend=auto
    echo "[2/3] Downloading FlashInfer kernels for visible GPUs"
    VIRTUAL_ENV="$venv" PATH="$venv/bin:$PATH" FLASHINFER_DISABLE_VERSION_CHECK=1 \
        "$venv/bin/python" -m flashinfer download-kernels --mode minimal
    echo "[3/3] Downloading Qwen3 weights"
    exec "$venv/bin/python" -m calibration download
fi

if [[ ! -x "$venv/bin/python" ]]; then
    echo "Run bash fyp-exp/calibrate.sh setup first." >&2
    exit 1
fi
if [[ ${1:-} == round2 ]]; then
    shift
    exec "$venv/bin/python" -m calibration.round2 "$@"
fi
exec "$venv/bin/python" -m calibration "$@"
