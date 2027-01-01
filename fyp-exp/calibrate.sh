#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Run from a clone on a single CUDA Pod. Relative paths start at fyp-exp/.
set -euo pipefail
cd "$(dirname "$0")"
venv="${CALIBRATION_VENV:-$PWD/../.venv}"
export VLLM_NO_USAGE_STATS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"

if [[ ${1:-} == setup ]]; then
    command -v uv >/dev/null || { echo "Install uv first." >&2; exit 1; }
    if [[ ! -x "$venv/bin/python" ]]; then
        uv venv "$venv" --python 3.12
    fi
    # The calibration branch has no vLLM patches. Use the matching release wheel.
    uv pip install --python "$venv/bin/python" 'vllm==0.35.0' scipy --torch-backend=auto
    PATH="$venv/bin:$PATH" "$venv/bin/vllm" download-kernels
    exec "$venv/bin/python" -m calibration download
fi

if [[ ! -x "$venv/bin/python" ]]; then
    echo "Run bash fyp-exp/calibrate.sh setup first." >&2
    exit 1
fi
exec "$venv/bin/python" -m calibration "$@"
