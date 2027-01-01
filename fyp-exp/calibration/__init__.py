# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-GPU calibration with the vLLM v0.35.0 forward benchmark."""

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
VERSION = "0.35.0"
MAX_LEN = 131072
BUDGET = 2048
SEQS = 4
BLOCK = 16
CAPACITY = 350000
BLOCKS = CAPACITY // BLOCK + 1
