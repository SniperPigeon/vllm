# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate the pinned Qwen snapshot before either GPU process starts."""

import json
from pathlib import Path

from safetensors import SafetensorError, safe_open

from . import MODEL, REVISION

INDEX = "model.safetensors.index.json"
SHARDS = {f"model-{i:05d}-of-00003.safetensors" for i in range(1, 4)}
FILES = [
    "config.json",
    INDEX,
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    *sorted(SHARDS),
]


def valid(path, name, size=None):
    try:
        if not path.is_file() or not path.stat().st_size:
            return False
        if size is not None and path.stat().st_size != size:
            return False
        if name.endswith(".json"):
            data = json.loads(path.read_bytes())
            if not isinstance(data, dict) or not data:
                return False
            if name == "config.json":
                return (
                    data.get("model_type") == "qwen3"
                    and data.get("num_hidden_layers") == 36
                )
            if name == INDEX:
                return set(data["weight_map"].values()) == SHARDS
        if name in SHARDS:
            # Read tensor metadata and offsets only, never materialize weights.
            with safe_open(path, framework="np") as f:
                return bool(f.keys())
        return True
    except (OSError, ValueError, KeyError, AttributeError, SafetensorError):
        return False


def prepare(api, local, snapshot):
    if all(valid(local / name, name) for name in FILES):
        return str(local)
    bad = [name for name in FILES if not valid(snapshot / name, name)]
    if not bad:
        return str(snapshot)

    print(
        f"Invalid snapshot entries: {', '.join(bad)}. Repairing in {local}", flush=True
    )
    # Some mounted volumes expose a link as plain text. Reuse its original
    # blob by Hub metadata, without modifying the shared snapshot.
    info = api.model_info(MODEL, revision=REVISION, files_metadata=True)
    files = {f.rfilename: f for f in info.siblings}
    local.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest, meta = local / name, files[name]
        if valid(dest, name, meta.size):
            continue
        if dest.is_symlink():
            dest.unlink()
        blob_id = meta.lfs.sha256 if meta.lfs else meta.blob_id
        sources = [snapshot / name]
        if blob_id:
            sources.append(snapshot.parent.parent / "blobs" / blob_id)
        for src in sources:
            if valid(src, name, meta.size):
                print(f"Reusing {src.name} for {name}", flush=True)
                link = local / (name + ".link")
                link.symlink_to(src.resolve())
                link.replace(dest)
                break
        else:
            print(f"Downloading a fresh {name}", flush=True)
            api.hf_hub_download(
                MODEL, name, revision=REVISION, local_dir=local, force_download=True
            )
        if not valid(dest, name, meta.size):
            raise ValueError(f"Model file failed validation after repair: {dest}")
    return str(local)


def download():
    from huggingface_hub.constants import HF_HUB_CACHE

    from vllm.transformers_utils.repo_utils import hf_api

    local = Path.home() / ".local" / "share" / "fyp-calibration" / REVISION
    repo = Path(HF_HUB_CACHE) / ("models--" + MODEL.replace("/", "--"))
    snapshot = repo / "snapshots" / REVISION
    if not snapshot.exists() and not repo.resolve().is_relative_to("/workspace"):
        snapshot = Path(
            hf_api().snapshot_download(MODEL, revision=REVISION, allow_patterns=FILES)
        )
    return prepare(hf_api(), local, snapshot)
