# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from unittest.mock import Mock

import numpy as np
import pytest
from calibration.weights import FILES, INDEX, REVISION, SHARDS, prepare
from safetensors.numpy import save


def test_recover_broken_snapshot_without_redownloading_valid_weights(tmp_path):
    snapshot = tmp_path / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    api = Mock()
    files = []
    weights = save({"x": np.ones(1, dtype=np.float32)})
    for name in FILES:
        data = b'{"ok":true}'
        if name in SHARDS:
            data = weights
        elif name == "config.json":
            data = b'{"model_type":"qwen3","num_hidden_layers":36}'
        elif name == INDEX:
            data = json.dumps({"weight_map": {s: s for s in SHARDS}}).encode()
        (snapshot / name).write_bytes(data)
        files.append(Mock(rfilename=name, size=len(data), blob_id=name, lfs=None))
    api.model_info.return_value.siblings = files
    local = tmp_path / "local"
    assert prepare(api, local, snapshot) == str(snapshot)
    api.model_info.assert_not_called()

    # Simulate a link exposed as file contents, a bad shard and an empty JSON.
    (snapshot / "config.json").rename(blobs / "config.json")
    (snapshot / "config.json").write_text("../../blobs/config.json")
    shard = sorted(SHARDS)[0]
    (snapshot / shard).rename(blobs / "weights")
    next(f for f in files if f.rfilename == shard).lfs = Mock(sha256="weights")
    (snapshot / shard).write_bytes(bytes(len(weights)))
    (snapshot / INDEX).write_bytes(b"")
    with pytest.raises(ValueError, match="failed validation"):
        prepare(api, local, snapshot)
    api.hf_hub_download.reset_mock()

    def fetch(model, name, **kwargs):
        assert name == INDEX and kwargs["force_download"]
        (kwargs["local_dir"] / name).write_text(
            json.dumps({"weight_map": {s: s for s in SHARDS}})
        )

    api.hf_hub_download.side_effect = fetch
    assert prepare(api, local, snapshot) == str(local)
    assert (local / shard).samefile(blobs / "weights")
    assert (snapshot / INDEX).read_bytes() == b""
    assert prepare(api, local, snapshot) == str(local)
    api.hf_hub_download.assert_called_once()
