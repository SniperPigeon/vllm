# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest
from calibration.engine import join_steps


def test_delayed_timings_require_original_step_and_workload(tmp_path):
    path = tmp_path / "timings.jsonl"
    steps = [
        dict(step=i, phase="measure", kind=kind, p=p, c=0, d=d, k=d * 128)
        for i, (kind, p, d) in enumerate(
            [("prefill", 128, 0), ("decode", 0, 1), ("mixed", 127, 1)]
        )
    ]
    events = [
        dict(index=i, elapsed=i + 1, **{k: r[k] for k in ("p", "c", "d", "k")})
        for i, r in enumerate(steps)
    ]

    def collect(records):
        path.write_text("\n".join(json.dumps(r) for r in steps + records))
        return join_steps(path, cpu=False)

    assert [r["gpu_ms"] for r in collect(events[::-1])] == [
        r["elapsed"] for r in events
    ]
    with pytest.raises(ValueError, match="Missing"):
        collect(events[:-1])
    with pytest.raises(ValueError, match="mismatch"):
        collect(events + events[:1])
    events[0]["c"] += 1
    with pytest.raises(ValueError, match="mismatch"):
        collect(events)
