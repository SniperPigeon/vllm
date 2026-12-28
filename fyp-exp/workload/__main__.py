# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generate one replay plan from a JSON configuration."""

import argparse
from pathlib import Path

import msgspec

from . import iter_workload
from .generator import generate_plan
from .plan import PlanConfig


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--sessions", type=Path, help="JSON array of [namespace, session_id] pairs"
    )
    args = cli.parse_args()
    if args.out.exists():
        cli.error(f"Output already exists: {args.out}")
    config = msgspec.json.decode(args.config.read_bytes(), type=PlanConfig)
    ids = None
    if args.sessions:
        ids = set(
            msgspec.json.decode(args.sessions.read_bytes(), type=list[tuple[str, str]])
        )
    spaces = {w.namespace for w in config.windows}
    trees = iter_workload(
        args.data, dataset=config.dataset, namespaces=None if None in spaces else spaces
    )
    plan = generate_plan(trees, config, session_ids=ids)
    plan.save(args.out)
    print(msgspec.json.format(msgspec.json.encode(plan.summary)).decode())


if __name__ == "__main__":
    main()
