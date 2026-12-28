# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay a saved workload plan."""

import argparse
from pathlib import Path

import msgspec
from workload.plan import ReplayPlan


def main():
    parser = argparse.ArgumentParser(prog="python -m replay", description=__doc__)
    commands = parser.add_subparsers(dest="backend", required=True)
    cache = commands.add_parser(
        "cache", help="Offline cache replay at source timestamps"
    )
    cache.add_argument("--plan", type=Path, required=True)
    cache.add_argument(
        "--capacities",
        type=int,
        nargs="+",
        required=True,
        help="Usable KV token positions, rounded down to whole blocks",
    )
    cache.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.backend == "cache":
        from .report import run_sweep

        try:
            report = run_sweep(ReplayPlan.load(args.plan), args.capacities, args.out)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(msgspec.json.format(msgspec.json.encode(report["runs"])).decode())


if __name__ == "__main__":
    main()
