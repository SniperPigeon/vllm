# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay a saved workload plan on the local CPU."""

import argparse
from pathlib import Path

import msgspec
from workload.plan import ReplayPlan


def main():
    parser = argparse.ArgumentParser(prog="python -m replay", description=__doc__)
    commands = parser.add_subparsers(dest="backend", required=True)
    cache = commands.add_parser("cache", help="Replay fixed source intervals")
    scheduler = commands.add_parser(
        "scheduler", help="Simulate synchronous vLLM batches"
    )
    for sub in (cache, scheduler):
        sub.add_argument("--plan", type=Path, required=True)
        sub.add_argument(
            "--capacities",
            type=int,
            nargs="+",
            required=True,
            help="Usable KV token positions, rounded down to whole blocks",
        )
        sub.add_argument("--out", type=Path, required=True)
    scheduler.add_argument(
        "--mode",
        choices=("open", "closed"),
        default="closed",
        help="Respect plan dependencies (default) or force source arrivals (open)",
    )
    scheduler.add_argument(
        "--step-ms",
        type=float,
        required=True,
        help="Base virtual milliseconds per batch, not measured GPU time",
    )
    scheduler.add_argument(
        "--prefill-alpha",
        type=float,
        default=0.0,
        help="Extra milliseconds per computed prompt token",
    )
    scheduler.add_argument(
        "--prefill-beta",
        type=float,
        default=0.0,
        help="Extra milliseconds per computed prompt token per unit of context depth",
    )
    scheduler.add_argument("--max-num-batched-tokens", type=int, default=2048)
    scheduler.add_argument("--max-num-seqs", type=int, default=4)
    args = parser.parse_args()

    from .report import run_sweep

    try:
        options = None
        if args.backend == "scheduler":
            from .scheduler import ScheduleOptions

            options = ScheduleOptions(
                step_ms=args.step_ms,
                prefill_alpha=args.prefill_alpha,
                prefill_beta=args.prefill_beta,
                mode=args.mode,
                max_num_batched_tokens=args.max_num_batched_tokens,
                max_num_seqs=args.max_num_seqs,
            )
        report = run_sweep(
            ReplayPlan.load(args.plan), args.capacities, args.out, scheduling=options
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(msgspec.json.format(msgspec.json.encode(report["runs"])).decode())


if __name__ == "__main__":
    main()
