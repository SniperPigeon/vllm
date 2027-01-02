# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay a P3 workload with a cache, scheduler or synchronous engine."""

import argparse
import asyncio
from pathlib import Path

import msgspec
from service_time import CLOCKS, StepOverhead
from workload.plan import ReplayPlan


def main():
    parser = argparse.ArgumentParser(prog="python -m replay", description=__doc__)
    commands = parser.add_subparsers(dest="backend", required=True)
    cache = commands.add_parser("cache", help="Replay fixed source intervals")
    scheduler = commands.add_parser(
        "scheduler", help="Simulate concurrent sessions with sequential requests"
    )
    engine = commands.add_parser("engine", help="Run a P3 plan on one AsyncLLM")
    engine.add_argument("--capacity", type=int, required=True)
    group = engine.add_mutually_exclusive_group()
    group.add_argument("--model-path", type=Path, help="Local pinned Qwen3 snapshot")
    group.add_argument(
        "--cpu-dummy",
        action="store_true",
        help="Smoke test with 32-token fixture blocks",
    )
    for sub in (cache, scheduler, engine):
        sub.add_argument("--plan", type=Path, required=True)
        sub.add_argument(
            "--eviction-policy", choices=["lru", "rr", "tiered_rr"], default="lru"
        )
        sub.add_argument("--out", type=Path, required=True)
    for sub in (cache, scheduler):
        sub.add_argument(
            "--capacities",
            type=int,
            nargs="+",
            required=True,
            help="Usable KV token positions, rounded down to whole blocks",
        )
    clocks = scheduler.add_mutually_exclusive_group()
    clocks.add_argument(
        "--clock", choices=CLOCKS, help="RTX PRO 6000 model (default hinge_gap)"
    )
    scheduler.add_argument(
        "--no-cpu-overhead",
        action="store_true",
        help="Use only the predicted forward time",
    )
    clocks.add_argument(
        "--step-ms",
        type=float,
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
        if args.backend == "engine":
            from .engine import run_engine

            summary = asyncio.run(
                run_engine(
                    ReplayPlan.load(args.plan),
                    args.capacity,
                    args.eviction_policy,
                    args.out,
                    str(args.model_path.resolve()) if args.model_path else None,
                    args.cpu_dummy,
                )
            )
            print(msgspec.json.format(msgspec.json.encode(summary)).decode())
            return
        options = None
        if args.backend == "scheduler":
            from .scheduler import ScheduleOptions

            options = ScheduleOptions(
                step_ms=args.step_ms,
                clock=args.clock,
                overhead=StepOverhead(0, 0) if args.no_cpu_overhead else StepOverhead(),
                prefill_alpha=args.prefill_alpha,
                prefill_beta=args.prefill_beta,
                max_num_batched_tokens=args.max_num_batched_tokens,
                max_num_seqs=args.max_num_seqs,
            )
        report = run_sweep(
            ReplayPlan.load(args.plan),
            args.capacities,
            args.out,
            scheduling=options,
            eviction_policy=args.eviction_policy,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(msgspec.json.format(msgspec.json.encode(report["runs"])).decode())


if __name__ == "__main__":
    main()
