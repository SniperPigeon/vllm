# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Frozen RTX PRO 6000 Qwen3-4B BF16 costs in ms, with lengths in tokens."""

from collections.abc import Sequence
from dataclasses import dataclass

CLOCKS = ("hinge_gap", "sum_c_gap")


@dataclass(frozen=True, slots=True)
class StepOverhead:
    # Round 1 medians of core_ms - gpu_ms, excluding warmup and drain.
    decode_ms: float = 0.26399318994140586
    prefill_ms: float = 0.5794024956054642


def decode_gpu_ms(total_context: int) -> float:
    # The independent decode count coefficient was zero in round 1.
    return 7.014618736015857 + 9.78099838459921e-05 * total_context


def gpu_ms(clock: str, chunks: Sequence[tuple[int, int]], ds: Sequence[int]) -> float:
    """Predict one forward with sampling. A chunk is (prior context, query)."""
    if clock not in CLOCKS:
        raise ValueError(f"Unknown calibrated clock: {clock}")
    if not chunks:
        if not ds:
            raise ValueError("An idle step has no execution time")
        return decode_gpu_ms(sum(ds))

    p = sum(u for _, u in chunks)
    if clock == "hinge_gap":
        cost = 4.977068305425385 + 0.021117364596797975 * p
        for c, u in chunks:
            cost += (
                c / 1024 * (0.820907923702743 + 0.002049671226689018 * max(0, u - 256))
            )
    else:
        cost = 5.4617326784796605 + 0.019017029206879203 * p
        for c, u in chunks:
            cost += 0.0005499835136796164 * c + 1.8276646584298936e-06 * u * (c + u / 2)

    if ds:
        # Weight coverage by query length so a short deep tail cannot hide
        # a whole decode stream for the other, longer prefill.
        coverage = sum(c * u for c, u in chunks) / p
        cost += 0.9096128531702875 * max(0, max(ds) - coverage) / 1024
    return cost
