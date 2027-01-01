# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact per-request shapes. Context lengths always exclude this step's query."""

from dataclasses import dataclass

from . import BUDGET

HELD_DEPTHS = (16 * 1024, 96 * 1024)


@dataclass(frozen=True)
class Case:
    c: int
    p: int
    decode: tuple[int, ...]
    split: str

    @property
    def name(self):
        lengths = "_".join(map(str, self.decode)) or "none"
        return f"c{self.c}_p{self.p}_d{lengths}"

    @property
    def kind(self):
        if not self.p:
            return "decode"
        return "mixed" if self.decode else "prefill"

    def requests(self):
        rows = []
        if self.p:
            rows.append(
                dict(query_len=self.p, kv_len=self.c + self.p, chunked=self.c > 0)
            )
        rows.extend(dict(query_len=1, kv_len=k + 1) for k in self.decode)
        return rows

    def features(self):
        return dict(
            c=self.c,
            p=self.p,
            a=self.p * (self.c + self.p / 2),
            d=len(self.decode),
            k=sum(self.decode),
        )


def design(quick=False):
    """Keep all 16/96 Ki-token prefill depths out of training."""
    cases = []
    depths = (0, 32, 64) if quick else (0, 8, 32, 64, 120)
    queries = (128, 512, 2048) if quick else (16, 64, 128, 256, 512, 1024, 2048)
    for c in [*(x * 1024 for x in depths), *HELD_DEPTHS]:
        for p in queries:
            split = "test" if c in HELD_DEPTHS else "train"
            cases.append(Case(c, p, (), split))

    for d in range(1, 5):
        lengths = (16, 64) if quick else (8, 32, 64, 80, 96, 120)
        for length in (*lengths, 48):
            if length * d <= 320:
                split = "test" if length == 48 else "train"
                cases.append(Case(0, 0, (length * 1024,) * d, split))
    for skew in [(16, 112), (16, 32, 96, 112)]:
        cases.append(Case(0, 0, tuple(x * 1024 for x in skew), "test"))

    backgrounds = [(64,), (32, 80)] if quick else [(64,), (32, 80), (32, 64, 96)]
    for lengths in backgrounds:
        decode = tuple(x * 1024 for x in lengths)
        full = BUDGET - len(decode)
        for depth in (32, 64):
            for p in (256, full):
                cases.append(Case(depth * 1024, p, decode, "train"))
        # Match both query length and decode background across the depth pair.
        if not any(r.p == 0 and r.decode == decode for r in cases):
            cases.append(Case(0, 0, decode, "test"))
        for c in HELD_DEPTHS:
            cases.append(Case(c, full, (), "test"))
            cases.append(Case(c, full, decode, "test"))
            if not quick:
                cases.append(Case(c, 512, decode, "test"))
    return cases
