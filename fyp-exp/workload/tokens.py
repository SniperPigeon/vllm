# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy, deterministic token generation for a fixed target vocabulary."""

from dataclasses import dataclass
from math import gcd
from random import Random

from .plan import PlanConfig, ReplayRequest, block_key


@dataclass(slots=True)
class TokenPayload:
    prompt_token_ids: list[int]
    trace_decode_token_ids: list[int]


class TokenMapper:
    def __init__(self, config: PlanConfig):
        self.seed = config.seed
        t = config.tokens
        excluded = set(t.exclude)
        self.inputs = [i for i in range(t.first, t.split) if i not in excluded]
        self.outputs = [i for i in range(t.split, t.stop) if i not in excluded]
        self._permutations: dict[int, tuple[int, int, int]] = {}

    def _permutation(self, size: int) -> tuple[int, int, int]:
        if size not in self._permutations:
            modulus = len(self.inputs) ** size
            rng = Random(f"input/{self.seed}/{size}")
            a = rng.randrange(1, modulus)
            while gcd(a, modulus) != 1:
                a = rng.randrange(1, modulus)
            self._permutations[size] = (modulus, a, rng.randrange(modulus))
        return self._permutations[size]

    def materialize(self, request: ReplayRequest) -> TokenPayload:
        # An affine permutation of all fixed-length words keeps block IDs distinct.
        size = request.block_size
        modulus, a, b = self._permutation(size)
        prompt = []
        for block in request.block_ids:
            key = block_key(request.mapping_scope, block)
            if block < 0 or key >= modulus:
                raise ValueError("Block ID exceeds the available token alphabet")
            word = (key * a + b) % modulus
            for _ in range(size):
                word, digit = divmod(word, len(self.inputs))
                prompt.append(self.inputs[digit])
        rng = Random(f"output/{self.seed}/{request.request_id}")
        decode = rng.choices(self.outputs, k=request.output_len)
        return TokenPayload(prompt, decode)
