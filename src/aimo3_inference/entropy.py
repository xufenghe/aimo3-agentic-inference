"""Uncertainty utilities for truncated token distributions."""

from __future__ import annotations

import math
from array import array
from collections.abc import Iterable, Mapping


def shannon_entropy_from_logprobs(logprobs: Mapping[object, float]) -> float:
    """Compute base-2 entropy after renormalizing the supplied top log-probabilities."""

    finite_values = [value for value in logprobs.values() if math.isfinite(value)]
    if not finite_values:
        return math.inf
    maximum = max(finite_values)
    probabilities = [math.exp(value - maximum) for value in finite_values]
    mass = sum(probabilities)
    if mass <= 0:
        return math.inf
    normalized = (probability / mass for probability in probabilities)
    return -sum(p * math.log2(p) for p in normalized if p > 0)


class TokenEntropyAccumulator:
    """Keep one double per usable token, preserving summation order across rounds."""

    def __init__(self) -> None:
        self._values = array("d")

    def update(self, rows: Iterable[Mapping[object, float]]) -> None:
        for row in rows:
            entropy = shannon_entropy_from_logprobs(row)
            if math.isfinite(entropy):
                self._values.append(entropy)

    @property
    def mean(self) -> float:
        return sum(self._values) / len(self._values) if self._values else math.inf


def mean_token_entropy(rows: Iterable[Mapping[object, float]]) -> float:
    """Return mean finite token entropy, or infinity when no usable rows exist."""

    accumulator = TokenEntropyAccumulator()
    accumulator.update(rows)
    return accumulator.mean
