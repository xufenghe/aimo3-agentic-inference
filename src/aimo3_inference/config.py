"""Configuration for concurrent mathematical-reasoning inference."""

from __future__ import annotations

import math
from dataclasses import dataclass


def _require_integer(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        # An integer can exceed the range of a Python float.
        return False


@dataclass(frozen=True, slots=True)
class SolverConfig:
    """Small set of orchestration knobs independent from a model backend."""

    attempts: int = 8
    workers: int = 8
    early_stop: int = 4
    min_answer: int = 0
    max_answer: int = 99_999
    entropy_floor: float = 1e-6
    minimum_completed: int = 1

    def __post_init__(self) -> None:
        for name in (
            "attempts",
            "workers",
            "early_stop",
            "min_answer",
            "max_answer",
            "minimum_completed",
        ):
            _require_integer(name, getattr(self, name))
        if self.attempts < 1:
            raise ValueError("attempts must be positive")
        if self.workers < 1:
            raise ValueError("workers must be positive")
        if not 1 <= self.early_stop <= self.attempts:
            raise ValueError("early_stop must be between 1 and attempts")
        if self.min_answer > self.max_answer:
            raise ValueError("min_answer cannot exceed max_answer")
        if not _is_finite_number(self.entropy_floor) or self.entropy_floor <= 0:
            raise ValueError("entropy_floor must be finite and positive")
        if not 1 <= self.minimum_completed <= self.attempts:
            raise ValueError("minimum_completed must be between 1 and attempts")


DEFAULT_REASONING_FAMILIES = (
    "derive a rigorous solution and verify every non-trivial step",
    "look for invariants, symmetry, parity, and extremal structure",
    "test small cases, form a conjecture, then prove or refute it",
    "try an independent route and explicitly check the final integer",
)

_TASK = "Solve the olympiad-style problem carefully."
_ANSWER_FORMAT = r"Return the final non-negative integer in \boxed{}."
DEFAULT_SYSTEM_PROMPT = (
    f"{_TASK} You may use the Python tool for exact calculation and verification. {_ANSWER_FORMAT}"
)
TOOL_FREE_SYSTEM_PROMPT = f"{_TASK} {_ANSWER_FORMAT}"


@dataclass(frozen=True, slots=True)
class MathRunnerConfig:
    """Generation and tool-loop settings for one model-backed attempt."""

    model: str
    max_tokens: int = 16_384
    temperature: float = 1.0
    top_p: float = 1.0
    top_logprobs: int = 5
    max_tool_rounds: int = 8
    request_timeout: float = 300.0
    reasoning_effort: str | None = "high"
    seed_base: int = 42
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    reasoning_families: tuple[str, ...] = DEFAULT_REASONING_FAMILIES

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("model cannot be empty")
        for name in ("max_tokens", "top_logprobs", "max_tool_rounds", "seed_base"):
            _require_integer(name, getattr(self, name))
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if not _is_finite_number(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        if not _is_finite_number(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be finite and in (0, 1]")
        if self.top_logprobs < 0:
            raise ValueError("top_logprobs cannot be negative")
        if self.max_tool_rounds < 0:
            raise ValueError("max_tool_rounds cannot be negative")
        if not _is_finite_number(self.request_timeout) or self.request_timeout <= 0:
            raise ValueError("request_timeout must be finite and positive")
        if (
            not isinstance(self.reasoning_families, tuple)
            or not self.reasoning_families
            or any(
                not isinstance(family, str) or not family.strip()
                for family in self.reasoning_families
            )
        ):
            raise ValueError(
                "reasoning_families must be a non-empty tuple of non-empty strings"
            )
