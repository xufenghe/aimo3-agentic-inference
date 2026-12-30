"""Replay saved attempt metadata through deterministic consensus policies."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .consensus import InverseEntropyConsensus
from .dataset import _load_json_line, _parse_identifier, wilson_interval
from .models import AttemptResult


@dataclass(frozen=True, slots=True)
class ReplayRecord:
    id: str
    attempts: tuple[AttemptResult, ...]
    expected: int | None = None


def read_replay_jsonl(path: str | Path) -> Iterator[ReplayRecord]:
    """Read replay records without accepting problem text or model reasoning."""

    source = Path(path)
    id_lines: dict[str, int] = {}
    with source.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            row = _load_json_line(raw, source=source, line_number=line_number)
            record = _parse_replay_record(row, source=source, line_number=line_number)
            if record.id in id_lines:
                raise ValueError(
                    f"{source}:{line_number}: duplicate id {record.id!r}; "
                    f"first seen on line {id_lines[record.id]}"
                )
            id_lines[record.id] = line_number
            yield record


def summarize_replay(records: Iterable[ReplayRecord]) -> dict[str, Any]:
    """Compare vote-only and inverse-entropy selections in one pass."""

    selector = InverseEntropyConsensus()
    total = scored = 0
    disagreements = scored_disagreements = 0
    vote_answered = entropy_answered = 0
    vote_correct = entropy_correct = 0
    both_correct = both_incorrect = 0

    for record in records:
        vote_answer = _select_vote_only(record.attempts)
        entropy_answer = selector.select(record.attempts)
        disagree = vote_answer != entropy_answer
        total += 1
        vote_answered += int(vote_answer is not None)
        entropy_answered += int(entropy_answer is not None)
        disagreements += int(disagree)

        if record.expected is None:
            continue
        scored += 1
        scored_disagreements += int(disagree)
        vote_matches = vote_answer == record.expected
        entropy_matches = entropy_answer == record.expected
        vote_correct += int(vote_matches)
        entropy_correct += int(entropy_matches)
        both_correct += int(vote_matches and entropy_matches)
        both_incorrect += int(not vote_matches and not entropy_matches)

    def policy_summary(answered: int, correct: int) -> dict[str, Any]:
        return {
            "answered_records": answered,
            "coverage": answered / total if total else None,
            "correct": correct if scored else None,
            "accuracy": correct / scored if scored else None,
            "accuracy_95_ci": wilson_interval(correct, scored),
        }

    return {
        "records": total,
        "scored_records": scored,
        "disagreements": disagreements,
        "policies": {
            "vote_only": policy_summary(vote_answered, vote_correct),
            "inverse_entropy": policy_summary(entropy_answered, entropy_correct),
        },
        "comparison": {
            "scored_disagreements": scored_disagreements,
            "both_correct": both_correct,
            "vote_only_only_correct": vote_correct - both_correct,
            "inverse_entropy_only_correct": entropy_correct - both_correct,
            "both_incorrect": both_incorrect,
            "accuracy_delta": (entropy_correct - vote_correct) / scored if scored else None,
        },
    }


def _select_vote_only(attempts: Sequence[AttemptResult]) -> int | None:
    counts = Counter(
        item.answer for item in attempts if item.answer is not None and not item.has_error
    )
    if not counts:
        return None
    most_votes = max(counts.values())
    return min(answer for answer, votes in counts.items() if votes == most_votes)


def _parse_replay_record(row: Any, *, source: Path, line_number: int) -> ReplayRecord:
    prefix = f"{source}:{line_number}"
    if not isinstance(row, dict):
        raise ValueError(f"{prefix}: each row must be a JSON object")
    _reject_unknown_fields(row, allowed={"id", "expected", "attempts"}, prefix=prefix)
    expected = row.get("expected")
    if expected is not None and (isinstance(expected, bool) or not isinstance(expected, int)):
        raise ValueError(f"{prefix}: expected must be an integer or null")
    raw_attempts = row.get("attempts")
    if not isinstance(raw_attempts, list):
        raise ValueError(f"{prefix}: attempts must be a list")

    attempts = []
    for attempt_id, raw_attempt in enumerate(raw_attempts):
        if not isinstance(raw_attempt, dict):
            raise ValueError(f"{prefix}: attempt {attempt_id} must be a JSON object")
        _reject_unknown_fields(
            raw_attempt,
            allowed={"answer", "mean_entropy", "has_error"},
            prefix=f"{prefix}: attempt {attempt_id}",
        )
        answer = raw_attempt.get("answer")
        if answer is not None and (isinstance(answer, bool) or not isinstance(answer, int)):
            raise ValueError(f"{prefix}: attempt {attempt_id} answer must be an integer or null")
        raw_entropy = raw_attempt.get("mean_entropy")
        entropy = _parse_mean_entropy(raw_entropy, prefix=f"{prefix}: attempt {attempt_id}")
        has_error = raw_attempt.get("has_error", False)
        if not isinstance(has_error, bool):
            raise ValueError(f"{prefix}: attempt {attempt_id} has_error must be a boolean")
        finish_reason = "error" if has_error else "completed"
        attempts.append(AttemptResult(attempt_id, answer, entropy, finish_reason=finish_reason))

    return ReplayRecord(
        id=_parse_identifier(row.get("id", line_number), prefix=prefix),
        attempts=tuple(attempts),
        expected=expected,
    )


def _parse_mean_entropy(value: Any, *, prefix: str) -> float:
    if value is None:
        return math.inf
    message = f"{prefix} mean_entropy must be a finite non-negative number or null"
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(message)
    try:
        entropy = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(entropy) or entropy < 0:
        raise ValueError(message)
    return entropy


def _reject_unknown_fields(row: dict[str, Any], *, allowed: set[str], prefix: str) -> None:
    unknown = set(row).difference(allowed)
    if unknown:
        fields = ", ".join(sorted(str(field) for field in unknown))
        raise ValueError(f"{prefix}: unsupported fields: {fields}")
