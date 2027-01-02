"""Small JSONL dataset helpers for local evaluation."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from .models import ProblemRecord


def read_jsonl(path: str | Path) -> Iterator[ProblemRecord]:
    """Read records with ``id``, ``problem``, and optional integer ``answer`` fields."""

    source = Path(path)
    id_lines: dict[str, int] = {}
    with source.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            row = _load_json_line(raw, source=source, line_number=line_number)
            record = _parse_record(row, source=source, line_number=line_number)
            if record.id in id_lines:
                raise ValueError(
                    f"{source}:{line_number}: duplicate id {record.id!r}; "
                    f"first seen on line {id_lines[record.id]}"
                )
            id_lines[record.id] = line_number
            yield record


def _load_json_line(raw: str, *, source: Path, line_number: int) -> Any:
    """Decode one row without silently replacing repeated object fields."""

    def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"{source}:{line_number}: duplicate JSON field {key!r}")
            obj[key] = value
        return obj

    try:
        return json.loads(raw, object_pairs_hook=unique_fields)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}:{line_number}: invalid JSON") from exc


def accuracy(rows: Iterable[tuple[int | None, int | None]]) -> float | None:
    """Return exact-match accuracy for rows that contain a gold answer."""

    scored = [(predicted, expected) for predicted, expected in rows if expected is not None]
    if not scored:
        return None
    return sum(predicted == expected for predicted, expected in scored) / len(scored)


def wilson_interval(successes: int, total: int) -> tuple[float, float] | None:
    """Return a 95% Wilson score interval for a binomial proportion."""

    if (
        isinstance(successes, bool)
        or isinstance(total, bool)
        or not isinstance(successes, int)
        or not isinstance(total, int)
        or total < 0
        or not 0 <= successes <= total
    ):
        raise ValueError("successes and total must satisfy 0 <= successes <= total")
    if total == 0:
        return None

    z = 1.959963984540054
    proportion = successes / total
    z_squared = z * z
    denominator = 1 + z_squared / total
    center = (proportion + z_squared / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            (proportion * (1 - proportion) + z_squared / (4 * total)) / total
        )
        / denominator
    )
    # At the extremes, rounding center +/- margin can exclude the observed proportion.
    lower = 0.0 if successes == 0 else max(0.0, center - margin)
    upper = 1.0 if successes == total else min(1.0, center + margin)
    return lower, upper


def _parse_record(row: Any, *, source: Path, line_number: int) -> ProblemRecord:
    if not isinstance(row, dict):
        raise ValueError(f"{source}:{line_number}: each row must be a JSON object")
    identifier = _parse_identifier(
        row.get("id", line_number), prefix=f"{source}:{line_number}"
    )
    problem = row.get("problem")
    answer = row.get("answer")
    if not isinstance(problem, str) or not problem.strip():
        raise ValueError(f"{source}:{line_number}: problem must be a non-empty string")
    _require_utf8(problem, field="problem", prefix=f"{source}:{line_number}")
    if answer is not None and (isinstance(answer, bool) or not isinstance(answer, int)):
        raise ValueError(f"{source}:{line_number}: answer must be an integer or null")
    return ProblemRecord(id=identifier, problem=problem, answer=answer)


def _parse_identifier(value: Any, *, prefix: str) -> str:
    """Return a stable scalar identifier for evaluation and replay records."""

    if isinstance(value, bool) or not isinstance(value, str | int):
        raise ValueError(f"{prefix}: id must be a non-empty string or integer")
    identifier = str(value)
    if not identifier.strip():
        raise ValueError(f"{prefix}: id must be a non-empty string or integer")
    _require_utf8(identifier, field="id", prefix=prefix)
    return identifier


def _require_utf8(value: str, *, field: str, prefix: str) -> None:
    # JSON escapes can introduce lone surrogates even in a valid UTF-8 input file.
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{prefix}: {field} must be encodable as UTF-8") from exc
