"""Command-line interface for demos, single problems, and JSONL evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

from .backends.openai_compatible import BackendError, OpenAICompatibleBackend
from .config import MathRunnerConfig, SolverConfig
from .dataset import accuracy, read_jsonl, wilson_interval
from .models import AttemptContext, AttemptResult, ProblemRecord, SolveOutcome
from .orchestrator import InferenceOrchestrator
from .replay import read_replay_jsonl, summarize_replay
from .runner import ToolAugmentedMathRunner
from .telemetry import JsonlRunWriter
from .tools.python_subprocess import LocalPythonTool


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aimo3",
        description="Tool-augmented multi-attempt mathematical reasoning",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("demo", help="run the orchestration stack without a model")

    replay = subparsers.add_parser("replay", help="compare consensus policies on saved attempts")
    replay.add_argument("fixtures", help="JSONL with attempt answers and entropy metadata")

    doctor = subparsers.add_parser("doctor", help="check an OpenAI-compatible endpoint")
    _add_backend_arguments(doctor)

    solve = subparsers.add_parser("solve", help="solve one problem through a model endpoint")
    solve.add_argument("problem", help="problem statement")
    _add_runtime_arguments(solve)

    evaluate = subparsers.add_parser("evaluate", help="evaluate a JSONL problem set")
    evaluate.add_argument("dataset", help="JSONL with id, problem, and optional answer")
    evaluate.add_argument("--output", default="outputs/results.jsonl")
    evaluate.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing result file instead of refusing to run",
    )
    _add_runtime_arguments(evaluate)
    return parser


def _add_backend_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key-env", default="AIMO_API_KEY")
    parser.add_argument("--model", default="openai/gpt-oss-20b")


def _add_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    _add_backend_arguments(parser)
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--early-stop", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-tokens", type=int, default=16_384)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tool-rounds", type=int, default=8)
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high"),
        default="high",
    )
    parser.add_argument("--no-python-tool", action="store_true")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "demo":
            return _demo()
        if args.command == "replay":
            print(json.dumps(summarize_replay(read_replay_jsonl(args.fixtures)), indent=2))
            return 0
        if args.command == "doctor":
            return _doctor(args)
        if args.command == "solve":
            runtime = _runtime_from_args(args)
            outcome = _solve_record(ProblemRecord(id="stdin", problem=args.problem), runtime)
            print(_outcome_json(outcome))
            return 0 if outcome.answer is not None else 2
        if args.command == "evaluate":
            return _evaluate(args)
    except (BackendError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


def _backend_from_args(args: argparse.Namespace) -> OpenAICompatibleBackend:
    return OpenAICompatibleBackend(
        args.base_url,
        api_key=os.getenv(args.api_key_env),
    )


def _doctor(args: argparse.Namespace) -> int:
    backend = _backend_from_args(args)
    models = backend.list_models()
    if args.model not in models:
        available = ", ".join(models) if models else "none"
        raise BackendError(
            f"model {args.model!r} is not listed by the endpoint; available models: {available}"
        )
    print(
        json.dumps(
            {
                "model": args.model,
                "available": True,
                "models": models,
            },
            indent=2,
        )
    )
    return 0


@dataclass(frozen=True)
class _Runtime:
    backend: OpenAICompatibleBackend
    runner: MathRunnerConfig
    solver: SolverConfig
    python_tool_enabled: bool


def _runtime_from_args(args: argparse.Namespace) -> _Runtime:
    runner_config = MathRunnerConfig(
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        max_tool_rounds=args.max_tool_rounds,
        request_timeout=args.timeout,
        reasoning_effort=None if args.reasoning_effort == "none" else args.reasoning_effort,
        seed_base=args.seed_base,
    )
    solver_config = SolverConfig(
        attempts=args.attempts,
        workers=args.workers,
        early_stop=args.early_stop,
    )
    return _Runtime(
        backend=_backend_from_args(args),
        runner=runner_config,
        solver=solver_config,
        python_tool_enabled=not args.no_python_tool and runner_config.max_tool_rounds > 0,
    )


def _solve_record(record: ProblemRecord, runtime: _Runtime) -> SolveOutcome:
    runner = ToolAugmentedMathRunner(
        problem=record.problem,
        backend=runtime.backend,
        config=runtime.runner,
        python_tool=LocalPythonTool() if runtime.python_tool_enabled else None,
    )
    solver = InferenceOrchestrator(runtime.solver)
    return solver.solve(runner, deadline=time.monotonic() + runtime.runner.request_timeout)


def _sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _evaluate(args: argparse.Namespace) -> int:
    dataset_path = os.path.abspath(args.dataset)
    output_path = os.path.abspath(args.output)
    paths_resolve_to_same_file = os.path.realpath(dataset_path) == os.path.realpath(output_path)
    if os.path.exists(dataset_path) and os.path.exists(output_path):
        paths_resolve_to_same_file = paths_resolve_to_same_file or os.path.samefile(
            dataset_path, output_path
        )
    if paths_resolve_to_same_file:
        raise ValueError("output must not be the dataset file")
    # abspath strips trailing separators even when the directory does not exist.
    if os.path.basename(args.output) in ("", ".", "..") or os.path.isdir(output_path):
        raise ValueError(f"output must be a file, not a directory: {args.output}")
    # A dangling symlink still occupies the name needed by os.link at publication.
    if not args.overwrite and os.path.lexists(output_path):
        raise ValueError(
            f"output already exists: {args.output}; pass --overwrite to replace it"
        )
    runtime = _runtime_from_args(args)
    dataset_sha256 = _sha256_file(dataset_path)
    # A bad final row would discard the entire run. Validate without caching all prompts.
    for _ in read_jsonl(dataset_path):
        pass

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(output_path)}.", suffix=".tmp", dir=os.path.dirname(output_path)
    )
    os.close(fd)
    try:
        writer = JsonlRunWriter(temporary_path)
        rows: list[tuple[int | None, int | None]] = []
        elapsed_seconds: list[float] = []
        answered_records = 0
        early_stop_records = 0
        attempts_completed = 0
        attempt_errors = 0
        generated_tokens = 0
        python_calls = 0
        python_errors = 0
        stop_reasons: Counter[str] = Counter()
        for record in read_jsonl(dataset_path):
            outcome = _solve_record(record, runtime)
            writer.write(record, outcome)
            rows.append((outcome.answer, record.answer))
            elapsed_seconds.append(outcome.elapsed_seconds)
            answered_records += int(outcome.answer is not None)
            early_stop_records += int(outcome.stopped_early)
            attempts_completed += outcome.attempts_completed
            attempt_errors += outcome.attempt_errors
            generated_tokens += sum(item.generated_tokens for item in outcome.attempts)
            python_calls += sum(item.python_calls for item in outcome.attempts)
            python_errors += sum(item.python_errors for item in outcome.attempts)
            stop_reasons[outcome.stop_reason] += 1
            print(
                json.dumps(
                    {
                        "id": record.id,
                        "prediction": outcome.answer,
                        "expected": record.answer,
                        "stop_reason": outcome.stop_reason,
                        "stopped_early": outcome.stopped_early,
                    }
                )
            )
        if _sha256_file(dataset_path) != dataset_sha256:
            raise ValueError("dataset changed during evaluation")
        if args.overwrite:
            os.replace(temporary_path, output_path)
        else:
            os.link(temporary_path, output_path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)
    value = accuracy(rows)
    scored_records = sum(expected is not None for _, expected in rows)
    correct_records = sum(
        predicted == expected
        for predicted, expected in rows
        if expected is not None
    )
    print(
        json.dumps(
            {
                "records": len(rows),
                "scored_records": scored_records,
                "accuracy": value,
                "accuracy_95_ci": wilson_interval(correct_records, scored_records),
                "coverage": answered_records / len(rows) if rows else None,
                "median_elapsed_seconds": (
                    round(median(elapsed_seconds), 6) if elapsed_seconds else None
                ),
                "attempts_completed": attempts_completed,
                "attempt_errors": attempt_errors,
                "generated_tokens": generated_tokens,
                "python_calls": python_calls,
                "python_errors": python_errors,
                "stop_reasons": dict(sorted(stop_reasons.items())),
                "early_stop_records": early_stop_records,
                "dataset_sha256": dataset_sha256,
                "configuration": {
                    "model": args.model,
                    "attempts": args.attempts,
                    "workers": args.workers,
                    "early_stop": args.early_stop,
                    "timeout_seconds": args.timeout,
                    "max_tokens": args.max_tokens,
                    "temperature": args.temperature,
                    "max_tool_rounds": args.max_tool_rounds,
                    "reasoning_effort": (
                        None if args.reasoning_effort == "none" else args.reasoning_effort
                    ),
                    "seed_base": args.seed_base,
                    "python_tool_enabled": runtime.python_tool_enabled,
                },
                "output": args.output,
            }
        )
    )
    return 0


def _demo() -> int:
    answers = (42, 42, 7, 42, 42, 9, None, 42)

    def runner(context: AttemptContext) -> AttemptResult:
        time.sleep(context.attempt_id * 0.001)
        answer = answers[context.attempt_id]
        return AttemptResult(
            attempt_id=context.attempt_id,
            answer=answer,
            mean_entropy=0.2 if answer == 42 else 0.9,
        )

    outcome = InferenceOrchestrator().solve(runner, deadline=time.monotonic() + 2)
    print(_outcome_json(outcome))
    return 0


def _outcome_json(outcome: SolveOutcome) -> str:
    return json.dumps(
        {
            "answer": outcome.answer,
            "attempts_completed": outcome.attempts_completed,
            "attempt_errors": outcome.attempt_errors,
            "stopped_early": outcome.stopped_early,
            "stop_reason": outcome.stop_reason,
            "elapsed_seconds": round(outcome.elapsed_seconds, 6),
            "generated_tokens": sum(item.generated_tokens for item in outcome.attempts),
            "python_calls": sum(item.python_calls for item in outcome.attempts),
            "python_errors": sum(item.python_errors for item in outcome.attempts),
            "candidates": [
                {"answer": item.answer, "votes": item.votes}
                for item in outcome.candidates
            ],
        },
        indent=2,
    )


if __name__ == "__main__":
    raise SystemExit(main())
