import hashlib
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aimo3_inference.cli import _evaluate, _outcome_json, main
from aimo3_inference.models import AttemptResult, ChatCompletion, ProblemRecord, SolveOutcome


class OutcomeJsonTests(unittest.TestCase):
    def test_reports_aggregate_usage(self) -> None:
        outcome = SolveOutcome(
            answer=42,
            attempts_completed=2,
            stopped_early=False,
            candidates=(),
            attempts=(
                AttemptResult(
                    attempt_id=0,
                    answer=42,
                    generated_tokens=120,
                    python_calls=2,
                    python_errors=1,
                ),
                AttemptResult(
                    attempt_id=1,
                    answer=42,
                    generated_tokens=80,
                    python_calls=1,
                ),
            ),
        )

        payload = json.loads(_outcome_json(outcome))

        self.assertEqual(payload["generated_tokens"], 200)
        self.assertEqual(payload["python_calls"], 3)
        self.assertEqual(payload["python_errors"], 1)
        self.assertEqual(payload["attempt_errors"], 0)


class DoctorTests(unittest.TestCase):
    def test_confirms_requested_model_is_available(self) -> None:
        backend = SimpleNamespace(list_models=lambda: ("model-a", "model-b"))
        stdout = StringIO()

        with patch("aimo3_inference.cli._backend_from_args", return_value=backend), redirect_stdout(
            stdout
        ):
            self.assertEqual(main(["doctor", "--model", "model-b"]), 0)

        self.assertEqual(
            json.loads(stdout.getvalue()),
            {
                "model": "model-b",
                "available": True,
                "models": ["model-a", "model-b"],
            },
        )

    def test_rejects_an_unlisted_requested_model(self) -> None:
        backend = SimpleNamespace(list_models=lambda: ("model-a",))
        stderr = StringIO()

        with patch("aimo3_inference.cli._backend_from_args", return_value=backend), redirect_stderr(
            stderr
        ):
            self.assertEqual(main(["doctor", "--model", "model-b"]), 2)

        self.assertIn("model 'model-b' is not listed", stderr.getvalue())
        self.assertIn("available models: model-a", stderr.getvalue())


class EvaluateOutputTests(unittest.TestCase):
    def test_consensus_on_the_last_attempt_is_not_an_early_stop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "problems.jsonl"
            output = Path(directory) / "results.jsonl"
            dataset.write_text('{"problem":"1+1","answer":2}\n', encoding="utf-8")
            stdout = StringIO()
            with (
                patch(
                    "aimo3_inference.cli.OpenAICompatibleBackend.complete",
                    return_value=ChatCompletion(text=r"\boxed{2}"),
                ),
                redirect_stdout(stdout),
            ):
                status = main([
                    "evaluate", str(dataset), "--output", str(output),
                    "--attempts", "2", "--early-stop", "2",
                ])
            self.assertEqual(status, 0)
            row = json.loads(output.read_text(encoding="utf-8"))
            progress, summary = map(json.loads, stdout.getvalue().splitlines())

        self.assertEqual(summary["stop_reasons"], {"consensus": 1})
        self.assertEqual(summary["early_stop_records"], 0)
        self.assertIs(progress["stopped_early"], False)
        self.assertIs(row["stopped_early"], False)

    def test_counts_attempt_errors_without_logging_backend_details(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "problems.jsonl"
            output = Path(directory) / "results.jsonl"
            dataset.write_text('{"problem":"1+1","answer":2}\n' * 3, encoding="utf-8")
            stdout = StringIO()
            failure = RuntimeError("private backend detail")
            with (
                patch(
                    "aimo3_inference.cli.OpenAICompatibleBackend.complete",
                    side_effect=[
                        failure, ChatCompletion(text=r"\boxed{2}"),
                        failure, ChatCompletion(text="", finish_reason="error"),
                        ChatCompletion(text="unboxed"), ChatCompletion(text="unboxed"),
                    ],
                ),
                redirect_stdout(stdout),
            ):
                status = main([
                    "evaluate", str(dataset), "--output", str(output),
                    "--attempts", "2", "--workers", "1", "--early-stop", "2",
                ])
            self.assertEqual(status, 0)
            log = output.read_text(encoding="utf-8")
            rows = [json.loads(line) for line in log.splitlines()]
            summary = json.loads(stdout.getvalue().splitlines()[-1])

        self.assertEqual([row["prediction"] for row in rows], [2, None, None])
        self.assertEqual([row["attempt_errors"] for row in rows], [1, 2, 0])
        self.assertEqual(summary["attempt_errors"], 3)
        self.assertEqual(summary["python_errors"], 0)
        self.assertNotIn("private backend detail", log + stdout.getvalue())

    def test_reported_python_availability_matches_the_model_request(self) -> None:
        cases = (
            ([], True),
            (["--no-python-tool"], False),
            (["--max-tool-rounds", "0"], False),
        )
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "problems.jsonl"
            dataset.write_text('{"problem":"1+1"}\n', encoding="utf-8")
            for index, (flags, enabled) in enumerate(cases):
                output = Path(directory) / f"results-{index}.jsonl"
                stdout = StringIO()
                with (
                    self.subTest(flags=flags),
                    patch(
                        "aimo3_inference.cli.OpenAICompatibleBackend.complete",
                        return_value=ChatCompletion(text=r"\boxed{2}"),
                    ) as complete,
                    redirect_stdout(stdout),
                ):
                    status = main([
                        "evaluate", str(dataset), "--output", str(output),
                        "--attempts", "1", "--early-stop", "1", *flags,
                    ])
                    self.assertEqual(status, 0)
                    complete.assert_called_once()
                    self.assertEqual(bool(complete.call_args.kwargs["tools"]), enabled)
                    summary = json.loads(stdout.getvalue().splitlines()[-1])
                    self.assertIs(summary["configuration"]["python_tool_enabled"], enabled)

    def test_invalid_settings_do_not_overwrite_results_for_an_empty_dataset(self) -> None:
        cases = (
            ("--attempts", "0", "attempts must be positive"),
            ("--temperature", "nan", "temperature must be finite"),
            ("--base-url", "not-a-url", "base_url must start with"),
        )
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "empty.jsonl"
            dataset.write_text("\n", encoding="utf-8")
            output = Path(directory) / "results.jsonl"
            for flag, value, message in cases:
                with self.subTest(flag=flag):
                    output.write_bytes(b"previous results\n")
                    stderr = StringIO()
                    with redirect_stderr(stderr), redirect_stdout(StringIO()):
                        status = main([
                            "evaluate", str(dataset), "--output", str(output),
                            "--overwrite", flag, value,
                        ])
                    self.assertEqual(status, 2)
                    self.assertIn(message, stderr.getvalue())
                    self.assertEqual(output.read_bytes(), b"previous results\n")

    def test_valid_empty_evaluation_publishes_zero_rows_without_model_requests(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "empty.jsonl"
            dataset.touch()
            output = Path(directory) / "results.jsonl"
            stdout = StringIO()
            with (
                patch("aimo3_inference.cli.OpenAICompatibleBackend.complete") as complete,
                redirect_stdout(stdout),
            ):
                self.assertEqual(main(["evaluate", str(dataset), "--output", str(output)]), 0)
            complete.assert_not_called()
            self.assertEqual(output.read_bytes(), b"")
            summary = json.loads(stdout.getvalue())
            self.assertEqual(summary["records"], 0)
            self.assertEqual(summary["early_stop_records"], 0)
            self.assertEqual(summary["attempt_errors"], 0)
            self.assertIsNone(summary["accuracy"])
            self.assertIsNone(summary["coverage"])

    @staticmethod
    def _args(dataset: Path, output: Path, *, overwrite: bool) -> SimpleNamespace:
        return SimpleNamespace(
            dataset=str(dataset),
            output=str(output),
            overwrite=overwrite,
            base_url="http://localhost:8000/v1",
            api_key_env="AIMO_API_KEY",
            model="model-a",
            attempts=8,
            workers=4,
            early_stop=3,
            timeout=120.0,
            max_tokens=4096,
            temperature=0.7,
            max_tool_rounds=5,
            reasoning_effort="medium",
            seed_base=123,
            no_python_tool=False,
        )

    def test_reports_aggregate_evaluation_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "problems.jsonl"
            output = root / "results.jsonl"
            dataset.write_text(
                '{"id":"one","problem":"1+1","answer":2}\n'
                '{"id":"two","problem":"2+2","answer":4}\n',
                encoding="utf-8",
            )
            args = self._args(dataset, output, overwrite=False)
            outcomes = (
                SolveOutcome(
                    answer=2,
                    attempts_completed=2,
                    stopped_early=True,
                    candidates=(),
                    attempts=(
                        AttemptResult(
                            attempt_id=0,
                            answer=2,
                            generated_tokens=10,
                            python_calls=2,
                            python_errors=1,
                        ),
                    ),
                    elapsed_seconds=3.0,
                    stop_reason="consensus",
                ),
                SolveOutcome(
                    answer=None,
                    attempts_completed=1,
                    stopped_early=False,
                    candidates=(),
                    elapsed_seconds=5.0,
                    stop_reason="deadline",
                ),
            )
            stdout = StringIO()

            with patch("aimo3_inference.cli._solve_record", side_effect=outcomes), redirect_stdout(
                stdout
            ):
                self.assertEqual(_evaluate(args), 0)

            first, second, summary = map(json.loads, stdout.getvalue().splitlines())
            self.assertIs(first["stopped_early"], True)
            self.assertIs(second["stopped_early"], False)
            self.assertEqual(summary["early_stop_records"], 1)
            self.assertEqual(summary["records"], 2)
            self.assertEqual(summary["scored_records"], 2)
            self.assertEqual(summary["accuracy"], 0.5)
            self.assertEqual(
                summary["accuracy_95_ci"],
                [0.09453120573423074, 0.9054687942657693],
            )
            self.assertEqual(summary["coverage"], 0.5)
            self.assertEqual(summary["median_elapsed_seconds"], 4.0)
            self.assertEqual(summary["attempts_completed"], 3)
            self.assertEqual(summary["generated_tokens"], 10)
            self.assertEqual(summary["python_calls"], 2)
            self.assertEqual(summary["python_errors"], 1)
            self.assertEqual(summary["stop_reasons"], {"consensus": 1, "deadline": 1})
            self.assertEqual(
                summary["dataset_sha256"],
                hashlib.sha256(dataset.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                summary["configuration"],
                {
                    "model": "model-a",
                    "attempts": 8,
                    "workers": 4,
                    "early_stop": 3,
                    "timeout_seconds": 120.0,
                    "max_tokens": 4096,
                    "temperature": 0.7,
                    "max_tool_rounds": 5,
                    "reasoning_effort": "medium",
                    "seed_base": 123,
                    "python_tool_enabled": True,
                },
            )

    def test_rejects_late_dataset_errors_before_solving(self) -> None:
        cases = (
            ('{"id":"two","problem":"2+2","answer":"invalid"}', "answer must be"),
            ('{"id":"one","problem":"2+2"}', "duplicate id"),
            (r'{"id":"bad\ud800","problem":"2+2"}', "id must be encodable as UTF-8"),
            (r'{"id":"bad\udfff","problem":"2+2"}', "id must be encodable as UTF-8"),
            (r'{"problem":"2+\ud800"}', "problem must be encodable as UTF-8"),
            (r'{"problem":"\udfff+2"}', "problem must be encodable as UTF-8"),
        )
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "problems.jsonl"
            output = Path(directory) / "results.jsonl"
            output.write_bytes(b"previous results\n")
            for last_row, message in cases:
                with self.subTest(last_row=last_row):
                    dataset.write_text(
                        '{"id":"one","problem":"1+1"}\n\n' + last_row + "\n", encoding="utf-8"
                    )
                    stdout, stderr = StringIO(), StringIO()
                    with (
                        patch(
                            "aimo3_inference.cli._solve_record",
                            return_value=SolveOutcome(2, 1, False, ()),
                        ) as solve,
                        redirect_stdout(stdout),
                        redirect_stderr(stderr),
                    ):
                        status = main([
                            "evaluate", str(dataset), "--output", str(output), "--overwrite",
                        ])

                    self.assertEqual(status, 2)
                    self.assertIn(f"problems.jsonl:3: {message}", stderr.getvalue())
                    solve.assert_not_called()
                    self.assertEqual(stdout.getvalue(), "")
                    self.assertEqual(output.read_bytes(), b"previous results\n")

    def test_failed_evaluation_preserves_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "problems.jsonl"
            output = root / "results.jsonl"
            dataset.write_text(
                '{"id":"one","problem":"1+1","answer":2}\n'
                '{"id":"two","problem":"2+2","answer":4}\n',
                encoding="utf-8",
            )
            output.write_text("previous results\n", encoding="utf-8")
            args = self._args(dataset, output, overwrite=True)

            with patch(
                "aimo3_inference.cli._solve_record",
                side_effect=[SolveOutcome(2, 1, False, ()), ValueError("model failed")],
            ), self.assertRaisesRegex(ValueError, "model failed"):
                _evaluate(args)

            self.assertEqual(output.read_text(encoding="utf-8"), "previous results\n")
            self.assertEqual(
                sorted(path.name for path in root.iterdir()), ["problems.jsonl", "results.jsonl"]
            )

    def test_successful_evaluation_replaces_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "problems.jsonl"
            output = root / "results.jsonl"
            dataset.write_text('{"id":"one","problem":"1+1","answer":2}\n', encoding="utf-8")
            output.write_text("previous results\n", encoding="utf-8")
            args = self._args(dataset, output, overwrite=True)

            with patch(
                "aimo3_inference.cli._solve_record", return_value=SolveOutcome(2, 1, False, ())
            ):
                self.assertEqual(_evaluate(args), 0)

            self.assertIn('"prediction": 2', output.read_text(encoding="utf-8"))
            self.assertEqual(
                sorted(path.name for path in root.iterdir()), ["problems.jsonl", "results.jsonl"]
            )

    def test_rejects_directory_outputs_before_solving(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "problems.jsonl"
            dataset.write_text('{"problem":"1+1"}\n', encoding="utf-8")
            existing = root / "results"
            existing.mkdir()
            missing = root / "new-results"
            for output in (str(existing), str(missing) + os.sep):
                stderr = StringIO()
                with (
                    self.subTest(output=output),
                    patch(
                        "aimo3_inference.cli._solve_record",
                        return_value=SolveOutcome(2, 1, False, ()),
                    ) as solve_record,
                    redirect_stderr(stderr),
                    redirect_stdout(StringIO()),
                ):
                    status = main(["evaluate", str(dataset), "--output", output, "--overwrite"])
                    solve_record.assert_not_called()
                    self.assertEqual(status, 2)
                    self.assertIn("output must be a file", stderr.getvalue())
            self.assertTrue(existing.is_dir())
            self.assertFalse(missing.exists())

    def test_rejects_dangling_output_symlink_before_solving_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "problems.jsonl"
            dataset.write_text('{"problem":"1+1"}\n', encoding="utf-8")
            output = root / "results.jsonl"
            target = root / "missing.jsonl"
            output.symlink_to(target)
            stderr = StringIO()

            with (
                patch(
                    "aimo3_inference.cli._solve_record", return_value=SolveOutcome(2, 1, False, ())
                ) as solve_record,
                redirect_stderr(stderr),
                redirect_stdout(StringIO()),
            ):
                status = main(["evaluate", str(dataset), "--output", str(output)])

            solve_record.assert_not_called()
            self.assertEqual(status, 2)
            self.assertIn("output already exists", stderr.getvalue())
            self.assertEqual(output.readlink(), target)
            self.assertFalse(target.exists())

    def test_rejects_output_that_is_a_hard_link_to_the_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "problems.jsonl"
            output = root / "results.jsonl"
            original = '{"id":"one","problem":"1+1","answer":2}\n'
            dataset.write_text(original, encoding="utf-8")
            output.hardlink_to(dataset)
            args = self._args(dataset, output, overwrite=True)

            with patch("aimo3_inference.cli._solve_record") as solve_record:
                with self.assertRaisesRegex(ValueError, "output must not be the dataset file"):
                    _evaluate(args)

            solve_record.assert_not_called()
            self.assertEqual(dataset.read_text(encoding="utf-8"), original)
            self.assertEqual(output.read_text(encoding="utf-8"), original)

    def test_failed_evaluation_does_not_publish_partial_new_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "problems.jsonl"
            output = root / "results.jsonl"
            dataset.write_text('{"problem":"1+1"}\n', encoding="utf-8")
            args = self._args(dataset, output, overwrite=False)

            with patch("aimo3_inference.cli._solve_record", side_effect=ValueError("model failed")):
                with self.assertRaisesRegex(ValueError, "model failed"):
                    _evaluate(args)

            self.assertEqual([path.name for path in root.iterdir()], ["problems.jsonl"])

    def test_dataset_change_during_evaluation_does_not_publish_results(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "problems.jsonl"
            output = root / "results.jsonl"
            dataset.write_text('{"id":"one","problem":"1+1","answer":2}\n', encoding="utf-8")
            args = self._args(dataset, output, overwrite=False)

            def mutate_dataset(
                _record: ProblemRecord, _runtime: object
            ) -> SolveOutcome:
                replacement = root / "replacement.jsonl"
                replacement.write_text(
                    '{"id":"changed","problem":"2+2","answer":4}\n',
                    encoding="utf-8",
                )
                replacement.replace(dataset)
                return SolveOutcome(2, 1, False, ())

            with patch("aimo3_inference.cli._solve_record", side_effect=mutate_dataset):
                with self.assertRaisesRegex(ValueError, "dataset changed during evaluation"):
                    _evaluate(args)

            self.assertFalse(output.exists())
            self.assertEqual([path.name for path in root.iterdir()], ["problems.jsonl"])

    def test_output_created_during_evaluation_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "problems.jsonl"
            output = root / "results.jsonl"
            dataset.write_text('{"id":"one","problem":"1+1","answer":2}\n', encoding="utf-8")
            args = self._args(dataset, output, overwrite=False)
            competing_results = b"results published by another evaluation\n"

            def create_competing_output(
                _record: ProblemRecord, _runtime: object
            ) -> SolveOutcome:
                output.write_bytes(competing_results)
                return SolveOutcome(2, 1, False, ())

            with (
                patch("aimo3_inference.cli._solve_record", side_effect=create_competing_output),
                redirect_stdout(StringIO()),
                self.assertRaises(FileExistsError),
            ):
                _evaluate(args)

            self.assertEqual(output.read_bytes(), competing_results)
            self.assertEqual(
                sorted(path.name for path in root.iterdir()), ["problems.jsonl", "results.jsonl"]
            )

    def test_new_output_is_published_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "problems.jsonl"
            output = root / "results.jsonl"
            dataset.write_text('{"problem":"1+1","answer":2}\n', encoding="utf-8")
            args = self._args(dataset, output, overwrite=False)

            with patch(
                "aimo3_inference.cli._solve_record", return_value=SolveOutcome(2, 1, False, ())
            ):
                self.assertEqual(_evaluate(args), 0)

            self.assertIn('"prediction": 2', output.read_text(encoding="utf-8"))
            self.assertEqual(
                sorted(path.name for path in root.iterdir()), ["problems.jsonl", "results.jsonl"]
            )


class RuntimeConfigurationTests(unittest.TestCase):
    def test_seed_base_reaches_math_runner_config(self) -> None:
        outcome = SolveOutcome(2, 1, False, ())

        with (
            patch("aimo3_inference.cli._backend_from_args", return_value=object()),
            patch("aimo3_inference.cli.ToolAugmentedMathRunner") as runner_class,
            patch("aimo3_inference.cli.InferenceOrchestrator") as solver_class,
            redirect_stdout(StringIO()),
        ):
            solver_class.return_value.solve.return_value = outcome
            self.assertEqual(main(["solve", "1+1", "--model", "model-a", "--seed-base", "123"]), 0)

        self.assertEqual(runner_class.call_args.kwargs["config"].seed_base, 123)


if __name__ == "__main__":
    unittest.main()
