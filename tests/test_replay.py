import json
import tempfile
import unittest
from pathlib import Path

from aimo3_inference.models import AttemptResult
from aimo3_inference.replay import ReplayRecord, read_replay_jsonl, summarize_replay


class ReplayTests(unittest.TestCase):
    def test_both_policies_ignore_answers_from_failed_attempts(self) -> None:
        attempts = (
            AttemptResult(0, 7, 0.1, error="verification failed"),
            AttemptResult(1, 7, 0.1, finish_reason="error"),
            AttemptResult(2, 42, 0.5),
        )
        summary = summarize_replay([ReplayRecord("failed", attempts, expected=42)])

        for name, policy in summary["policies"].items():
            with self.subTest(policy=name):
                self.assertEqual(policy["correct"], 1)

    def test_jsonl_failed_answers_do_not_count_for_votes_or_coverage(self) -> None:
        failed = {"answer": 7, "mean_entropy": 0.1, "has_error": True}
        valid = {"answer": 42, "mean_entropy": 0.5, "has_error": False}
        records = self._read(
            [
                {"expected": 42, "attempts": [failed, failed, valid]},
                {"expected": 7, "attempts": [failed]},
            ]
        )
        first = records[0].attempts[0]
        self.assertEqual(first.answer, 7)
        self.assertTrue(first.has_error)
        self.assertIsNone(first.error)

        for name, policy in summarize_replay(records)["policies"].items():
            with self.subTest(policy=name):
                self.assertEqual(policy["correct"], 1)
                self.assertEqual(policy["answered_records"], 1)

    def test_rejects_non_boolean_attempt_error_flags(self) -> None:
        for value in (None, 0, 1, "false"):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, r"replay\.jsonl:1: attempt 1 has_error must be a boolean"
            ):
                self._read([{"attempts": [{"answer": 42}, {"has_error": value}]}])

    def test_rejects_raw_error_details_even_on_failed_attempts(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported fields: error"):
            self._read([{"attempts": [{"has_error": True, "error": "private"}]}])

    def test_summarizes_reader_directly_without_scoring_unlabeled_disagreements(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "replay.jsonl"
            path.write_text(
                '{"attempts":[{"answer":0,"mean_entropy":1},{"answer":7,"mean_entropy":0.1}]}\n'
                '{"expected":0,"attempts":[{"answer":0}]}\n'
                '{"expected":7,"attempts":[]}\n',
                encoding="utf-8",
            )
            summary = summarize_replay(read_replay_jsonl(path))

        self.assertEqual(summary["records"], 3)
        self.assertEqual(summary["scored_records"], 2)
        self.assertEqual(summary["disagreements"], 1)
        self.assertEqual(summary["comparison"]["scored_disagreements"], 0)
        self.assertEqual(summary["comparison"]["both_incorrect"], 1)
        for policy in summary["policies"].values():
            self.assertEqual(policy["coverage"], 2 / 3)
            self.assertEqual(policy["accuracy"], 0.5)

    def test_compares_ties_missing_answers_and_infinite_entropy(self) -> None:
        records = self._read(
            [
                {
                    "id": "tie",
                    "expected": 9,
                    "attempts": [
                        {"answer": 7, "mean_entropy": 0.9},
                        {"answer": 9, "mean_entropy": 0.1},
                    ],
                },
                {
                    "id": "missing",
                    "attempts": [
                        {"answer": None, "mean_entropy": None},
                        {"answer": None, "mean_entropy": 0.2},
                    ],
                },
                {
                    "id": "infinite",
                    "expected": 7,
                    "attempts": [
                        {"answer": 9, "mean_entropy": None},
                        {"answer": 7, "mean_entropy": None},
                    ],
                },
            ]
        )

        self.assertEqual(
            summarize_replay(records),
            {
                "records": 3,
                "scored_records": 2,
                "disagreements": 1,
                "policies": {
                    "vote_only": {
                        "answered_records": 2,
                        "coverage": 2 / 3,
                        "correct": 1,
                        "accuracy": 0.5,
                        "accuracy_95_ci": (
                            0.09453120573423074,
                            0.9054687942657693,
                        ),
                    },
                    "inverse_entropy": {
                        "answered_records": 2,
                        "coverage": 2 / 3,
                        "correct": 2,
                        "accuracy": 1.0,
                        "accuracy_95_ci": (0.34238022750665303, 1.0),
                    },
                },
                "comparison": {
                    "scored_disagreements": 1,
                    "both_correct": 1,
                    "vote_only_only_correct": 0,
                    "inverse_entropy_only_correct": 1,
                    "both_incorrect": 0,
                    "accuracy_delta": 0.5,
                },
            },
        )

    def test_empty_replay_reports_undefined_rates(self) -> None:
        self.assertEqual(
            summarize_replay([]),
            {
                "records": 0,
                "scored_records": 0,
                "disagreements": 0,
                "policies": {
                    "vote_only": {
                        "answered_records": 0,
                        "coverage": None,
                        "correct": None,
                        "accuracy": None,
                        "accuracy_95_ci": None,
                    },
                    "inverse_entropy": {
                        "answered_records": 0,
                        "coverage": None,
                        "correct": None,
                        "accuracy": None,
                        "accuracy_95_ci": None,
                    },
                },
                "comparison": {
                    "scored_disagreements": 0,
                    "both_correct": 0,
                    "vote_only_only_correct": 0,
                    "inverse_entropy_only_correct": 0,
                    "both_incorrect": 0,
                    "accuracy_delta": None,
                },
            },
        )

    def test_paired_comparison_distinguishes_harm_from_shared_errors(self) -> None:
        records = self._read(
            [
                {
                    "id": "entropy-harms",
                    "expected": 7,
                    "attempts": [
                        {"answer": 7, "mean_entropy": 0.9},
                        {"answer": 9, "mean_entropy": 0.1},
                    ],
                },
                {
                    "id": "both-wrong",
                    "expected": 5,
                    "attempts": [
                        {"answer": 7, "mean_entropy": 0.9},
                        {"answer": 9, "mean_entropy": 0.1},
                    ],
                },
            ]
        )

        self.assertEqual(
            summarize_replay(records)["comparison"],
            {
                "scored_disagreements": 2,
                "both_correct": 0,
                "vote_only_only_correct": 1,
                "inverse_entropy_only_correct": 0,
                "both_incorrect": 1,
                "accuracy_delta": -0.5,
            },
        )

    def test_rejects_private_problem_text(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported fields: problem"):
            self._read([{"problem": "private", "attempts": []}])

    def test_rejects_reasoning_inside_attempt(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported fields: reasoning"):
            self._read(
                [
                    {
                        "id": "unsafe",
                        "attempts": [
                            {"answer": 42, "mean_entropy": 0.2, "reasoning": "private"}
                        ],
                    }
                ]
            )

    def test_rejects_duplicate_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate id 'same'; first seen on line 1"):
            self._read(
                [
                    {"id": "same", "attempts": []},
                    {"id": "same", "attempts": []},
                ]
            )

    def test_rejects_repeated_answer_within_one_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "replay.jsonl"
            path.write_text(
                '{"attempts":[{"answer":7},{"answer":9}]}\n'
                '{"attempts":[{"answer":7,"answer":9}]}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError, r"replay\.jsonl:2: duplicate JSON field 'answer'"
            ):
                list(read_replay_jsonl(path))

    def test_rejects_non_scalar_or_empty_ids(self) -> None:
        for identifier in (None, True, 1.5, {}, [], "", "   "):
            with self.subTest(identifier=identifier):
                with self.assertRaisesRegex(
                    ValueError, "id must be a non-empty string or integer"
                ):
                    self._read([{"id": identifier, "attempts": []}])

    def test_distinguishes_valid_unicode_ids_from_unpaired_surrogates(self) -> None:
        valid = {"id": "case-\U0001f680", "attempts": []}
        self.assertEqual(self._read([valid])[0].id, valid["id"])
        with self.assertRaisesRegex(ValueError, r"replay\.jsonl:2: id must be encodable as UTF-8"):
            self._read([valid, {"id": "case-\ud800", "attempts": []}])

    def test_accepts_zero_and_defaults_missing_id_to_line_number(self) -> None:
        records = self._read(
            [
                {"id": 0, "attempts": []},
                {"attempts": []},
            ]
        )

        self.assertEqual([record.id for record in records], ["0", "2"])

    def test_rejects_entropy_outside_float_range_with_line_context(self) -> None:
        with self.assertRaisesRegex(
            ValueError, r"replay\.jsonl:2: attempt 0 mean_entropy must be"
        ):
            self._read(
                [
                    {"id": "valid", "attempts": []},
                    {"id": "invalid", "attempts": [{"answer": 42, "mean_entropy": 10**400}]},
                ]
            )

    def _read(self, rows: list[dict[str, object]]):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "replay.jsonl"
            path.write_text(
                "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            return list(read_replay_jsonl(path))


if __name__ == "__main__":
    unittest.main()
