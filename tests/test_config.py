import unittest

from aimo3_inference.config import MathRunnerConfig, SolverConfig

_INVALID_NUMBERS = (True, False, "1", None, 10**400, float("nan"), float("inf"), float("-inf"))


class SolverConfigTests(unittest.TestCase):
    def test_rejects_non_integer_counts_and_answer_bounds(self) -> None:
        fields = (
            "attempts",
            "workers",
            "early_stop",
            "min_answer",
            "max_answer",
            "minimum_completed",
        )
        for field in fields:
            for value in (True, 1.5, "1"):
                with self.subTest(field=field, value=value), self.assertRaisesRegex(
                    ValueError, f"{field} must be an integer"
                ):
                    SolverConfig(**{field: value})

    def test_rejects_invalid_entropy_floor(self) -> None:
        for value in _INVALID_NUMBERS:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "entropy_floor"):
                SolverConfig(entropy_floor=value)

    def test_accepts_integer_entropy_floor(self) -> None:
        self.assertEqual(SolverConfig(entropy_floor=1).entropy_floor, 1)


class MathRunnerConfigTests(unittest.TestCase):
    def test_rejects_non_integer_generation_settings(self) -> None:
        fields = ("max_tokens", "top_logprobs", "max_tool_rounds", "seed_base")
        for field in fields:
            for value in (True, 1.5, "1"):
                with self.subTest(field=field, value=value), self.assertRaisesRegex(
                    ValueError, f"{field} must be an integer"
                ):
                    MathRunnerConfig(model="test-model", **{field: value})

    def test_rejects_invalid_sampling_parameters_and_timeout(self) -> None:
        for field in ("temperature", "top_p", "request_timeout"):
            for value in _INVALID_NUMBERS:
                with self.subTest(field=field, value=value), self.assertRaisesRegex(
                    ValueError, field
                ):
                    MathRunnerConfig(model="test-model", **{field: value})

    def test_accepts_integer_sampling_parameters_and_timeout(self) -> None:
        config = MathRunnerConfig(model="test-model", temperature=0, top_p=1, request_timeout=5)
        self.assertEqual((config.temperature, config.top_p, config.request_timeout), (0, 1, 5))

    def test_rejects_invalid_reasoning_families(self) -> None:
        invalid_values = ((), "derive a proof", ("",), ("valid", None))
        for value in invalid_values:
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "non-empty tuple of non-empty strings"
            ):
                MathRunnerConfig(model="test-model", reasoning_families=value)

if __name__ == "__main__":
    unittest.main()
