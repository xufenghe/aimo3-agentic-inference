import time
import unittest
from threading import Barrier, Event
from unittest.mock import patch

from aimo3_inference import (
    AttemptContext,
    AttemptResult,
    InferenceOrchestrator,
    SolverConfig,
)


class InferenceOrchestratorTests(unittest.TestCase):
    def test_rejects_non_finite_deadline_before_starting_workers(self) -> None:
        solver = InferenceOrchestrator(SolverConfig(attempts=1, workers=1, early_stop=1))
        for deadline in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(deadline=deadline), patch(
                "aimo3_inference.orchestrator.ThreadPoolExecutor",
                side_effect=AssertionError("worker pool must not start"),
            ) as pool:
                with self.assertRaisesRegex(ValueError, "deadline must be"):
                    solver.solve(
                        lambda context: AttemptResult(context.attempt_id, 42),
                        deadline=deadline,
                    )
                pool.assert_not_called()

    def test_total_deadline_does_not_wait_for_slow_attempt(self) -> None:
        def runner(context: AttemptContext) -> AttemptResult:
            time.sleep(0.2)
            return AttemptResult(attempt_id=context.attempt_id, answer=1)

        started = time.monotonic()
        outcome = InferenceOrchestrator(
            SolverConfig(attempts=1, workers=1, early_stop=1)
        ).solve(runner, deadline=time.monotonic() + 0.02)

        self.assertLess(time.monotonic() - started, 0.15)
        self.assertEqual(outcome.stop_reason, "deadline")
        self.assertIsNone(outcome.answer)

    def test_discards_attempt_observed_at_the_deadline(self) -> None:
        def runner(context: AttemptContext) -> AttemptResult:
            return AttemptResult(attempt_id=context.attempt_id, answer=42)

        solver = InferenceOrchestrator(
            SolverConfig(attempts=1, workers=1, early_stop=1)
        )
        with patch(
            "aimo3_inference.orchestrator.time.monotonic",
            side_effect=(100.0, 100.0, 100.1, 101.0, 101.1),
        ):
            outcome = solver.solve(runner, deadline=101.0)

        self.assertEqual(outcome.stop_reason, "deadline")
        self.assertIsNone(outcome.answer)
        self.assertEqual(outcome.attempts_completed, 0)

    def test_stops_after_consensus(self) -> None:
        all_started = Barrier(5, timeout=5)
        observed_stop = Event()

        def runner(context: AttemptContext) -> AttemptResult:
            all_started.wait()
            if context.attempt_id == 4:
                if context.stop_event.wait(timeout=5):
                    observed_stop.set()
                return AttemptResult(context.attempt_id, 7, 0.2)
            return AttemptResult(context.attempt_id, 42, 0.2)

        solver = InferenceOrchestrator(SolverConfig(attempts=5, workers=5, early_stop=4))
        outcome = solver.solve(runner, deadline=time.monotonic() + 5)
        self.assertEqual(outcome.answer, 42)
        self.assertEqual(outcome.stop_reason, "consensus")
        self.assertTrue(outcome.stopped_early)
        self.assertEqual(outcome.attempts_completed, 4)
        self.assertTrue(observed_stop.wait(timeout=5))

    def test_failed_attempt_is_ignored(self) -> None:
        def runner(context: AttemptContext) -> AttemptResult:
            if context.attempt_id == 0:
                raise RuntimeError("backend failure")
            return AttemptResult(context.attempt_id, 9, 0.4)

        solver = InferenceOrchestrator(SolverConfig(attempts=3, workers=3, early_stop=2))
        outcome = solver.solve(runner, deadline=time.monotonic() + 2)
        self.assertEqual(outcome.answer, 9)

    def test_reported_errors_cannot_trigger_consensus_or_win_the_vote(self) -> None:
        attempts = (
            AttemptResult(0, 7, error="verification failed"),
            AttemptResult(1, 7, finish_reason="error"),
            AttemptResult(2, 42, python_calls=2, python_errors=1),
        )
        solver = InferenceOrchestrator(
            SolverConfig(attempts=3, workers=1, early_stop=2, minimum_completed=3)
        )
        outcome = solver.solve(
            lambda context: attempts[context.attempt_id], deadline=time.monotonic() + 2
        )

        self.assertEqual(outcome.attempts, attempts)
        self.assertEqual(outcome.attempt_errors, 2)
        self.assertEqual(outcome.stop_reason, "attempts_exhausted")
        self.assertEqual(outcome.answer, 42)
        self.assertEqual([item.answer for item in outcome.candidates], [42])

    def test_excludes_attempt_answers_outside_the_configured_range(self) -> None:
        def runner_for(answer: object):
            def runner(context: AttemptContext) -> AttemptResult:
                return AttemptResult(context.attempt_id, answer, 0.1)

            return runner

        for answer in (-1, 100, True, 1.5, "42"):
            with self.subTest(answer=answer):
                solver = InferenceOrchestrator(
                    SolverConfig(
                        attempts=1,
                        workers=1,
                        early_stop=1,
                        min_answer=0,
                        max_answer=99,
                    )
                )
                outcome = solver.solve(runner_for(answer), deadline=time.monotonic() + 2)

                self.assertIsNone(outcome.answer)
                self.assertEqual(outcome.candidates, ())
                self.assertEqual(outcome.attempts[0].answer, answer)


if __name__ == "__main__":
    unittest.main()
