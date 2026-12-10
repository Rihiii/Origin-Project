"""Tests for the ORIGIN reasoning checkpoint promotion gate."""
import unittest

from src.origin.reasoning_benchmark import run_reasoning_benchmark
from src.origin.reasoning_promotion import evaluate_reasoning_checkpoint_promotion


class ReasoningPromotionTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [
            {"id": f"task-{i}", "prompt": f"Question {i}", "category": "logic",
             "difficulty": "easy", "expected_answer": "correct"}
            for i in range(20)
        ]

    def report(self, answer, checkpoint, split="validation"):
        return run_reasoning_benchmark(
            self.tasks, lambda task: answer, evaluation_split=split,
        ) | {"checkpoint_sha256": checkpoint}

    def test_promotes_clear_improvement_without_regressions(self):
        baseline = self.report("wrong", "a" * 64)
        candidate = self.report("correct", "b" * 64)
        decision = evaluate_reasoning_checkpoint_promotion(baseline, candidate)
        self.assertTrue(decision["approved"])
        self.assertEqual(decision["decision"], "eligible_for_promotion")
        self.assertEqual(decision["regression_count"], 0)

    def test_rejects_regressions_and_insufficient_gain(self):
        baseline = run_reasoning_benchmark(
            self.tasks, lambda task: "correct" if task["id"] != "task-0" else "wrong",
            evaluation_split="validation",
        ) | {"checkpoint_sha256": "a" * 64}
        candidate = run_reasoning_benchmark(
            self.tasks, lambda task: "correct" if task["id"] != "task-1" else "wrong",
            evaluation_split="validation",
        ) | {"checkpoint_sha256": "b" * 64}
        decision = evaluate_reasoning_checkpoint_promotion(
            baseline, candidate, minimum_improvement=0.1,
        )
        self.assertFalse(decision["approved"])
        self.assertEqual(decision["regression_count"], 1)

    def test_rejects_test_split(self):
        baseline = self.report("wrong", "a" * 64, "test")
        candidate = self.report("correct", "b" * 64, "test")
        decision = evaluate_reasoning_checkpoint_promotion(baseline, candidate)
        self.assertFalse(decision["approved"])
        self.assertTrue(any("never test" in reason for reason in decision["reasons"]))

    def test_rejects_missing_or_identical_checkpoint_hashes(self):
        baseline = self.report("wrong", "same")
        candidate = self.report("correct", "same")
        decision = evaluate_reasoning_checkpoint_promotion(baseline, candidate)
        self.assertFalse(decision["approved"])
        self.assertTrue(any("must differ" in reason for reason in decision["reasons"]))

    def test_rejects_small_validation_set(self):
        small = self.tasks[:3]
        baseline = run_reasoning_benchmark(small, lambda task: "wrong", evaluation_split="validation") | {"checkpoint_sha256": "a"}
        candidate = run_reasoning_benchmark(small, lambda task: "correct", evaluation_split="validation") | {"checkpoint_sha256": "b"}
        decision = evaluate_reasoning_checkpoint_promotion(baseline, candidate)
        self.assertFalse(decision["approved"])
        self.assertEqual(decision["task_count"], 3)

    def test_validates_policy_parameters(self):
        baseline = self.report("wrong", "a" * 64)
        candidate = self.report("correct", "b" * 64)
        with self.assertRaises(ValueError):
            evaluate_reasoning_checkpoint_promotion(baseline, candidate, minimum_improvement=2)
        with self.assertRaises(ValueError):
            evaluate_reasoning_checkpoint_promotion(baseline, candidate, maximum_regressions=-1)


if __name__ == "__main__":
    unittest.main()
