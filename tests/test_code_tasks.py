"""Tests for ORIGIN's executable programming benchmark."""
import unittest

from src.origin.code_tasks import (
    evaluate_code_tasks,
    evaluate_python_solution,
    validate_code_tasks,
)


class CodeTaskEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.task = {
            "id": "sum-two",
            "language": "python",
            "prompt": "Implement add(a, b).",
            "starter_code": "def add(a, b):\n    pass\n",
            "tests": (
                "class CandidateTests(unittest.TestCase):\n"
                "    def test_positive(self):\n"
                "        self.assertEqual(candidate.add(2, 3), 5)\n"
                "    def test_negative(self):\n"
                "        self.assertEqual(candidate.add(-2, 1), -1)\n"
            ),
        }

    def test_validates_task_and_rejects_duplicate_ids(self):
        self.assertEqual(validate_code_tasks([self.task])[0]["id"], "sum-two")
        with self.assertRaises(ValueError):
            validate_code_tasks([self.task, self.task])

    def test_accepts_and_normalizes_skill_metadata(self):
        task = {**self.task, "category": "debugging", "difficulty": "hard", "task_type": "debugging"}
        normalized = validate_code_tasks([task])[0]
        self.assertEqual(normalized["category"], "debugging")
        self.assertEqual(normalized["difficulty"], "hard")
        self.assertEqual(normalized["task_type"], "debugging")

    def test_rejects_unknown_skill_metadata(self):
        for field, value in (("category", "vibes"), ("difficulty", "impossible"), ("task_type", "chat")):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    validate_code_tasks([{**self.task, field: value}])

    def test_rejects_unsupported_language(self):
        task = {**self.task, "language": "swift"}
        with self.assertRaises(ValueError):
            validate_code_tasks([task])

    def test_correct_solution_passes(self):
        result = evaluate_python_solution(
            "def add(a, b):\n    return a + b\n",
            self.task["tests"],
        )
        self.assertTrue(result["passed"], result["stderr"])
        self.assertEqual(result["status"], "passed")

    def test_incorrect_solution_fails(self):
        result = evaluate_python_solution(
            "def add(a, b):\n    return a - b\n",
            self.task["tests"],
        )
        self.assertFalse(result["passed"])
        self.assertEqual(result["status"], "failed")

    def test_timeout_is_reported(self):
        result = evaluate_python_solution(
            "while True:\n    pass\n",
            self.task["tests"],
            timeout_seconds=0.1,
        )
        self.assertFalse(result["passed"])
        self.assertEqual(result["status"], "timeout")

    def test_aggregate_report_counts_missing_and_passed_solutions(self):
        report = evaluate_code_tasks(
            [self.task, {**self.task, "id": "missing"}],
            {"sum-two": "def add(a, b):\n    return a + b\n"},
        )
        self.assertEqual(report["summary"]["tasks"], 2)
        self.assertEqual(report["summary"]["passed"], 1)
        self.assertEqual(report["summary"]["failed"], 1)
        self.assertEqual(report["summary"]["pass_rate"], 0.5)
        self.assertEqual(report["breakdown"]["category"]["fundamentals"]["tasks"], 2)
        self.assertEqual(report["breakdown"]["category"]["fundamentals"]["passed"], 1)
        self.assertEqual(report["breakdown"]["difficulty"]["easy"]["pass_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
