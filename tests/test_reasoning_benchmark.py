"""Tests for ORIGIN's held-out reasoning benchmark."""
import json
import tempfile
import unittest
from pathlib import Path

from src.origin.reasoning_benchmark import (
    compare_reasoning_benchmarks,
    load_reasoning_tasks,
    run_reasoning_benchmark,
    validate_reasoning_tasks,
    write_reasoning_report,
)


class ReasoningBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [
            {
                "id": "math-1", "category": "mathematics", "difficulty": "easy",
                "prompt": "What is 19 + 23?", "expected_answer": "42",
            },
            {
                "id": "logic-1", "category": "logic", "difficulty": "medium",
                "prompt": "All dax are wugs. Mira is a dax. Is Mira a wug? Answer yes or no.",
                "expected_answer": "yes", "acceptable_answers": ["YES."],
            },
            {
                "id": "plan-1", "category": "planning", "difficulty": "hard",
                "prompt": "A task needs 2 hours and starts at 09:30. When does it finish? Give HH:MM.",
                "expected_answer": "11:30",
            },
        ]

    def test_solver_never_receives_answer_key(self):
        seen = []
        def solver(task):
            seen.append(dict(task))
            return {"math-1": "42", "logic-1": "yes", "plan-1": "11:30"}[task["id"]]
        report = run_reasoning_benchmark(
            self.tasks, solver, evaluation_split="validation"
        )
        self.assertTrue(all("expected_answer" not in row for row in seen))
        self.assertTrue(all("acceptable_answers" not in row for row in seen))
        self.assertEqual(report["summary"]["passed"], 3)
        self.assertEqual(report["summary"]["pass_rate"], 1.0)

    def test_case_and_whitespace_normalization_and_alternatives(self):
        report = run_reasoning_benchmark(
            self.tasks,
            lambda task: {"math-1": " 42\n", "logic-1": "YES.", "plan-1": "11:30"}[task["id"]],
            evaluation_split="test",
        )
        self.assertEqual(report["summary"]["passed"], 3)

    def test_wrong_answer_is_failure_and_grouped(self):
        report = run_reasoning_benchmark(
            self.tasks, lambda task: "unknown", evaluation_split="validation"
        )
        self.assertEqual(report["summary"]["failed"], 3)
        self.assertEqual(report["breakdown"]["category"]["logic"]["pass_rate"], 0.0)

    def test_solver_exception_is_recorded_and_run_incomplete(self):
        def solver(task):
            if task["id"] == "logic-1":
                raise RuntimeError("model unavailable")
            return {"math-1": "42", "plan-1": "11:30"}[task["id"]]
        report = run_reasoning_benchmark(
            self.tasks, solver, evaluation_split="validation"
        )
        self.assertFalse(report["summary"]["complete"])
        row = next(item for item in report["results"] if item["id"] == "logic-1")
        self.assertEqual(row["status"], "generation_error")
        self.assertIn("model unavailable", row["error"])

    def test_rejects_duplicate_and_invalid_tasks(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_reasoning_tasks(self.tasks + [dict(self.tasks[0])])
        invalid = [dict(self.tasks[0], category="unknown")]
        with self.assertRaisesRegex(ValueError, "category"):
            validate_reasoning_tasks(invalid)

    def test_rejects_empty_dataset_and_invalid_split(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            validate_reasoning_tasks([])
        with self.assertRaisesRegex(ValueError, "evaluation_split"):
            run_reasoning_benchmark(self.tasks, lambda task: "42", evaluation_split="train")

    def test_comparison_requires_same_task_manifest_and_split(self):
        baseline = run_reasoning_benchmark(
            self.tasks, lambda task: "wrong", evaluation_split="validation"
        )
        candidate = run_reasoning_benchmark(
            self.tasks, lambda task: {"math-1": "42", "logic-1": "yes", "plan-1": "11:30"}[task["id"]],
            evaluation_split="validation",
        )
        comparison = compare_reasoning_benchmarks(baseline, candidate)
        self.assertEqual(comparison["decision"], "improved_without_regressions")
        self.assertEqual(len(comparison["improved_tasks"]), 3)
        changed = [dict(item) for item in self.tasks]
        changed[0]["prompt"] = "Different question"
        other = run_reasoning_benchmark(changed, lambda task: "42", evaluation_split="validation")
        with self.assertRaisesRegex(ValueError, "task sets differ"):
            compare_reasoning_benchmarks(baseline, other)
        test_run = run_reasoning_benchmark(
            self.tasks, lambda task: "42", evaluation_split="test"
        )
        with self.assertRaisesRegex(ValueError, "splits differ"):
            compare_reasoning_benchmarks(baseline, test_run)


    def test_rejects_unhashable_category_and_difficulty(self):
        for field, value in (("category", ["logic"]), ("difficulty", {"level": "easy"})):
            invalid = [dict(self.tasks[0], **{field: value})]
            with self.assertRaisesRegex(ValueError, field):
                validate_reasoning_tasks(invalid)

    def test_comparison_rejects_tampered_summary_and_duplicate_rows(self):
        baseline = run_reasoning_benchmark(
            self.tasks, lambda task: "wrong", evaluation_split="validation"
        )
        candidate = run_reasoning_benchmark(
            self.tasks, lambda task: "wrong", evaluation_split="validation"
        )
        tampered = dict(candidate)
        tampered["summary"] = dict(candidate["summary"], passed=99)
        with self.assertRaisesRegex(ValueError, "summary does not match"):
            compare_reasoning_benchmarks(baseline, tampered)
        duplicate = dict(candidate)
        duplicate["results"] = candidate["results"] + [dict(candidate["results"][0])]
        with self.assertRaisesRegex(ValueError, "duplicate result IDs"):
            compare_reasoning_benchmarks(baseline, duplicate)

    def test_comparison_rejects_invalid_manifest_hash(self):
        baseline = run_reasoning_benchmark(
            self.tasks, lambda task: "wrong", evaluation_split="validation"
        )
        candidate = dict(baseline)
        candidate["task_set_sha256"] = "not-a-sha256"
        with self.assertRaisesRegex(ValueError, "invalid task-set hash"):
            compare_reasoning_benchmarks(baseline, candidate)

    def test_jsonl_load_and_atomic_report_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path = root / "tasks.jsonl"
            data_path.write_text(
                "\n".join(json.dumps(item) for item in self.tasks) + "\n",
                encoding="utf-8",
            )
            tasks = load_reasoning_tasks(data_path)
            report = run_reasoning_benchmark(
                tasks, lambda task: {"math-1": "42", "logic-1": "yes", "plan-1": "11:30"}[task["id"]],
                evaluation_split="validation",
            )
            output = write_reasoning_report(report, root / "nested" / "report.json")
            restored = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(restored["task_set_sha256"], report["task_set_sha256"])
        self.assertEqual(restored["summary"]["passed"], 3)


if __name__ == "__main__":
    unittest.main()
