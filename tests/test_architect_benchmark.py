"""Tests for reproducible Architect benchmarks and regression comparisons."""
import json
import tempfile
import unittest
from pathlib import Path

from src.origin.architect_benchmark import (
    compare_architect_benchmarks,
    load_benchmark_report,
    run_architect_benchmark,
    write_benchmark_report,
)


def fake_evaluator(passing_ids):
    def evaluate(code, tests, *, timeout_seconds):
        task_id = code.split(":", 1)[0]
        passed = task_id in passing_ids
        return {
            "passed": passed,
            "status": "passed" if passed else "failed",
            "return_code": 0 if passed else 1,
            "duration_seconds": 0.01,
            "stdout": "",
            "stderr": "",
        }
    return evaluate


class ArchitectBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [
            {
                "id": "task-a", "prompt": "Implement task A.",
                "tests": "class T(unittest.TestCase):\n def test_a(self): self.assertTrue(True)",
                "category": "fundamentals", "difficulty": "easy",
                "task_type": "implementation",
            },
            {
                "id": "task-b", "prompt": "Implement task B.",
                "tests": "class T(unittest.TestCase):\n def test_b(self): self.assertTrue(True)",
                "category": "algorithms", "difficulty": "medium",
                "task_type": "debugging",
            },
        ]

    def test_run_records_hashes_breakdowns_and_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "architect.pt"
            checkpoint.write_bytes(b"checkpoint-v1")
            report = run_architect_benchmark(
                self.tasks, {"task-a": "task-a: pass", "task-b": "task-b: pass"},
                evaluation_split="validation",
                checkpoint_path=checkpoint,
                evaluator=fake_evaluator({"task-a"}),
            )
        self.assertEqual(report["summary"]["passed"], 1)
        self.assertEqual(report["summary"]["pass_rate"], 0.5)
        self.assertEqual(report["evaluation_split"], "validation")
        self.assertEqual(len(report["task_set_sha256"]), 64)
        self.assertEqual(len(report["checkpoint"]["sha256"]), 64)
        self.assertEqual(report["breakdown"]["difficulty"]["easy"]["passed"], 1)
        self.assertTrue(report["summary"]["complete"])

    def test_test_split_must_be_explicitly_declared(self):
        with self.assertRaises(ValueError):
            run_architect_benchmark(
                self.tasks, {}, evaluation_split="train",
                evaluator=fake_evaluator(set()),
            )

    def test_missing_solution_makes_run_incomplete(self):
        report = run_architect_benchmark(
            self.tasks, {"task-a": "task-a: pass"},
            evaluation_split="test", evaluator=fake_evaluator({"task-a"}),
        )
        self.assertFalse(report["summary"]["complete"])
        self.assertEqual(report["results"][1]["status"], "missing_solution")

    def test_sandbox_unavailable_is_not_counted_as_valid_benchmark(self):
        def unavailable(code, tests, *, timeout_seconds):
            return {
                "passed": False, "status": "sandbox_unavailable",
                "return_code": None, "duration_seconds": 0.0,
                "stdout": "", "stderr": "Docker missing",
            }
        report = run_architect_benchmark(
            self.tasks, {"task-a": "a", "task-b": "b"},
            evaluation_split="test", evaluator=unavailable,
        )
        self.assertFalse(report["sandbox"]["available"])
        self.assertFalse(report["summary"]["complete"])

    def test_task_manifest_hash_changes_when_tests_change(self):
        first = run_architect_benchmark(
            self.tasks, {}, evaluation_split="validation",
            evaluator=fake_evaluator(set()),
        )
        changed = [dict(item) for item in self.tasks]
        changed[0]["tests"] += "\n# additional hidden assertion"
        second = run_architect_benchmark(
            changed, {}, evaluation_split="validation",
            evaluator=fake_evaluator(set()),
        )
        self.assertNotEqual(first["task_set_sha256"], second["task_set_sha256"])

    def test_comparison_reports_improvements_and_regressions(self):
        baseline = run_architect_benchmark(
            self.tasks, {"task-a": "task-a: pass", "task-b": "task-b: pass"},
            evaluation_split="test", evaluator=fake_evaluator({"task-a"}),
        )
        candidate = run_architect_benchmark(
            self.tasks, {"task-a": "task-a: pass", "task-b": "task-b: pass"},
            evaluation_split="test", evaluator=fake_evaluator({"task-b"}),
        )
        comparison = compare_architect_benchmarks(baseline, candidate)
        self.assertEqual(comparison["improved_tasks"], ["task-b"])
        self.assertEqual(comparison["regressed_tasks"], ["task-a"])
        self.assertEqual(comparison["pass_rate_delta"], 0.0)
        self.assertFalse(comparison["regression_free"])
        self.assertEqual(comparison["decision"], "no_net_change")

    def test_comparison_rejects_different_task_manifests(self):
        baseline = run_architect_benchmark(
            self.tasks, {"task-a": "a", "task-b": "b"},
            evaluation_split="test", evaluator=fake_evaluator({"task-a"}),
        )
        changed = [dict(item) for item in self.tasks]
        changed[0]["prompt"] = "A materially different prompt."
        candidate = run_architect_benchmark(
            changed, {"task-a": "a", "task-b": "b"},
            evaluation_split="test", evaluator=fake_evaluator({"task-a"}),
        )
        with self.assertRaisesRegex(ValueError, "task sets differ"):
            compare_architect_benchmarks(baseline, candidate)

    def test_comparison_rejects_validation_test_mix(self):
        validation = run_architect_benchmark(
            self.tasks, {"task-a": "a", "task-b": "b"},
            evaluation_split="validation", evaluator=fake_evaluator({"task-a"}),
        )
        test = run_architect_benchmark(
            self.tasks, {"task-a": "a", "task-b": "b"},
            evaluation_split="test", evaluator=fake_evaluator({"task-a"}),
        )
        with self.assertRaisesRegex(ValueError, "splits differ"):
            compare_architect_benchmarks(validation, test)

    def test_report_write_and_load_round_trip(self):
        report = run_architect_benchmark(
            self.tasks, {"task-a": "a", "task-b": "b"},
            evaluation_split="test", evaluator=fake_evaluator({"task-a"}),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = write_benchmark_report(report, Path(directory) / "nested" / "run.json")
            loaded = load_benchmark_report(path)
        self.assertEqual(loaded["task_set_sha256"], report["task_set_sha256"])

    def test_load_rejects_unrelated_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.json"
            path.write_text(json.dumps({"format": "other"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_benchmark_report(path)


if __name__ == "__main__":
    unittest.main()
