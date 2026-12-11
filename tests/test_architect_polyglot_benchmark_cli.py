"""Tests for the checkpoint-driven Architect polyglot benchmark CLI."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from examples.benchmark_origin_architect_polyglot import main


class ArchitectPolyglotBenchmarkCliTests(unittest.TestCase):
    def test_runs_checkpoint_benchmark_and_writes_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks_path = root / "validation.jsonl"
            tasks_path.write_text(
                json.dumps({
                    "id": "py-example", "language": "python",
                    "prompt": "Implement a function.", "starter_code": "",
                    "tests": "class T(unittest.TestCase): pass",
                    "category": "fundamentals", "difficulty": "easy",
                    "task_type": "implementation",
                }) + "\n",
                encoding="utf-8",
            )
            report = {
                "format": "origin-architect-polyglot-evaluation",
                "evaluation_split": "validation",
                "task_set_sha256": "a" * 64,
                "checkpoint": {"sha256": "b" * 64},
                "summary": {"tasks": 1, "passed": 1, "failed": 0, "pass_rate": 1.0, "complete": True},
                "breakdown": {"language": {"python": {"tasks": 1, "passed": 1, "failed": 0, "pass_rate": 1.0}}},
                "generation": {"tasks_requested": 1, "tasks_with_source": 1, "tasks_without_source": 0},
                "generated_solutions": {"py-example": {"solution.py": "def f(): return 1"}},
            }
            args = [
                "--checkpoint", str(root / "architect.pt"),
                "--tasks", str(tasks_path),
                "--split", "validation",
                "--output", str(root / "reports" / "report.json"),
                "--generated-solutions-output", str(root / "reports" / "solutions.json"),
            ]
            with patch("examples.benchmark_origin_architect_polyglot.run_architect_torch_checkpoint_benchmark", return_value=report) as run:
                with patch("builtins.print"):
                    self.assertEqual(main(args), 0)
            run.assert_called_once()
            self.assertEqual(run.call_args.kwargs["evaluation_split"], "validation")
            saved = json.loads((root / "reports" / "report.json").read_text(encoding="utf-8"))
            solutions = json.loads((root / "reports" / "solutions.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["task_set_sha256"], "a" * 64)
            self.assertIn("py-example", solutions)

    def test_returns_nonzero_for_model_failures_or_incomplete_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = root / "tasks.jsonl"
            tasks.write_text(
                json.dumps({
                    "id": "one", "language": "python", "prompt": "Do it.",
                    "starter_code": "", "tests": "class T: pass",
                    "category": "fundamentals", "difficulty": "easy",
                    "task_type": "implementation",
                }) + "\n",
                encoding="utf-8",
            )
            report = {
                "format": "origin-architect-polyglot-evaluation",
                "evaluation_split": "test", "task_set_sha256": "a" * 64,
                "checkpoint": {"sha256": "b" * 64},
                "summary": {"tasks": 1, "passed": 0, "failed": 1, "pass_rate": 0.0, "complete": True},
                "breakdown": {"language": {}},
                "generation": {"tasks_requested": 1, "tasks_with_source": 1, "tasks_without_source": 0},
                "generated_solutions": {},
            }
            args = ["--checkpoint", "model.pt", "--tasks", str(tasks), "--split", "test",
                    "--output", str(root / "r.json"), "--generated-solutions-output", str(root / "s.json")]
            with patch("examples.benchmark_origin_architect_polyglot.run_architect_torch_checkpoint_benchmark", return_value=report):
                with patch("builtins.print"):
                    self.assertEqual(main(args), 1)


if __name__ == "__main__":
    unittest.main()
