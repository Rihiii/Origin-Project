"""Tests for sandbox execution and proposal review controls."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.origin.proposal_review import (
    audit_architect_proposals,
    review_architect_proposal,
)
from src.origin.sandbox_runner import evaluate_python_solution_sandboxed
from src.origin.task_proposals import build_architect_task_proposals


class ProposalReviewTests(unittest.TestCase):
    def _write_proposals(self, directory):
        path = Path(directory) / "proposals.jsonl"
        records = build_architect_task_proposals()
        path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
            encoding="utf-8",
        )
        return path, records

    def test_quality_audit_reports_metrics_without_auto_approval(self):
        with tempfile.TemporaryDirectory() as directory:
            path, records = self._write_proposals(directory)
            report = audit_architect_proposals(path)
            self.assertEqual(report["summary"]["proposals"], len(records))
            self.assertFalse(report["automatic_approval"])
            self.assertIn("test_methods", report["results"][0])
            self.assertTrue(report["summary"]["all_static_checks_passed"], report["results"])

    def test_approve_records_reviewer_and_rationale(self):
        with tempfile.TemporaryDirectory() as directory:
            path, records = self._write_proposals(directory)
            task_id = records[0]["id"]
            result = review_architect_proposal(
                path, task_id, decision="approve",
                reviewer="human-reviewer",
                rationale="Reviewed the requirements, edge cases, and reference implementation.",
            )
            updated = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            target = next(item for item in updated if item["id"] == task_id)
            self.assertEqual(target["provenance"]["review_status"], "reviewed")
            self.assertEqual(target["review"]["decision"], "approve")
            self.assertTrue(Path(result["review_log"]).exists())

    def test_reject_is_not_export_approved(self):
        with tempfile.TemporaryDirectory() as directory:
            path, records = self._write_proposals(directory)
            task_id = records[0]["id"]
            result = review_architect_proposal(
                path, task_id, decision="reject",
                reviewer="human-reviewer",
                rationale="The prompt is ambiguous and needs a clearer contract.",
            )
            self.assertEqual(result["review_status"], "rejected")

    def test_second_review_requires_explicit_manual_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            path, records = self._write_proposals(directory)
            review_architect_proposal(
                path, records[0]["id"], decision="reject",
                reviewer="human-reviewer", rationale="Reject due to unclear expected behavior.",
            )
            with self.assertRaises(ValueError):
                review_architect_proposal(
                    path, records[0]["id"], decision="approve",
                    reviewer="human-reviewer", rationale="Reconsidered the requirements.",
                )

    def test_short_rationale_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path, records = self._write_proposals(directory)
            with self.assertRaises(ValueError):
                review_architect_proposal(
                    path, records[0]["id"], decision="approve",
                    reviewer="human-reviewer", rationale="no",
                )


class SandboxedExecutionTests(unittest.TestCase):
    def test_missing_docker_returns_unavailable(self):
        with patch("src.origin.sandbox_runner.shutil.which", return_value=None):
            result = evaluate_python_solution_sandboxed(
                "def add(a, b): return a + b",
                "class T(unittest.TestCase):\n def test_add(self): self.assertEqual(candidate.add(1, 2), 3)",
            )
        self.assertEqual(result["status"], "sandbox_unavailable")
        self.assertFalse(result["passed"])

    def test_docker_command_has_isolation_controls(self):
        with patch("src.origin.sandbox_runner.shutil.which", return_value="/usr/bin/docker"):
            with patch(
                "src.origin.sandbox_runner.subprocess.run",
                return_value=SimpleNamespace(returncode=0),
            ) as run:
                result = evaluate_python_solution_sandboxed(
                    "def add(a, b): return a + b",
                    "class T(unittest.TestCase):\n def test_add(self): self.assertEqual(candidate.add(1, 2), 3)",
                )
        self.assertTrue(result["passed"])
        command = run.call_args.args[0]
        self.assertIn("--network=none", command)
        self.assertIn("--read-only", command)
        self.assertIn("--cap-drop=ALL", command)
        self.assertIn("--pids-limit=32", command)
        self.assertEqual(command.count("--mount"), 0)
        self.assertIn("-i", command)
        self.assertIn("timeout", command)
        self.assertIn("def add", run.call_args.kwargs["input"])

    def test_source_size_and_timeout_are_bounded(self):
        with self.assertRaises(ValueError):
            evaluate_python_solution_sandboxed(
                "x" * 130_000, "class T: pass"
            )
        with self.assertRaises(ValueError):
            evaluate_python_solution_sandboxed(
                "x=1", "class T: pass", timeout_seconds=31
            )

    def test_runtime_timeout_is_reported(self):
        with patch("src.origin.sandbox_runner.shutil.which", return_value="/usr/bin/docker"):
            with patch(
                "src.origin.sandbox_runner.subprocess.run",
                side_effect=__import__("subprocess").TimeoutExpired("docker", 1),
            ):
                result = evaluate_python_solution_sandboxed("x=1", "class T: pass")
        self.assertEqual(result["status"], "timeout")


if __name__ == "__main__":
    unittest.main()
