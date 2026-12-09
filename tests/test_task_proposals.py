"""Tests for deterministic Architect task proposal generation."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.origin.task_proposals import (
    build_architect_task_proposals,
    generate_architect_task_proposals,
    verify_reference_solutions,
)


class ArchitectTaskProposalTests(unittest.TestCase):
    def test_proposals_are_deterministic_and_draft(self):
        first = build_architect_task_proposals()
        second = build_architect_task_proposals()
        self.assertEqual(first, second)
        self.assertGreaterEqual(len(first), 10)
        self.assertTrue(all(
            task["provenance"]["review_status"] == "draft"
            for task in first
        ))
        self.assertEqual(len({task["id"] for task in first}), len(first))

    def test_all_reference_solutions_pass_bundled_tests(self):
        report = verify_reference_solutions(build_architect_task_proposals())
        self.assertTrue(report["all_passed"], report["results"])
        self.assertEqual(report["passed"], report["tasks"])

    def test_generator_writes_valid_jsonl_only_after_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "proposals.jsonl"
            report = generate_architect_task_proposals(destination)
            lines = destination.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), report["generated_tasks"])
            records = [json.loads(line) for line in lines]
            self.assertTrue(all(
                item["provenance"]["review_status"] == "draft"
                for item in records
            ))

    def test_failed_verification_does_not_write_output(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "proposals.jsonl"
            with patch(
                "src.origin.task_proposals.verify_reference_solutions",
                return_value={"all_passed": False},
            ):
                with self.assertRaises(RuntimeError):
                    generate_architect_task_proposals(destination)
            self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
