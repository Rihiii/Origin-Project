"""Tests for human-reviewed ORIGIN reasoning feedback."""
import json
import tempfile
import unittest
from pathlib import Path

from src.origin.reasoning_benchmark import run_reasoning_benchmark
from src.origin.reasoning_feedback import (
    approve_reasoning_feedback_item,
    build_reasoning_review_queue,
    collect_approved_reasoning_feedback,
    write_approved_reasoning_feedback,
)


class ReasoningFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [
            {"id": f"r-{i}", "prompt": f"Compute {i} + 1", "category": "mathematics",
             "difficulty": "easy", "expected_answer": str(i + 1)}
            for i in range(3)
        ]
        self.report = run_reasoning_benchmark(
            self.tasks, lambda task: "wrong", evaluation_split="validation"
        ) | {"checkpoint_sha256": "c" * 64}
        self.queue = build_reasoning_review_queue(self.report, self.tasks)

    def test_queue_contains_only_failures_and_never_uses_model_answer_as_target(self):
        self.assertEqual(self.queue["summary"]["failed_items"], 3)
        item = self.queue["items"][0]
        self.assertEqual(item["status"], "pending_review")
        self.assertNotIn("training_target", item)
        self.assertEqual(item["model_answer"], "wrong")

    def test_rejects_mismatched_task_set_and_incomplete_report(self):
        changed = [dict(task) for task in self.tasks]
        changed[0]["prompt"] = "changed"
        with self.assertRaisesRegex(ValueError, "does not match"):
            build_reasoning_review_queue(self.report, changed)
        incomplete = dict(self.report)
        incomplete["summary"] = dict(self.report["summary"], complete=False)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            build_reasoning_review_queue(incomplete, self.tasks)

    def test_approval_requires_reviewer_evidence_and_trusted_answer(self):
        item = self.queue["items"][0]
        with self.assertRaisesRegex(ValueError, "reviewer"):
            approve_reasoning_feedback_item(item, reviewer="", verified_answer="1", evidence="Verified from source")
        with self.assertRaisesRegex(ValueError, "evidence"):
            approve_reasoning_feedback_item(item, reviewer="reviewer", verified_answer="1", evidence="short")
        with self.assertRaisesRegex(ValueError, "trusted reference"):
            approve_reasoning_feedback_item(item, reviewer="reviewer", verified_answer="999", evidence="Verified from source material")

    def test_only_approved_evidence_backed_items_are_exported(self):
        item = self.queue["items"][0]
        approved = approve_reasoning_feedback_item(
            item, reviewer="human-reviewer", verified_answer="1",
            evidence="Checked against the arithmetic calculation.",
        )
        records = collect_approved_reasoning_feedback([item, approved])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["expected_answer"], "1")
        self.assertNotIn("model_answer", records[0])
        with tempfile.TemporaryDirectory() as directory:
            path = write_approved_reasoning_feedback(
                [item, approved], Path(directory) / "feedback.jsonl"
            )
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["reviewed_by"], "human-reviewer")

    def test_rejects_duplicate_approved_feedback_ids(self):
        item = approve_reasoning_feedback_item(
            self.queue["items"][0], reviewer="reviewer", verified_answer="1",
            evidence="Checked independently against calculation.",
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            collect_approved_reasoning_feedback([item, item])


if __name__ == "__main__":
    unittest.main()
