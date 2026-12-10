"""Tests for the reviewed reasoning feedback dataset adapter."""
import json
import tempfile
import unittest
from pathlib import Path

from src.origin.reasoning_feedback_dataset import (
    load_approved_feedback_jsonl,
    prepare_reasoning_feedback_dialogues,
)


class ReasoningFeedbackDatasetTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {
                "id": f"feedback-{index}",
                "prompt": f"Reasoning task {index}",
                "category": "logic",
                "difficulty": "medium",
                "expected_answer": f"verified answer {index}",
                "source_task_id": f"task-{index}",
                "source_task_set_sha256": "a" * 64,
                "reviewed_by": "reviewer",
                "review_evidence": "Independently checked against a trusted derivation.",
                "model_answer": "incorrect model output must not be learned",
                "untrusted_extra": "must not be copied",
            }
            for index in range(12)
        ]

    def test_creates_audited_train_validation_test_dialogues(self):
        with tempfile.TemporaryDirectory() as directory:
            report = prepare_reasoning_feedback_dialogues(self.records, directory, seed=9)
            split_dir = Path(directory) / "splits"
            self.assertTrue(report["split_report"]["ready_for_training_review"])
            for name in ("train", "validation", "test"):
                rows = [json.loads(line) for line in (split_dir / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertTrue(rows)
                for row in rows:
                    self.assertEqual([m["role"] for m in row["messages"]], ["user", "assistant"])
                    self.assertNotIn("incorrect model output", json.dumps(row))
                    self.assertNotIn("untrusted_extra", json.dumps(row))

    def test_rejects_missing_review_provenance(self):
        rows = [dict(row) for row in self.records]
        rows[0]["review_evidence"] = "short"
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "evidence"):
                prepare_reasoning_feedback_dialogues(rows, directory)

    def test_rejects_invalid_source_hash(self):
        rows = [dict(row) for row in self.records]
        rows[0]["source_task_set_sha256"] = "not-a-hash"
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare_reasoning_feedback_dialogues(rows, directory)

    def test_rejects_duplicate_feedback_ids(self):
        rows = [*self.records, dict(self.records[0])]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "duplicate feedback id"):
                prepare_reasoning_feedback_dialogues(rows, directory)

    def test_rejects_duplicate_prompts_and_conflicting_targets(self):
        rows = [dict(row) for row in self.records]
        rows[1]["prompt"] = "  REASONING TASK 0  "
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "conflicting"):
                prepare_reasoning_feedback_dialogues(rows, directory)
        rows[1]["expected_answer"] = self.records[0]["expected_answer"]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "duplicate normalized prompt"):
                prepare_reasoning_feedback_dialogues(rows, directory)

    def test_rejects_overlap_with_protected_validation_or_test_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "held-out prompt leakage"):
                prepare_reasoning_feedback_dialogues(
                    self.records, directory,
                    protected_prompts=["  REASONING TASK 4 "],
                )

    def test_jsonl_loader_rejects_invalid_json_and_empty_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "feedback.jsonl"
            path.write_text("{bad json}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 1"):
                load_approved_feedback_jsonl(path)
            path.write_text("\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must not be empty"):
                load_approved_feedback_jsonl(path)


if __name__ == "__main__":
    unittest.main()
