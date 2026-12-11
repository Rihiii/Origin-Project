"""Tests for the reviewed reasoning fine-tuning and benchmark pipeline."""
import hashlib
import tempfile
import unittest
from pathlib import Path

from src.origin.reasoning_training_cycle import run_reviewed_reasoning_training_cycle


class ReviewedReasoningTrainingCycleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.baseline = self.root / "baseline.ckpt"
        self.baseline.write_bytes(b"baseline checkpoint")
        self.validation = [
            {
                "id": f"validation-{index}",
                "prompt": f"Independent validation question {index}?",
                "category": "logic",
                "difficulty": "easy",
                "expected_answer": f"answer-{index}",
            }
            for index in range(20)
        ]
        self.test = [{
            "id": "test-final-1",
            "prompt": "A separately held-out final question?",
            "category": "logic",
            "difficulty": "medium",
            "expected_answer": "final-answer",
        }]
        self.feedback = [
            {
                "status": "approved",
                "feedback_id": f"feedback-{index}",
                "prompt": f"Reviewed correction example {index}?",
                "category": "logic",
                "difficulty": "easy",
                "task_id": f"source-{index}",
                "source_task_set_sha256": "a" * 64,
                "training_target": f"reviewed-answer-{index}",
                "review": {
                    "decision": "approved",
                    "reviewer": "human-reviewer",
                    "evidence": "Verified against the original source and independent calculation.",
                },
            }
            for index in range(3)
        ]

    def tearDown(self):
        self.temporary.cleanup()

    def _trainer(self, accepted=True):
        def train(records, output_dir, checkpoint_path, **kwargs):
            if accepted:
                Path(checkpoint_path).write_bytes(b"candidate checkpoint")
                digest = hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest()
            else:
                digest = None
            return {
                "training": {"accepted": accepted},
                "checkpoint": {
                    "accepted": accepted,
                    "published": accepted,
                    "sha256": digest,
                },
                "approved_records_seen": len(records),
            }
        return train

    def _solver_factory(self, candidate_mode="correct"):
        def factory(path, *, device, max_new_tokens):
            is_candidate = Path(path).name == "candidate.ckpt"

            def solve(task):
                if not is_candidate:
                    return "baseline-wrong"
                if candidate_mode == "wrong":
                    return "still-wrong"
                if candidate_mode == "partial":
                    return self.validation[0]["expected_answer"] if task["id"] == "validation-0" else "still-wrong"
                return task.get("expected_answer", "final-answer") if task["id"].startswith("test-") else f"answer-{task['id'].split('-')[-1]}"

            return solve
        return factory

    def _run(self, **kwargs):
        candidate = self.root / "candidate.ckpt"
        return run_reviewed_reasoning_training_cycle(
            self.baseline,
            self.feedback,
            self.validation,
            self.root / "work",
            candidate,
            trainer=self._trainer(),
            solver_factory=self._solver_factory(),
            **kwargs,
        )

    def test_finetunes_then_benchmarks_and_marks_eligible_without_activation(self):
        result = self._run(test_tasks=self.test)
        self.assertEqual(result["status"], "eligible_pending_human_review")
        self.assertEqual(result["promotion_gate"]["decision"], "eligible_for_promotion")
        self.assertEqual(result["validation_comparison"]["pass_rate_delta"], 1.0)
        self.assertIsNotNone(result["test_evaluation"])
        self.assertFalse(result["test_evaluation"]["used_for_selection"])
        self.assertFalse(result["weights_activated"])
        self.assertEqual(self.baseline.read_bytes(), b"baseline checkpoint")

    def test_accepts_canonical_records_written_by_approved_feedback_export(self):
        canonical = [
            {
                "id": item["feedback_id"],
                "prompt": item["prompt"],
                "category": item["category"],
                "difficulty": item["difficulty"],
                "expected_answer": item["training_target"],
                "source_task_id": item["task_id"],
                "source_task_set_sha256": item["source_task_set_sha256"],
                "reviewed_by": item["review"]["reviewer"],
                "review_evidence": item["review"]["evidence"],
            }
            for item in self.feedback
        ]
        result = run_reviewed_reasoning_training_cycle(
            self.baseline, canonical, self.validation,
            self.root / "work", self.root / "candidate.ckpt",
            trainer=self._trainer(),
            solver_factory=self._solver_factory(),
        )
        self.assertEqual(result["status"], "eligible_pending_human_review")
        self.assertEqual(result["training"]["approved_records_seen"], 3)

    def test_training_rejection_stops_before_candidate_reasoning_benchmark(self):
        candidate = self.root / "candidate.ckpt"
        result = run_reviewed_reasoning_training_cycle(
            self.baseline, self.feedback, self.validation,
            self.root / "work", candidate,
            trainer=self._trainer(accepted=False),
            solver_factory=self._solver_factory(),
        )
        self.assertEqual(result["status"], "training_rejected")
        self.assertIsNone(result["candidate_validation"])
        self.assertFalse(candidate.exists())
        self.assertFalse(result["weights_activated"])

    def test_reasoning_gate_rejects_candidate_without_improvement(self):
        candidate = self.root / "candidate.ckpt"
        result = run_reviewed_reasoning_training_cycle(
            self.baseline, self.feedback, self.validation,
            self.root / "work", candidate,
            trainer=self._trainer(),
            solver_factory=self._solver_factory("wrong"),
        )
        self.assertEqual(result["status"], "candidate_rejected_by_reasoning_gate")
        self.assertFalse(result["promotion_gate"]["approved"])
        self.assertFalse(result["weights_activated"])

    def test_rejects_validation_test_overlap_before_training(self):
        overlapping_test = [dict(self.validation[0])]
        called = []
        with self.assertRaisesRegex(ValueError, "IDs must be disjoint"):
            run_reviewed_reasoning_training_cycle(
                self.baseline, self.feedback, self.validation,
                self.root / "work", self.root / "candidate.ckpt",
                test_tasks=overlapping_test,
                trainer=lambda *args, **kwargs: called.append(True),
                solver_factory=self._solver_factory(),
            )
        self.assertEqual(called, [])

    def test_rejects_unapproved_feedback_and_existing_candidate(self):
        with self.assertRaisesRegex(ValueError, "at least three"):
            run_reviewed_reasoning_training_cycle(
                self.baseline, self.feedback[:2], self.validation,
                self.root / "work", self.root / "candidate.ckpt",
                trainer=self._trainer(), solver_factory=self._solver_factory(),
            )
        existing = self.root / "existing.ckpt"
        existing.write_bytes(b"do not overwrite")
        with self.assertRaises(FileExistsError):
            run_reviewed_reasoning_training_cycle(
                self.baseline, self.feedback, self.validation,
                self.root / "work", existing,
                trainer=self._trainer(), solver_factory=self._solver_factory(),
            )
        self.assertEqual(existing.read_bytes(), b"do not overwrite")


if __name__ == "__main__":
    unittest.main()
