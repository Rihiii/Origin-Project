"""Tests for evidence-gated ORIGIN reasoning self-improvement."""
import json
import tempfile
import unittest
from pathlib import Path

from src.origin.reasoning_benchmark import run_reasoning_benchmark
from src.origin.reasoning_self_improvement import run_reasoning_improvement_cycle


class ReasoningSelfImprovementTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [
            {
                "id": f"task-{index}",
                "prompt": f"Question {index}",
                "category": "logic",
                "difficulty": "easy",
                "expected_answer": "correct",
            }
            for index in range(20)
        ]
        self.baseline = run_reasoning_benchmark(
            self.tasks, lambda task: "wrong",
            evaluation_split="validation",
        ) | {"checkpoint_sha256": "a" * 64}

    def candidate(self, answer="correct", checkpoint="b" * 64, summary=None):
        report = run_reasoning_benchmark(
            self.tasks, lambda task: answer,
            evaluation_split="validation",
        ) | {"checkpoint_sha256": checkpoint}
        return {
            "candidate_id": "candidate-1",
            "change_summary": summary or "Improve multi-step answer consistency",
            "candidate_report": report,
        }

    def test_generates_eligible_proposal_without_deploying(self):
        seen = {}

        def generator(context):
            seen.update(context)
            return [self.candidate()]

        result = run_reasoning_improvement_cycle(
            self.baseline, self.tasks, generator,
            reviewer_feedback=[{
                "task_id": "task-0",
                "concerns": ["Check intermediate arithmetic"],
                "suggested_checks": ["Add a multi-step arithmetic case"],
            }],
        )
        self.assertEqual(result["eligible_count"], 1)
        self.assertEqual(result["proposals"][0]["status"], "eligible_pending_human_review")
        self.assertFalse(result["deployment_performed"])
        self.assertFalse(result["weights_modified"])
        self.assertEqual(result["review_signal_count"], 1)
        self.assertNotIn("expected_answer", seen["failure_signals"][0])
        self.assertNotIn("acceptable_reference_answers", seen["failure_signals"][0])

    def test_rejects_candidate_with_regressions(self):
        baseline = run_reasoning_benchmark(
            self.tasks,
            lambda task: "correct" if task["id"] != "task-0" else "wrong",
            evaluation_split="validation",
        ) | {"checkpoint_sha256": "a" * 64}
        candidate_report = run_reasoning_benchmark(
            self.tasks,
            lambda task: "correct" if task["id"] != "task-1" else "wrong",
            evaluation_split="validation",
        ) | {"checkpoint_sha256": "b" * 64}
        result = run_reasoning_improvement_cycle(
            baseline, self.tasks,
            lambda context: [{
                "candidate_id": "regression",
                "change_summary": "Candidate with a regression",
                "candidate_report": candidate_report,
            }],
            minimum_improvement=0.01,
        )
        self.assertEqual(result["eligible_count"], 0)
        self.assertEqual(result["proposals"][0]["status"], "rejected")

    def test_persists_proposals_as_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proposals.jsonl"
            generator = lambda context: [self.candidate()]
            first = run_reasoning_improvement_cycle(
                self.baseline, self.tasks, generator, proposal_store_path=path
            )
            second = run_reasoning_improvement_cycle(
                self.baseline, self.tasks, generator, proposal_store_path=path
            )
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(first["proposals"][0]["proposal_id"], second["proposals"][0]["proposal_id"])

    def test_store_rejects_same_proposal_id_with_changed_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proposals.jsonl"
            run_reasoning_improvement_cycle(
                self.baseline, self.tasks,
                lambda context: [self.candidate(summary="Original proposal summary")],
                proposal_store_path=path,
            )
            with self.assertRaisesRegex(ValueError, "proposal_id collision"):
                run_reasoning_improvement_cycle(
                    self.baseline, self.tasks,
                    lambda context: [self.candidate(summary="Changed proposal summary")],
                    proposal_store_path=path,
                )
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["change_summary"], "Original proposal summary")

    def test_store_rejects_duplicate_ids_already_on_disk(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proposals.jsonl"
            record = run_reasoning_improvement_cycle(
                self.baseline, self.tasks,
                lambda context: [self.candidate()],
                proposal_store_path=path,
            )["proposals"][0]
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate proposal_id"):
                run_reasoning_improvement_cycle(
                    self.baseline, self.tasks,
                    lambda context: [self.candidate()],
                    proposal_store_path=path,
                )

    def test_rejects_test_baseline_and_invalid_candidate_limit(self):
        test_baseline = self.baseline | {"evaluation_split": "test"}
        with self.assertRaises(ValueError):
            run_reasoning_improvement_cycle(test_baseline, self.tasks, lambda context: [])
        with self.assertRaises(ValueError):
            run_reasoning_improvement_cycle(
                self.baseline, self.tasks, lambda context: [], max_candidates=0
            )

    def test_invalid_candidate_evidence_becomes_rejected_proposal(self):
        result = run_reasoning_improvement_cycle(
            self.baseline, self.tasks,
            lambda context: [{
                "candidate_id": "wrong-task-set",
                "change_summary": "Invalid benchmark",
                "candidate_report": self.candidate()["candidate_report"] | {
                    "task_set_sha256": "0" * 64
                },
            }],
        )
        self.assertEqual(result["rejected_count"], 1)
        self.assertIn("invalid_candidate_evidence", result["proposals"][0]["reasons"][0])


if __name__ == "__main__":
    unittest.main()
