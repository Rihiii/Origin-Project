"""Tests for the provenance-aware ORIGIN improvement experiment ledger."""
import json
import tempfile
import unittest
from pathlib import Path

from src.origin.improvement_experiment_ledger import (
    append_experiment_record,
    build_experiment_record,
    query_experiment_ledger,
    read_experiment_ledger,
)


class ImprovementExperimentLedgerTests(unittest.TestCase):
    def setUp(self):
        self.evidence = {
            "baseline_sha256": "a" * 64,
            "task_sha256": "b" * 64,
            "evaluation_sha256": "c" * 64,
            "candidate_sha256": "d" * 64,
        }

    def record(self, **overrides):
        values = {
            "experiment_id": "exp-001",
            "component": "architect",
            "evidence": self.evidence,
            "evaluation": {
                "source": "host_independent",
                "passed": True,
                "metrics": {"tests_passed": 12, "quality": 0.9},
                "summary": "Independent host evaluator passed.",
            },
            "status": "accepted",
            "human_review_status": "approved",
            "created_at": "2026-12-12T00:00:00+00:00",
        }
        values.update(overrides)
        return build_experiment_record(**values)

    def test_builds_record_with_explicit_provenance_and_hashes(self):
        record = self.record()
        self.assertEqual(record["component"], "architect")
        self.assertEqual(record["evaluation"]["source"], "host_independent")
        self.assertEqual(record["evidence"]["candidate_sha256"], "d" * 64)
        self.assertFalse(record["trust_policy"]["automatic_deployment_performed"])

    def test_human_subjective_review_is_advisory_and_cannot_accept(self):
        with self.assertRaisesRegex(ValueError, "only a passing host_independent"):
            self.record(
                component="oracle",
                evaluation={"source": "human_subjective", "metrics": {"preference": 1.0}},
                status="accepted",
                human_review_status="advisory_only",
            )
        advisory = self.record(
            component="oracle",
            evaluation={"source": "human_subjective", "metrics": {"preference": 1.0}},
            status="evaluated",
            human_review_status="advisory_only",
        )
        self.assertEqual(advisory["human_review_status"], "advisory_only")
        self.assertFalse(advisory["trust_policy"]["human_subjective_is_ground_truth"])

    def test_model_self_report_cannot_be_accepted_or_mark_reviewed(self):
        with self.assertRaisesRegex(ValueError, "host_independent"):
            self.record(
                evaluation={"source": "model_self_report", "passed": True},
                status="accepted",
            )
        with self.assertRaisesRegex(ValueError, "cannot set human review"):
            self.record(
                evaluation={"source": "model_self_report", "passed": False},
                status="evaluated",
                human_review_status="approved",
            )

    def test_rejected_experiment_requires_reason(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.record(status="rejected", rejection_reasons=[])
        rejected = self.record(
            status="rejected", rejection_reasons=["validation regression"],
            evaluation={"source": "host_independent", "passed": False},
        )
        self.assertEqual(rejected["rejection_reasons"], ["validation regression"])

    def test_rejects_invalid_hash_and_non_finite_metric(self):
        bad = dict(self.evidence, candidate_sha256="not-a-hash")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.record(evidence=bad)
        with self.assertRaisesRegex(ValueError, "finite"):
            self.record(evaluation={
                "source": "host_independent", "passed": True,
                "metrics": {"score": float("nan")},
            })

    def test_jsonl_append_is_idempotent_and_detects_id_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiments.jsonl"
            record = self.record(status="evaluated")
            self.assertTrue(append_experiment_record(path, record))
            self.assertFalse(append_experiment_record(path, record))
            changed = self.record(
                status="evaluated",
                evaluation={"source": "host_independent", "passed": False},
            )
            with self.assertRaisesRegex(ValueError, "experiment_id collision"):
                append_experiment_record(path, changed)
            self.assertEqual(len(read_experiment_ledger(path)), 1)

    def test_not_run_source_cannot_claim_pass_or_fail(self):
        with self.assertRaisesRegex(ValueError, "must not claim"):
            self.record(
                evaluation={"source": "not_run", "passed": False},
                status="rejected", rejection_reasons=["implementation rejected"],
            )
        record = self.record(
            evaluation={"source": "not_run", "passed": None},
            status="rejected", rejection_reasons=["candidate validation failed"],
            human_review_status="pending",
        )
        self.assertIsNone(record["evaluation"]["passed"])

    def test_reader_rejects_duplicate_ids_and_malformed_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiments.jsonl"
            record = self.record(status="evaluated")
            path.write_text(
                json.dumps(record) + "\n" + json.dumps(record) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate experiment_id"):
                read_experiment_ledger(path)
            path.write_text("{broken\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid experiment ledger"):
                read_experiment_ledger(path)

    def test_query_preserves_component_and_evaluation_source_boundaries(self):
        records = [
            self.record(status="evaluated"),
            self.record(
                experiment_id="exp-002", component="oracle",
                evaluation={"source": "human_subjective", "metrics": {"preference": 0.5}},
                status="evaluated", human_review_status="advisory_only",
            ),
            self.record(
                experiment_id="exp-003", component="reasoning",
                evaluation={"source": "model_self_report", "metrics": {"confidence": 0.8}},
                status="proposed", human_review_status="pending",
            ),
        ]
        self.assertEqual(
            [r["experiment_id"] for r in query_experiment_ledger(
                records, evaluation_source="human_subjective"
            )],
            ["exp-002"],
        )
        self.assertEqual(
            [r["experiment_id"] for r in query_experiment_ledger(
                records, component="reasoning", status="proposed"
            )],
            ["exp-003"],
        )


if __name__ == "__main__":
    unittest.main()
