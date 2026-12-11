"""Tests for the human-controlled reasoning checkpoint registry."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.origin.reasoning_model_registry import (
    activate_reasoning_checkpoint,
    initialize_reasoning_model_registry,
    load_reasoning_model_registry,
    register_eligible_reasoning_candidate,
    rollback_reasoning_checkpoint,
    verify_reasoning_model_registry,
    main,
)


class ReasoningModelRegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.baseline = self.root / "baseline.pt"
        self.baseline.write_bytes(b"known-good-baseline")
        self.candidate = self.root / "candidate.pt"
        self.candidate.write_bytes(b"reviewed-candidate")
        self.registry = self.root / "registry.json"
        initialize_reasoning_model_registry(self.registry, self.baseline)

    def tearDown(self):
        self.temp.cleanup()

    def _report(self):
        return {
            "format": "origin-reviewed-reasoning-training-cycle",
            "status": "eligible_pending_human_review",
            "weights_activated": False,
            "candidate_checkpoint_sha256": hashlib.sha256(
                self.candidate.read_bytes()
            ).hexdigest(),
            "validation_comparison": {"pass_rate_delta": 0.1},
            "promotion_gate": {"approved": True},
            "test_evaluation": None,
        }

    def test_registration_never_changes_active_checkpoint(self):
        data = register_eligible_reasoning_candidate(
            self.registry, "candidate-1", self.candidate, self._report()
        )
        self.assertEqual(data["active_checkpoint_id"], "baseline")
        self.assertEqual(
            data["checkpoints"]["candidate-1"]["status"],
            "eligible_pending_human_review",
        )

    def test_candidate_must_match_training_report_hash(self):
        report = self._report()
        report["candidate_checkpoint_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash"):
            register_eligible_reasoning_candidate(
                self.registry, "candidate-1", self.candidate, report
            )

    def test_candidate_requires_eligible_report(self):
        report = self._report()
        report["status"] = "candidate_rejected_by_reasoning_gate"
        with self.assertRaisesRegex(ValueError, "eligible"):
            register_eligible_reasoning_candidate(
                self.registry, "candidate-1", self.candidate, report
            )

    def test_activation_requires_review_and_preserves_rollback(self):
        register_eligible_reasoning_candidate(
            self.registry, "candidate-1", self.candidate, self._report()
        )
        with self.assertRaises(ValueError):
            activate_reasoning_checkpoint(
                self.registry, "candidate-1", reviewed_by="reviewer",
                review_evidence="too short",
            )
        data = activate_reasoning_checkpoint(
            self.registry, "candidate-1", reviewed_by="human reviewer",
            review_evidence="Compared benchmark failures and verified the candidate behavior.",
        )
        self.assertEqual(data["active_checkpoint_id"], "candidate-1")
        self.assertEqual(data["previous_checkpoint_id"], "baseline")
        self.assertEqual(data["checkpoints"]["baseline"]["status"], "rollback_available")

    def test_rollback_restores_previous_hash_verified_checkpoint(self):
        register_eligible_reasoning_candidate(
            self.registry, "candidate-1", self.candidate, self._report()
        )
        activate_reasoning_checkpoint(
            self.registry, "candidate-1", reviewed_by="human reviewer",
            review_evidence="Compared benchmark failures and verified the candidate behavior.",
        )
        data = rollback_reasoning_checkpoint(
            self.registry, reviewed_by="human reviewer",
            reason="Candidate caused a verified regression in production checks.",
        )
        self.assertEqual(data["active_checkpoint_id"], "baseline")
        self.assertEqual(data["previous_checkpoint_id"], "candidate-1")
        self.assertEqual(data["checkpoints"]["baseline"]["status"], "active")

    def test_tampered_candidate_cannot_be_activated(self):
        register_eligible_reasoning_candidate(
            self.registry, "candidate-1", self.candidate, self._report()
        )
        self.candidate.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "hash"):
            activate_reasoning_checkpoint(
                self.registry, "candidate-1", reviewed_by="human reviewer",
                review_evidence="Compared benchmark failures and verified the candidate behavior.",
            )

    def test_registry_audit_accepts_healthy_checkpoints(self):
        report = verify_reasoning_model_registry(self.registry)
        self.assertTrue(report["valid"])
        self.assertEqual(report["checkpoint_count"], 1)
        self.assertEqual(report["issue_count"], 0)

    def test_registry_audit_detects_checkpoint_tampering(self):
        self.baseline.write_bytes(b"modified")
        report = verify_reasoning_model_registry(self.registry)
        self.assertFalse(report["valid"])
        self.assertIn("sha256_mismatch", [item["issue"] for item in report["issues"]])

    def test_cli_initializes_and_verifies_registry(self):
        from contextlib import redirect_stdout
        from io import StringIO

        output = StringIO()
        with redirect_stdout(output):
            result = main([
                "init", "--registry", str(self.root / "cli-registry.json"),
                "--checkpoint", str(self.baseline),
            ])
        self.assertEqual(result, 0)
        self.assertIn('"status": "initialized"', output.getvalue())
        output = StringIO()
        with redirect_stdout(output):
            result = main([
                "verify", "--registry", str(self.root / "cli-registry.json"),
            ])
        self.assertEqual(result, 0)
        self.assertIn('"valid": true', output.getvalue())

    def test_tampered_rollback_checkpoint_is_rejected(self):
        register_eligible_reasoning_candidate(
            self.registry, "candidate-1", self.candidate, self._report()
        )
        activate_reasoning_checkpoint(
            self.registry, "candidate-1", reviewed_by="human reviewer",
            review_evidence="Compared benchmark failures and verified the candidate behavior.",
        )
        self.baseline.write_bytes(b"changed baseline")
        with self.assertRaisesRegex(ValueError, "rollback checkpoint"):
            rollback_reasoning_checkpoint(
                self.registry, reviewed_by="human reviewer",
                reason="Candidate caused a verified regression in production checks.",
            )


if __name__ == "__main__":
    unittest.main()
