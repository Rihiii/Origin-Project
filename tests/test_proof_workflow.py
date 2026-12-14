import json
import tempfile
import unittest
from pathlib import Path

from src.origin.proof_workflow import (
    ProofWorkflow,
    verify_proof_workflow_checkpoint,
)


class ProofWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.workflow = ProofWorkflow()
        self.claims = [
            {"kind": "propositional_entailment",
             "premises": ["P", "P -> Q"], "conclusion": "Q"},
            {"kind": "arithmetic", "expression": "6 * 7 == 42"},
            {"kind": "first_order_horn",
             "clauses": [
                 {"head": {"predicate": "Human", "terms": [{"const": "socrates"}]}, "body": []}
             ],
             "query": {"predicate": "Human", "terms": [{"const": "socrates"}]}},
        ]

    def test_run_pauses_and_resumes_without_repeating_completed_claims(self):
        first = self.workflow.run(self.claims, max_claims=1)
        self.assertEqual(first["status"], "paused")
        self.assertEqual(first["completed_claims"], 1)
        self.assertTrue(verify_proof_workflow_checkpoint(first["checkpoint"]))
        resumed = self.workflow.resume(self.claims, first["checkpoint"])
        self.assertEqual(resumed["status"], "completed")
        self.assertEqual(resumed["completed_claims"], 3)
        self.assertEqual([item["status"] for item in resumed["results"]],
                         ["proved", "proved", "proved"])

    def test_checkpoint_round_trip_uses_atomic_json_persistence(self):
        paused = self.workflow.run(self.claims, max_claims=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "proof-state.json"
            self.workflow.save_checkpoint(paused["checkpoint"], path)
            loaded = self.workflow.load_checkpoint(path)
            self.assertEqual(loaded, paused["checkpoint"])
            final = self.workflow.resume(self.claims, loaded)
            self.assertEqual(final["status"], "completed")

    def test_checkpoint_tampering_is_rejected(self):
        paused = self.workflow.run(self.claims, max_claims=1)
        tampered = dict(paused["checkpoint"])
        tampered["cursor"] = 2
        self.assertFalse(verify_proof_workflow_checkpoint(tampered))
        blocked = self.workflow.resume(self.claims, tampered)
        self.assertEqual(blocked["status"], "blocked")
        self.assertEqual(blocked["reason"], "invalid_checkpoint")

    def test_checkpoint_cannot_be_reused_for_different_claims(self):
        paused = self.workflow.run(self.claims, max_claims=1)
        changed = list(self.claims)
        changed[0] = {"kind": "arithmetic", "expression": "1 == 1"}
        result = self.workflow.resume(changed, paused["checkpoint"])
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["reason"], "checkpoint_claims_mismatch")

    def test_failure_diagnostics_distinguish_unknown_from_false(self):
        claims = [{"kind": "propositional_entailment",
                   "premises": ["P"], "conclusion": "Q"}]
        result = self.workflow.run(claims)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["proof_status"], "disproved")
        self.assertEqual(result["results"][0]["diagnosis"]["category"], "counterexample_found")

    def test_invalid_checkpoint_cannot_be_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                self.workflow.save_checkpoint({"format": "forged"}, Path(directory) / "x.json")


if __name__ == "__main__":
    unittest.main()
