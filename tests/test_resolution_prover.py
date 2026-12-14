import hashlib
import json
import unittest

from src.origin.resolution_prover import (
    ResolutionProver,
    verify_resolution_certificate,
)
from src.origin.truth_verification import TruthVerificationEngine


class ResolutionProverTests(unittest.TestCase):
    def setUp(self):
        self.prover = ResolutionProver()

    def test_proves_modus_ponens_with_a_resolution_refutation(self):
        result = self.prover.prove(["P", "P -> Q"], "Q")
        self.assertEqual(result["status"], "proved")
        self.assertEqual(result["reason"], "empty_clause_derived")
        self.assertIsNotNone(result["empty_clause_index"])
        self.assertTrue(result["derivations"])
        self.assertTrue(verify_resolution_certificate(result))

    def test_proves_a_multi_step_implication_chain(self):
        result = self.prover.prove(
            ["P -> Q", "Q -> R", "P"],
            "R",
        )
        self.assertEqual(result["status"], "proved")
        self.assertTrue(verify_resolution_certificate(result))

    def test_proves_conjunction_elimination(self):
        result = self.prover.prove(["P & Q"], "P")
        self.assertEqual(result["status"], "proved")
        self.assertTrue(verify_resolution_certificate(result))

    def test_proves_biconditional_reasoning(self):
        result = self.prover.prove(["P <-> Q", "P"], "Q")
        self.assertEqual(result["status"], "proved")
        self.assertTrue(verify_resolution_certificate(result))

    def test_proves_tautology_without_premises(self):
        result = self.prover.prove([], "P | !P")
        self.assertEqual(result["status"], "proved")
        self.assertEqual(result["reason"], "empty_clause_derived")
        self.assertTrue(verify_resolution_certificate(result))

    def test_returns_a_valid_counterexample_for_invalid_entailment(self):
        result = self.prover.prove(["P -> Q"], "Q")
        self.assertEqual(result["status"], "disproved")
        witness = result["counterexample"]
        self.assertEqual(witness, {"P": False, "Q": False})
        self.assertTrue(witness["P"] is False)
        self.assertTrue(verify_resolution_certificate(result))

    def test_inconsistent_premises_are_not_reported_as_ordinary_proofs(self):
        result = self.prover.prove(["P", "!P"], "Q")
        self.assertEqual(result["status"], "vacuously_proved")
        self.assertFalse(result["premises_consistent"])
        self.assertTrue(verify_resolution_certificate(result))

    def test_constants_are_handled_without_guessing(self):
        true_goal = self.prover.prove([], "true")
        false_goal = self.prover.prove([], "false")
        self.assertEqual(true_goal["status"], "proved")
        self.assertEqual(false_goal["status"], "disproved")
        self.assertTrue(verify_resolution_certificate(true_goal))
        self.assertTrue(verify_resolution_certificate(false_goal))

    def test_reports_unknown_when_resolution_step_budget_is_exhausted(self):
        prover = ResolutionProver(max_resolution_steps=1)
        result = prover.prove(["P", "P -> Q"], "Q")
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "resolution_step_limit_exceeded")
        self.assertTrue(verify_resolution_certificate(result))

    def test_reports_unknown_when_initial_clause_budget_is_exceeded(self):
        prover = ResolutionProver(max_clauses=1)
        result = prover.prove(["P", "P -> Q"], "Q")
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "clause_limit_exceeded")
        self.assertTrue(verify_resolution_certificate(result))

    def test_reports_unknown_when_variable_budget_is_exceeded(self):
        prover = ResolutionProver(max_variables=2)
        result = prover.prove([], "P & Q & R")
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "variable_limit_exceeded")

    def test_reports_unknown_for_malformed_formulas(self):
        result = self.prover.prove(["P && Q"], "Q")
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "formula_parse_failed")

    def test_replay_detects_a_tampered_derivation(self):
        result = self.prover.prove(["P", "P -> Q"], "Q")
        tampered = dict(result)
        tampered["derivations"] = []
        self.assertFalse(verify_resolution_certificate(tampered))

    def test_replay_detects_a_tampered_counterexample(self):
        result = self.prover.prove(["P -> Q"], "Q")
        tampered = dict(result)
        tampered["counterexample"] = {"P": True, "Q": True}
        self.assertFalse(verify_resolution_certificate(tampered))

    def test_independent_checker_rejects_a_rehashed_invalid_inference(self):
        result = self.prover.prove(["P", "P -> Q"], "Q")
        tampered = dict(result)
        tampered["derivations"] = [dict(step) for step in result["derivations"]]
        tampered["derivations"][0]["pivot"] = "NOT_A_PIVOT"
        payload = {
            key: value for key, value in tampered.items()
            if key != "certificate_sha256"
        }
        tampered["certificate_sha256"] = hashlib.sha256(
            json.dumps(
                payload, ensure_ascii=False, sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        self.assertFalse(verify_resolution_certificate(tampered))

    def test_independent_checker_rejects_a_rehashed_cnf_mismatch(self):
        result = self.prover.prove(["P", "P -> Q"], "Q")
        tampered = dict(result)
        tampered["input_clauses"] = [[["UNRELATED", True]]]
        payload = {
            key: value for key, value in tampered.items()
            if key != "certificate_sha256"
        }
        tampered["certificate_sha256"] = hashlib.sha256(
            json.dumps(
                payload, ensure_ascii=False, sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        self.assertFalse(verify_resolution_certificate(tampered))

    def test_replay_rejects_a_non_mapping_and_wrong_format(self):
        self.assertFalse(verify_resolution_certificate([]))
        result = self.prover.prove(["P"], "P")
        tampered = dict(result)
        tampered["format"] = "other-certificate"
        self.assertFalse(verify_resolution_certificate(tampered))

    def test_formal_claim_dispatch_runs_resolution_search(self):
        result = TruthVerificationEngine().verify_claim({
            "kind": "resolution_entailment",
            "premises": ["P", "P -> Q"],
            "conclusion": "Q",
        })
        self.assertEqual(result["kind"], "resolution_entailment")
        self.assertEqual(result["status"], "proved")

    def test_formal_claim_dispatch_blocks_a_counterexample(self):
        result = TruthVerificationEngine().verify_claim({
            "kind": "resolution_entailment",
            "premises": ["P -> Q"],
            "conclusion": "Q",
        })
        self.assertEqual(result["status"], "disproved")
        self.assertIsNotNone(result["counterexample"])


if __name__ == "__main__":
    unittest.main()
