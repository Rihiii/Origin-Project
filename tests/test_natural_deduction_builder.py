import unittest

from src.origin.natural_deduction_builder import (
    NaturalDeductionProofBuilder,
    verify_natural_deduction_search_certificate,
)
from src.origin.natural_deduction import verify_natural_deduction_certificate
from src.origin.truth_verification import TruthVerificationEngine


class NaturalDeductionProofBuilderTests(unittest.TestCase):
    def setUp(self):
        self.builder = NaturalDeductionProofBuilder()

    def assert_generated_proof_is_checked(self, result):
        self.assertEqual(result["status"], "proved")
        self.assertIsNotNone(result["proof"])
        self.assertEqual(result["proof"]["status"], "proved")
        self.assertTrue(verify_natural_deduction_certificate(result["proof"]))
        self.assertTrue(verify_natural_deduction_search_certificate(result))

    def test_builds_modus_ponens_automatically(self):
        result = self.builder.build_proof(["P", "P -> Q"], "Q")
        self.assert_generated_proof_is_checked(result)
        self.assertGreaterEqual(result["search_stats"]["forward_steps"], 1)

    def test_builds_a_multi_step_implication_chain(self):
        result = self.builder.build_proof(
            ["P -> Q", "Q -> R", "P"], "R"
        )
        self.assert_generated_proof_is_checked(result)
        self.assertGreaterEqual(result["search_stats"]["forward_steps"], 2)

    def test_builds_conjunction_introduction_from_two_premises(self):
        result = self.builder.build_proof(["P", "Q"], "P & Q")
        self.assert_generated_proof_is_checked(result)

    def test_uses_conjunction_elimination(self):
        result = self.builder.build_proof(["P & Q"], "Q")
        self.assert_generated_proof_is_checked(result)

    def test_builds_identity_implication_using_a_discharged_assumption(self):
        result = self.builder.build_proof([], "P -> P")
        self.assert_generated_proof_is_checked(result)
        step = result["proof"]["steps"][0]
        self.assertEqual(step["rule"], "implies_intro")
        self.assertTrue(step["subproof"])

    def test_builds_nested_implications(self):
        result = self.builder.build_proof([], "P -> (Q -> P)")
        self.assert_generated_proof_is_checked(result)
        self.assertEqual(result["search_stats"]["max_depth_reached"], 2)

    def test_subproof_can_reuse_an_outer_premise(self):
        result = self.builder.build_proof(["P"], "Q -> P")
        self.assert_generated_proof_is_checked(result)

    def test_builds_disjunction_from_a_provable_disjunct(self):
        result = self.builder.build_proof(["P"], "P | Q")
        self.assert_generated_proof_is_checked(result)

    def test_tries_the_right_disjunct_when_left_is_not_derivable(self):
        result = self.builder.build_proof(["Q"], "P | Q")
        self.assert_generated_proof_is_checked(result)
        self.assertEqual(result["proof"]["steps"][-2]["rule"], "or_intro_right")

    def test_reports_unknown_when_supported_rules_cannot_find_a_proof(self):
        result = self.builder.build_proof([], "P -> Q")
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "goal_not_derivable_with_supported_rules")
        self.assertIsNone(result["proof"])
        self.assertTrue(verify_natural_deduction_search_certificate(result))

    def test_step_limit_returns_unknown_not_a_false_proof(self):
        builder = NaturalDeductionProofBuilder(max_steps=2)
        result = builder.build_proof(["P", "P -> Q"], "Q")
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "proof_step_limit_exceeded")
        self.assertTrue(verify_natural_deduction_search_certificate(result))

    def test_depth_limit_returns_unknown(self):
        builder = NaturalDeductionProofBuilder(max_depth=1)
        result = builder.build_proof([], "P -> (Q -> (R -> P))")
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "subproof_depth_limit_exceeded")

    def test_malformed_formula_returns_unknown(self):
        result = self.builder.build_proof(["P && Q"], "Q")
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "formula_parse_failed")

    def test_tampering_with_generated_steps_is_detected(self):
        result = self.builder.build_proof(["P", "P -> Q"], "Q")
        tampered = dict(result)
        tampered["proof"] = dict(result["proof"])
        tampered["proof"]["steps"] = []
        self.assertFalse(verify_natural_deduction_search_certificate(tampered))

    def test_search_result_is_not_accepted_if_checker_rejects_the_proof(self):
        result = self.builder.build_proof(["P"], "P")
        proof = result["proof"]
        proof["status"] = "disproved"
        self.assertFalse(verify_natural_deduction_certificate(proof))


    def test_formal_claim_dispatch_builds_and_checks_a_proof(self):
        result = TruthVerificationEngine().verify_claim({
            "kind": "natural_deduction_search",
            "premises": ["P", "P -> Q"],
            "conclusion": "Q",
        })
        self.assertEqual(result["kind"], "natural_deduction_search")
        self.assertEqual(result["status"], "proved")
        self.assertEqual(result["proof"]["status"], "proved")

    def test_formal_claim_dispatch_does_not_call_search_failure_a_disproof(self):
        result = TruthVerificationEngine().verify_claim({
            "kind": "natural_deduction_search",
            "premises": [],
            "conclusion": "P -> Q",
        })
        self.assertEqual(result["status"], "unknown")


if __name__ == "__main__":
    unittest.main()
