import unittest

from src.origin.natural_deduction import (
    NaturalDeductionProofChecker,
    verify_natural_deduction_certificate,
)
from src.origin.truth_verification import TruthVerificationEngine


class NaturalDeductionProofCheckerTests(unittest.TestCase):
    def setUp(self):
        self.checker = NaturalDeductionProofChecker()

    def test_checks_modus_ponens_independently(self):
        result = self.checker.verify_proof(
            ["P", "P -> Q"],
            "Q",
            [
                {"id": "p", "rule": "premise", "formula": "P", "premise_index": 0},
                {"id": "pq", "rule": "premise", "formula": "P -> Q", "premise_index": 1},
                {"id": "q", "rule": "implies_elim", "formula": "Q",
                 "references": ["p", "pq"]},
            ],
        )
        self.assertEqual(result["status"], "proved")
        self.assertEqual(result["processed_steps"], 3)
        self.assertTrue(verify_natural_deduction_certificate(result))

    def test_checks_conjunction_introduction_and_both_eliminations(self):
        result = self.checker.verify_proof(
            ["P", "Q"],
            "Q",
            [
                {"id": "p", "rule": "premise", "formula": "P", "premise_index": 0},
                {"id": "q", "rule": "premise", "formula": "Q", "premise_index": 1},
                {"id": "pq", "rule": "and_intro", "formula": "P & Q",
                 "references": ["p", "q"]},
                {"id": "p2", "rule": "and_elim_left", "formula": "P",
                 "references": ["pq"]},
                {"id": "q2", "rule": "and_elim_right", "formula": "Q",
                 "references": ["pq"]},
            ],
        )
        self.assertEqual(result["status"], "proved")
        self.assertTrue(verify_natural_deduction_certificate(result))

    def test_checks_disjunction_introduction_on_both_sides(self):
        left = self.checker.verify_proof(
            ["P"], "P | Q",
            [
                {"id": "p", "rule": "premise", "formula": "P", "premise_index": 0},
                {"id": "pq", "rule": "or_intro_left", "formula": "P | Q",
                 "references": ["p"]},
            ],
        )
        right = self.checker.verify_proof(
            ["Q"], "P | Q",
            [
                {"id": "q", "rule": "premise", "formula": "Q", "premise_index": 0},
                {"id": "pq", "rule": "or_intro_right", "formula": "P | Q",
                 "references": ["q"]},
            ],
        )
        self.assertEqual(left["status"], "proved")
        self.assertEqual(right["status"], "proved")

    def test_implication_introduction_discharges_an_assumption(self):
        result = self.checker.verify_proof(
            [], "P -> P",
            [
                {
                    "id": "identity",
                    "rule": "implies_intro",
                    "formula": "P -> P",
                    "assumption": {"id": "assume_p", "formula": "P"},
                    "subproof": [
                        {"id": "repeat_p", "rule": "reiteration", "formula": "P",
                         "references": ["assume_p"]},
                    ],
                },
            ],
        )
        self.assertEqual(result["status"], "proved")
        self.assertTrue(verify_natural_deduction_certificate(result))

    def test_implication_subproof_can_use_outer_premises(self):
        result = self.checker.verify_proof(
            ["P"], "Q -> P",
            [
                {"id": "p", "rule": "premise", "formula": "P", "premise_index": 0},
                {
                    "id": "q_to_p",
                    "rule": "implies_intro",
                    "formula": "Q -> P",
                    "assumption": {"id": "assume_q", "formula": "Q"},
                    "subproof": [
                        {"id": "repeat_outer_p", "rule": "reiteration", "formula": "P",
                         "references": ["p"]},
                    ],
                },
            ],
        )
        self.assertEqual(result["status"], "proved")

    def test_nested_implication_introduction(self):
        result = self.checker.verify_proof(
            [], "P -> (Q -> P)",
            [
                {
                    "id": "outer",
                    "rule": "implies_intro",
                    "formula": "P -> (Q -> P)",
                    "assumption": {"id": "assume_p", "formula": "P"},
                    "subproof": [
                        {
                            "id": "inner",
                            "rule": "implies_intro",
                            "formula": "Q -> P",
                            "assumption": {"id": "assume_q", "formula": "Q"},
                            "subproof": [
                                {"id": "repeat_p", "rule": "reiteration", "formula": "P",
                                 "references": ["assume_p"]},
                            ],
                        },
                    ],
                },
            ],
        )
        self.assertEqual(result["status"], "proved")

    def test_rejects_wrong_modus_ponens_antecedent(self):
        result = self.checker.verify_proof(
            ["R", "P -> Q"], "Q",
            [
                {"id": "r", "rule": "premise", "formula": "R", "premise_index": 0},
                {"id": "pq", "rule": "premise", "formula": "P -> Q", "premise_index": 1},
                {"id": "q", "rule": "implies_elim", "formula": "Q",
                 "references": ["r", "pq"]},
            ],
        )
        self.assertEqual(result["status"], "disproved")
        self.assertEqual(result["reason"], "modus_ponens_antecedent_mismatch")

    def test_rejects_formula_that_does_not_follow_from_rule(self):
        result = self.checker.verify_proof(
            ["P", "Q"], "P & R",
            [
                {"id": "p", "rule": "premise", "formula": "P", "premise_index": 0},
                {"id": "q", "rule": "premise", "formula": "Q", "premise_index": 1},
                {"id": "bad", "rule": "and_intro", "formula": "P & R",
                 "references": ["p", "q"]},
            ],
        )
        self.assertEqual(result["status"], "disproved")
        self.assertEqual(result["reason"], "derived_formula_mismatch")

    def test_rejects_forward_reference(self):
        result = self.checker.verify_proof(
            ["P"], "P",
            [
                {"id": "copy", "rule": "reiteration", "formula": "P",
                 "references": ["later"]},
                {"id": "later", "rule": "premise", "formula": "P", "premise_index": 0},
            ],
        )
        self.assertEqual(result["status"], "disproved")
        self.assertEqual(result["reason"], "reference_not_visible_or_not_earlier")

    def test_rejects_reference_to_line_inside_closed_subproof(self):
        result = self.checker.verify_proof(
            [], "P & P",
            [
                {
                    "id": "conditional",
                    "rule": "implies_intro",
                    "formula": "P -> P",
                    "assumption": {"id": "assumption", "formula": "P"},
                    "subproof": [
                        {"id": "private_line", "rule": "reiteration", "formula": "P",
                         "references": ["assumption"]},
                    ],
                },
                {"id": "leak", "rule": "reiteration", "formula": "P",
                 "references": ["private_line"]},
            ],
        )
        self.assertEqual(result["status"], "disproved")
        self.assertEqual(result["reason"], "reference_not_visible_or_not_earlier")

    def test_rejects_implication_with_wrong_discharged_assumption(self):
        result = self.checker.verify_proof(
            [], "Q -> P",
            [
                {
                    "id": "bad",
                    "rule": "implies_intro",
                    "formula": "Q -> P",
                    "assumption": {"id": "assumption", "formula": "P"},
                    "subproof": [
                        {"id": "repeat", "rule": "reiteration", "formula": "P",
                         "references": ["assumption"]},
                    ],
                },
            ],
        )
        self.assertEqual(result["status"], "disproved")
        self.assertEqual(result["reason"], "derived_formula_mismatch")

    def test_rejects_invalid_premise_index_and_boolean_index(self):
        for index in (1, True, -1):
            result = self.checker.verify_proof(
                ["P"], "P",
                [{"id": "p", "rule": "premise", "formula": "P", "premise_index": index}],
            )
            self.assertEqual(result["status"], "disproved")

    def test_rejects_duplicate_ids_and_unknown_rules(self):
        duplicate = self.checker.verify_proof(
            ["P"], "P",
            [
                {"id": "same", "rule": "premise", "formula": "P", "premise_index": 0},
                {"id": "same", "rule": "reiteration", "formula": "P", "references": ["same"]},
            ],
        )
        unknown = self.checker.verify_proof(
            ["P"], "P",
            [{"id": "p", "rule": "model_says_true", "formula": "P"}],
        )
        self.assertEqual(duplicate["reason"], "duplicate_step_id")
        self.assertEqual(unknown["reason"], "unsupported_inference_rule")

    def test_rejects_extra_fields_in_a_proof_step(self):
        result = self.checker.verify_proof(
            ["P"], "P",
            [{"id": "p", "rule": "premise", "formula": "P",
              "premise_index": 0, "trusted": True}],
        )
        self.assertEqual(result["status"], "disproved")
        self.assertEqual(result["reason"], "step_fields_do_not_match_rule")

    def test_reports_malformed_formula_as_unknown(self):
        result = self.checker.verify_proof(
            ["P && Q"], "Q",
            [{"id": "p", "rule": "premise", "formula": "P && Q", "premise_index": 0}],
        )
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "formula_parse_failed")

    def test_final_line_must_equal_requested_conclusion(self):
        result = self.checker.verify_proof(
            ["P"], "Q",
            [{"id": "p", "rule": "premise", "formula": "P", "premise_index": 0}],
        )
        self.assertEqual(result["status"], "disproved")
        self.assertEqual(result["reason"], "final_line_does_not_match_conclusion")

    def test_step_budget_returns_unknown(self):
        checker = NaturalDeductionProofChecker(max_steps=1)
        result = checker.verify_proof(
            ["P"], "P",
            [
                {"id": "p", "rule": "premise", "formula": "P", "premise_index": 0},
                {"id": "copy", "rule": "reiteration", "formula": "P",
                 "references": ["p"]},
            ],
        )
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "proof_could_not_be_checked")

    def test_empty_proof_is_not_accepted(self):
        result = self.checker.verify_proof([], "P", [])
        self.assertEqual(result["status"], "disproved")
        self.assertEqual(result["reason"], "proof_has_no_steps")

    def test_certificate_replay_detects_tampering(self):
        certificate = self.checker.verify_proof(
            ["P"], "P",
            [{"id": "p", "rule": "premise", "formula": "P", "premise_index": 0}],
        )
        tampered = dict(certificate)
        tampered["status"] = "disproved"
        self.assertFalse(verify_natural_deduction_certificate(tampered))

    def test_certificate_replay_accepts_a_replayable_rejection(self):
        certificate = self.checker.verify_proof(
            ["P"], "Q",
            [{"id": "p", "rule": "premise", "formula": "P", "premise_index": 0}],
        )
        self.assertEqual(certificate["status"], "disproved")
        self.assertTrue(verify_natural_deduction_certificate(certificate))


    def test_formal_claim_dispatch_uses_the_independent_checker(self):
        result = TruthVerificationEngine().verify_claim({
            "kind": "natural_deduction_proof",
            "premises": ["P", "P -> Q"],
            "conclusion": "Q",
            "steps": [
                {"id": "p", "rule": "premise", "formula": "P", "premise_index": 0},
                {"id": "pq", "rule": "premise", "formula": "P -> Q", "premise_index": 1},
                {"id": "q", "rule": "implies_elim", "formula": "Q",
                 "references": ["p", "pq"]},
            ],
        })
        self.assertEqual(result["kind"], "natural_deduction_proof")
        self.assertEqual(result["status"], "proved")

    def test_formal_claim_dispatch_rejects_an_invalid_proof(self):
        result = TruthVerificationEngine().verify_claim({
            "kind": "natural_deduction_proof",
            "premises": ["R", "P -> Q"],
            "conclusion": "Q",
            "steps": [
                {"id": "r", "rule": "premise", "formula": "R", "premise_index": 0},
                {"id": "pq", "rule": "premise", "formula": "P -> Q", "premise_index": 1},
                {"id": "q", "rule": "implies_elim", "formula": "Q",
                 "references": ["r", "pq"]},
            ],
        })
        self.assertEqual(result["status"], "disproved")


if __name__ == "__main__":
    unittest.main()
