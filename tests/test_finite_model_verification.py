import unittest

from src.origin.finite_model_verification import (
    FiniteModelVerificationEngine,
    verify_finite_model_certificate,
)
from src.origin.reasoning import ReasoningEngine
from src.origin.truth_verification import (
    TruthVerificationEngine,
    create_formal_verification_evaluator,
)


def valid_plan(problem, context):
    return {
        "objective": problem,
        "constraints": [],
        "unknowns": [],
        "acceptance_criteria": ["Host checks and scoped model checks pass"],
        "steps": ["Inspect finite structure", "Evaluate quantified formula", "Check result"],
    }


def sample_structure():
    return {
        "domain": ["socrates", "plato"],
        "constants": {
            "socrates": "socrates",
            "plato": "plato",
        },
        "predicates": {
            "Human": {
                "arity": 1,
                "tuples": [["socrates"], ["plato"]],
            },
            "Mortal": {
                "arity": 1,
                "tuples": [["socrates"], ["plato"]],
            },
            "Loves": {
                "arity": 2,
                "tuples": [["socrates", "plato"]],
            },
            "EmptyRelation": {
                "arity": 1,
                "tuples": [[left, right] for left in range(1, 17) for right in range(1, 17)],
            },
        },
    }


class FiniteModelVerificationTests(unittest.TestCase):
    def setUp(self):
        self.engine = FiniteModelVerificationEngine()
        self.structure = sample_structure()

    def test_universal_implication_is_verified_in_the_supplied_model(self):
        result = self.engine.verify_formula(
            "forall x. Human(x) -> Mortal(x)",
            self.structure,
        )
        self.assertEqual(result["status"], "verified_in_model")
        self.assertTrue(result["truth_value"])
        self.assertEqual(result["proof_scope"], "explicit_finite_structure_only")
        self.assertTrue(verify_finite_model_certificate(result))

    def test_universal_falsehood_returns_a_counterexample(self):
        result = self.engine.verify_formula(
            "forall x. Loves(x, plato)",
            self.structure,
        )
        self.assertEqual(result["status"], "disproved_in_model")
        self.assertFalse(result["truth_value"])
        self.assertEqual(
            result["quantifier_trace"][-1]["counterexample"],
            "plato",
        )

    def test_existential_truth_returns_a_witness(self):
        result = self.engine.verify_formula(
            "exists x. Human(x) and Loves(x, plato)",
            self.structure,
        )
        self.assertEqual(result["status"], "verified_in_model")
        witness_events = [
            item for item in result["quantifier_trace"]
            if item["quantifier"] == "exists"
        ]
        self.assertEqual(witness_events[-1]["witness"], "socrates")

    def test_existential_falsehood_checks_the_full_domain(self):
        result = self.engine.verify_formula(
            "exists x. Loves(plato, x)",
            self.structure,
        )
        self.assertEqual(result["status"], "disproved_in_model")
        event = result["quantifier_trace"][-1]
        self.assertFalse(event["result"])
        self.assertEqual(event["values_checked"], 2)

    def test_nested_quantifiers_are_evaluated_over_the_finite_domain(self):
        structure = sample_structure()
        structure["predicates"]["Loves"]["tuples"] = [
            ["socrates", "plato"],
            ["plato", "socrates"],
        ]
        result = self.engine.verify_formula(
            "forall x. exists y. Loves(x, y)",
            structure,
        )
        self.assertEqual(result["status"], "verified_in_model")
        self.assertEqual(
            sum(item["quantifier"] == "exists" for item in result["quantifier_trace"]),
            2,
        )

    def test_nested_quantifier_failure_has_an_outer_counterexample(self):
        result = self.engine.verify_formula(
            "forall x. exists y. Loves(x, y)",
            self.structure,
        )
        self.assertEqual(result["status"], "disproved_in_model")
        outer = [
            item for item in result["quantifier_trace"]
            if item["quantifier"] == "forall"
        ]
        self.assertEqual(outer[-1]["counterexample"], "plato")

    def test_unicode_quantifiers_are_supported(self):
        result = self.engine.verify_formula(
            "∀x. Human(x) -> Mortal(x)",
            self.structure,
        )
        self.assertEqual(result["status"], "verified_in_model")

    def test_equality_and_inequality_use_domain_identity(self):
        same = self.engine.verify_formula("forall x. x = x", self.structure)
        different = self.engine.verify_formula(
            "exists x. x != socrates",
            self.structure,
        )
        self.assertEqual(same["status"], "verified_in_model")
        self.assertEqual(different["status"], "verified_in_model")
        witness = [
            item for item in different["quantifier_trace"]
            if item["quantifier"] == "exists"
        ][-1]["witness"]
        self.assertEqual(witness, "plato")

    def test_empty_predicate_extension_is_false_for_every_argument(self):
        result = self.engine.verify_formula(
            "forall x. EmptyRelation(x)",
            self.structure,
        )
        self.assertEqual(result["status"], "disproved_in_model")

    def test_parentheses_and_connective_precedence_are_respected(self):
        result = self.engine.verify_formula(
            "forall x. (Human(x) and Mortal(x)) -> Human(x)",
            self.structure,
        )
        self.assertEqual(result["status"], "verified_in_model")

    def test_free_variables_are_not_silently_treated_as_domain_members(self):
        result = self.engine.verify_formula("Human(y)", self.structure)
        self.assertEqual(result["status"], "unknown")
        self.assertIn("unbound_variable_or_unknown_constant", result["reason"])

    def test_uninterpreted_predicate_is_unknown_not_false(self):
        result = self.engine.verify_formula(
            "forall x. Knows(x, socrates)",
            self.structure,
        )
        self.assertEqual(result["status"], "unknown")
        self.assertIn("predicate_not_interpreted", result["reason"])

    def test_predicate_arity_mismatch_is_unknown(self):
        result = self.engine.verify_formula(
            "Human(socrates, plato)",
            self.structure,
        )
        self.assertEqual(result["status"], "unknown")
        self.assertIn("predicate_arity_mismatch", result["reason"])

    def test_integer_terms_must_belong_to_the_domain(self):
        result = self.engine.verify_formula(
            "exists x. x = 99",
            self.structure,
        )
        self.assertEqual(result["status"], "unknown")
        self.assertIn("integer_term_outside_domain", result["reason"])

    def test_malformed_formula_is_unknown(self):
        result = self.engine.verify_formula(
            "forall x. Human(x) && Mortal(x)",
            self.structure,
        )
        self.assertEqual(result["status"], "unknown")

    def test_invalid_constant_reference_is_unknown(self):
        structure = sample_structure()
        structure["constants"]["zeus"] = "not-in-domain"
        result = self.engine.verify_formula(
            "Human(socrates)",
            structure,
        )
        self.assertEqual(result["status"], "unknown")
        self.assertIn("constant_outside_domain", result["reason"])

    def test_duplicate_domain_values_are_rejected(self):
        structure = sample_structure()
        structure["domain"] = ["socrates", "socrates"]
        result = self.engine.verify_formula("Human(socrates)", structure)
        self.assertEqual(result["status"], "unknown")
        self.assertIn("domain_values_must_be_unique", result["reason"])

    def test_domain_limit_stops_without_partial_truth_claim(self):
        engine = FiniteModelVerificationEngine(max_domain_size=1)
        result = engine.verify_formula(
            "forall x. Human(x)",
            self.structure,
        )
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "domain_size_limit_exceeded")

    def test_evaluation_step_limit_stops_without_partial_truth_claim(self):
        engine = FiniteModelVerificationEngine(
            max_domain_size=16,
            max_evaluation_steps=32,
        )
        structure = {
            "domain": list(range(1, 17)),
            "predicates": {
                "Rel": {"arity": 2, "tuples": []},
            },
        }
        result = engine.verify_formula(
            "forall x. forall y. Rel(x, y)",
            structure,
        )
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "evaluation_step_limit_exceeded")

    def test_certificate_detects_formula_tampering(self):
        result = self.engine.verify_formula(
            "forall x. Human(x)",
            self.structure,
        )
        changed = dict(result)
        changed["formula"] = "exists x. Human(x)"
        self.assertFalse(verify_finite_model_certificate(changed))

    def test_certificate_detects_structure_tampering(self):
        result = self.engine.verify_formula(
            "forall x. Human(x)",
            self.structure,
        )
        changed = dict(result)
        changed["structure"] = dict(result["structure"])
        changed["structure"]["predicates"] = {}
        self.assertFalse(verify_finite_model_certificate(changed))

    def test_truth_verification_claims_preserve_model_scope(self):
        verifier = TruthVerificationEngine()
        report = verifier.verify_claims([
            {
                "kind": "finite_model_formula",
                "formula": "forall x. Human(x) -> Mortal(x)",
                "structure": self.structure,
            },
            {
                "kind": "arithmetic",
                "expression": "6 * 7 == 42",
            },
        ])
        self.assertEqual(report["status"], "verified_with_scoped_claims")
        self.assertEqual(report["verified_in_model_count"], 1)
        self.assertEqual(report["proved_count"], 1)

    def test_truth_verification_aggregates_a_model_counterexample_as_failure(self):
        report = TruthVerificationEngine().verify_claims([{
            "kind": "finite_model_formula",
            "formula": "forall x. Loves(x, plato)",
            "structure": self.structure,
        }])
        self.assertEqual(report["status"], "disproved")
        self.assertEqual(report["disproved_in_model_count"], 1)

    def test_reasoning_gate_accepts_valid_model_scoped_claim_with_host_checks(self):
        evaluator = create_formal_verification_evaluator(
            lambda *args: {
                "passed": True,
                "score": 0.95,
                "evidence": ["independent host checks passed"],
            }
        )
        engine = ReasoningEngine(
            valid_plan,
            lambda *args: {
                "answer": "Every human in this supplied finite model is mortal.",
                "formal_claims": [{
                    "kind": "finite_model_formula",
                    "formula": "forall x. Human(x) -> Mortal(x)",
                    "structure": self.structure,
                }],
            },
            evaluator,
            candidate_count=1,
            max_attempts=1,
        )
        result = engine.solve("Check the finite-model implication")
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(
            result["evaluation"]["formal_verification"]["status"],
            "verified_with_scoped_claims",
        )

    def test_reasoning_gate_blocks_a_counterexample_in_the_supplied_model(self):
        evaluator = create_formal_verification_evaluator(
            lambda *args: {"passed": True, "score": 1.0}
        )
        engine = ReasoningEngine(
            valid_plan,
            lambda *args: {
                "answer": "All people love Plato.",
                "formal_claims": [{
                    "kind": "finite_model_formula",
                    "formula": "forall x. Loves(x, plato)",
                    "structure": self.structure,
                }],
            },
            evaluator,
            candidate_count=1,
            max_attempts=1,
        )
        result = engine.solve("Check a universal claim")
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(
            result["evaluation"]["formal_verification"]["results"][0]["status"],
            "disproved_in_model",
        )

    def test_reasoning_gate_blocks_an_unknown_finite_model_claim(self):
        evaluator = create_formal_verification_evaluator(
            lambda *args: {"passed": True, "score": 1.0}
        )
        engine = ReasoningEngine(
            valid_plan,
            lambda *args: {
                "answer": "Unknown predicate claim",
                "formal_claims": [{
                    "kind": "finite_model_formula",
                    "formula": "forall x. Missing(x)",
                    "structure": self.structure,
                }],
            },
            evaluator,
            candidate_count=1,
            max_attempts=1,
        )
        result = engine.solve("Check an uninterpreted claim")
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(
            result["evaluation"]["formal_verification"]["status"],
            "unknown",
        )


if __name__ == "__main__":
    unittest.main()
