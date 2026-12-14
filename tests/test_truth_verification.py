import unittest

from src.origin.reasoning import ReasoningEngine
from src.origin.truth_verification import (
    TruthVerificationEngine,
    create_formal_verification_evaluator,
    verify_arithmetic_certificate,
    verify_propositional_certificate,
)


def valid_plan(problem, context):
    return {
        "objective": problem,
        "constraints": [],
        "unknowns": [],
        "acceptance_criteria": ["Trusted evaluation passes"],
        "steps": ["State claims", "Verify claims", "Evaluate result"],
    }


class TruthVerificationTests(unittest.TestCase):
    def setUp(self):
        self.engine = TruthVerificationEngine()

    def test_proves_modus_ponens(self):
        result = self.engine.verify_propositional_entailment(
            ["P", "P -> Q"], "Q"
        )
        self.assertEqual(result["status"], "proved")
        self.assertTrue(result["premises_consistent"])
        self.assertGreater(result["valuations_checked"], 0)
        self.assertTrue(verify_propositional_certificate(result))

    def test_returns_a_counterexample_for_invalid_entailment(self):
        result = self.engine.verify_propositional_entailment(["P -> Q"], "Q")
        self.assertEqual(result["status"], "disproved")
        self.assertEqual(
            result["counterexample"],
            {"P": False, "Q": False},
        )
        self.assertTrue(verify_propositional_certificate(result))

    def test_reports_inconsistent_premises_as_vacuous_not_proved(self):
        result = self.engine.verify_propositional_entailment(
            ["P", "!P"], "Q"
        )
        self.assertEqual(result["status"], "vacuously_proved")
        self.assertFalse(result["premises_consistent"])

    def test_supports_textual_operators_and_precedence(self):
        result = self.engine.verify_propositional_entailment(
            ["P and Q"], "Q & P"
        )
        self.assertEqual(result["status"], "proved")
        self.assertEqual(
            self.engine.verify_propositional_entailment([], "P or not P")["status"],
            "proved",
        )

    def test_rejects_malformed_formula_as_unknown(self):
        result = self.engine.verify_propositional_entailment(["P && Q"], "Q")
        self.assertEqual(result["status"], "unknown")
        self.assertIn("token", result["reason"])

    def test_variable_limit_stops_without_guessing(self):
        engine = TruthVerificationEngine(max_variables=2)
        result = engine.verify_propositional_entailment([], "P and Q and R")
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "variable_limit_exceeded")
        self.assertEqual(result["valuations_checked"], 0)

    def test_certificate_replay_detects_tampering(self):
        certificate = self.engine.verify_propositional_entailment(["P"], "P")
        tampered = dict(certificate)
        tampered["status"] = "disproved"
        self.assertFalse(verify_propositional_certificate(tampered))

    def test_exact_arithmetic_proves_integer_and_fraction_statements(self):
        integer = self.engine.verify_arithmetic_statement("2 + 3 * 4 == 14")
        fraction = self.engine.verify_arithmetic_statement("1 / 3 + 1 / 3 == 2 / 3")
        self.assertEqual(integer["status"], "proved")
        self.assertEqual(fraction["status"], "proved")
        self.assertTrue(verify_arithmetic_certificate(fraction))

    def test_exact_decimal_handling_avoids_binary_float_rounding(self):
        result = self.engine.verify_arithmetic_statement("0.1 + 0.2 == 0.3")
        self.assertEqual(result["status"], "proved")

    def test_arithmetic_counterexample_is_disproved(self):
        result = self.engine.verify_arithmetic_statement("7 * 8 == 55")
        self.assertEqual(result["status"], "disproved")
        self.assertEqual(result["comparisons"][0]["left"], "56")
        self.assertEqual(result["comparisons"][0]["right"], "55")

    def test_chained_comparisons_are_checked(self):
        self.assertEqual(
            self.engine.verify_arithmetic_statement("1 < 2 <= 2")["status"],
            "proved",
        )
        self.assertEqual(
            self.engine.verify_arithmetic_statement("1 < 2 < 2")["status"],
            "disproved",
        )

    def test_arithmetic_rejects_calls_and_names(self):
        self.assertEqual(
            self.engine.verify_arithmetic_statement("__import__('os').system('id')")["status"],
            "unknown",
        )
        self.assertEqual(
            self.engine.verify_arithmetic_statement("value + 1 == 2")["status"],
            "unknown",
        )

    def test_arithmetic_limits_zero_division_and_power(self):
        self.assertEqual(
            self.engine.verify_arithmetic_statement("1 / 0 == 1")["status"],
            "unknown",
        )
        self.assertEqual(
            self.engine.verify_arithmetic_statement("2 ** 99 == 1")["status"],
            "unknown",
        )

    def test_arithmetic_certificate_replay_detects_tampering(self):
        certificate = self.engine.verify_arithmetic_statement("4 ** 2 == 16")
        tampered = dict(certificate)
        tampered["comparisons"] = []
        self.assertFalse(verify_arithmetic_certificate(tampered))

    def test_formal_claim_collection_requires_every_claim_to_be_proved(self):
        result = self.engine.verify_claims([
            {"kind": "arithmetic", "expression": "6 * 7 == 42"},
            {"kind": "propositional_entailment", "premises": ["P"], "conclusion": "Q"},
        ])
        self.assertEqual(result["status"], "disproved")
        self.assertEqual(result["proved_count"], 1)
        self.assertEqual(result["disproved_count"], 1)

    def test_reasoning_engine_blocks_a_candidate_with_a_false_formal_claim(self):
        evaluator = create_formal_verification_evaluator(
            lambda *args: {"passed": True, "score": 1.0, "evidence": ["host tests passed"]}
        )
        engine = ReasoningEngine(
            valid_plan,
            lambda *args: {
                "answer": "42",
                "formal_claims": [{"kind": "arithmetic", "expression": "6 * 7 == 41"}],
            },
            evaluator,
            candidate_count=1,
            max_attempts=1,
        )
        result = engine.solve("Check the arithmetic answer")
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(result["evaluation"]["status"], "formal_verification_blocked")
        self.assertEqual(
            result["evaluation"]["formal_verification"]["status"], "disproved"
        )

    def test_reasoning_engine_accepts_only_when_both_checks_pass(self):
        evaluator = create_formal_verification_evaluator(
            lambda *args: {"passed": True, "score": 0.95, "evidence": ["host tests passed"]}
        )
        engine = ReasoningEngine(
            valid_plan,
            lambda *args: {
                "answer": "42",
                "formal_claims": [{"kind": "arithmetic", "expression": "6 * 7 == 42"}],
            },
            evaluator,
            candidate_count=1,
            max_attempts=1,
        )
        result = engine.solve("Check the arithmetic answer")
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["evaluation"]["formal_verification"]["status"], "proved")

    def test_formal_proof_does_not_override_a_failed_trusted_evaluator(self):
        evaluator = create_formal_verification_evaluator(
            lambda *args: {"passed": False, "score": 0.1, "issues": ["host test failed"]}
        )
        engine = ReasoningEngine(
            valid_plan,
            lambda *args: {
                "answer": "42",
                "formal_claims": [{"kind": "arithmetic", "expression": "6 * 7 == 42"}],
            },
            evaluator,
            candidate_count=1,
            max_attempts=1,
        )
        result = engine.solve("Check the arithmetic answer")
        self.assertEqual(result["status"], "unverified")
        self.assertFalse(result["evaluation"]["passed"])

    def test_caller_required_formal_claims_cannot_be_omitted_by_the_solver(self):
        required = [{"kind": "arithmetic", "expression": "6 * 7 == 41"}]
        observed = {"planner": None, "solver": None}

        def planner(problem, context):
            observed["planner"] = context.get("required_formal_claims")
            return valid_plan(problem, context)

        def solver(problem, plan, index, attempt, feedback):
            observed["solver"] = plan.get("required_formal_claims")
            return {"answer": "candidate without any claims"}

        evaluator = create_formal_verification_evaluator(
            lambda *args: {"passed": True, "score": 1.0, "evidence": ["host tests passed"]}
        )
        engine = ReasoningEngine(
            planner,
            solver,
            evaluator,
            candidate_count=2,
            max_attempts=1,
        )
        result = engine.solve(
            "Check a required arithmetic obligation",
            required_formal_claims=required,
        )
        self.assertEqual(observed["planner"], required)
        self.assertEqual(observed["solver"], required)
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(
            result["evaluation"]["formal_verification"]["status"],
            "disproved",
        )
        self.assertTrue(all(
            "formal_verification" in candidate
            for candidate in result["decision_trace"][0]["candidates"]
        ))

    def test_required_formal_claims_can_pass_when_all_proofs_and_host_checks_pass(self):
        evaluator = create_formal_verification_evaluator(
            lambda *args: {"passed": True, "score": 0.95, "evidence": ["host checks passed"]}
        )
        engine = ReasoningEngine(
            valid_plan,
            lambda *args: {"answer": "candidate omits the required claim"},
            evaluator,
            candidate_count=1,
            max_attempts=1,
        )
        result = engine.solve(
            "Check a required valid arithmetic obligation",
            required_formal_claims=[
                {"kind": "arithmetic", "expression": "2 * 3 + 4 == 10"}
            ],
        )
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(
            result["evaluation"]["formal_verification"]["status"],
            "proved",
        )

    def test_required_formal_claim_input_is_bounded_and_validated(self):
        engine = ReasoningEngine(
            valid_plan,
            lambda *args: {"answer": "candidate"},
            lambda *args: {"passed": True, "score": 1.0},
        )
        with self.assertRaises(ValueError):
            engine.solve(
                "Invalid requirements",
                required_formal_claims=[{"kind": "arithmetic"}] * 17,
            )
        with self.assertRaises(TypeError):
            engine.solve(
                "Invalid requirements",
                required_formal_claims=["not a claim"],
            )

    def test_candidate_without_formal_claims_keeps_existing_evaluator_behavior(self):
        evaluator = create_formal_verification_evaluator(
            lambda *args: {"passed": True, "score": 0.9, "evidence": ["trusted test"]}
        )
        engine = ReasoningEngine(
            valid_plan, lambda *args: {"answer": "legacy candidate"},
            evaluator, candidate_count=1, max_attempts=1,
        )
        self.assertEqual(engine.solve("Legacy path")["status"], "accepted")

    def test_vacuous_proof_does_not_authorize_reasoning_acceptance(self):
        evaluator = create_formal_verification_evaluator(
            lambda *args: {"passed": True, "score": 1.0}
        )
        engine = ReasoningEngine(
            valid_plan,
            lambda *args: {
                "answer": "Q",
                "formal_claims": [{
                    "kind": "propositional_entailment",
                    "premises": ["P", "!P"],
                    "conclusion": "Q",
                }],
            },
            evaluator,
            candidate_count=1,
            max_attempts=1,
        )
        result = engine.solve("Check inconsistent premises")
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(
            result["evaluation"]["formal_verification"]["status"],
            "vacuously_proved",
        )


if __name__ == "__main__":
    unittest.main()
