import unittest

from src.origin.finite_model_search import (
    FiniteModelSearchEngine,
    verify_finite_model_search_certificate,
)


class FiniteModelSearchTests(unittest.TestCase):
    def setUp(self):
        self.engine = FiniteModelSearchEngine()

    def test_finds_a_satisfying_model_and_returns_its_certificate(self):
        result = self.engine.find_model(
            "exists x. Human(x)",
            ["socrates"],
            predicate_arities={"Human": 1},
        )
        self.assertEqual(result["status"], "model_found")
        self.assertTrue(result["complete_enumeration"])
        self.assertEqual(result["models_examined"], 2)
        self.assertEqual(
            result["model"]["predicates"]["Human"]["tuples"],
            [["socrates"]],
        )
        self.assertEqual(
            result["model_certificate"]["status"],
            "verified_in_model",
        )
        self.assertTrue(verify_finite_model_search_certificate(result))

    def test_finds_a_countermodel_for_a_universal_implication(self):
        result = self.engine.find_countermodel(
            "forall x. Human(x) -> Mortal(x)",
            ["socrates"],
            predicate_arities={"Human": 1, "Mortal": 1},
        )
        self.assertEqual(result["status"], "countermodel_found")
        self.assertFalse(result["complete_enumeration"])
        self.assertEqual(result["models_examined"], 2)
        self.assertEqual(result["total_models"], 4)
        self.assertEqual(
            result["model"]["predicates"]["Human"]["tuples"],
            [["socrates"]],
        )
        self.assertEqual(
            result["model"]["predicates"]["Mortal"]["tuples"],
            [],
        )
        self.assertEqual(
            result["model_certificate"]["status"],
            "disproved_in_model",
        )

    def test_reports_no_model_only_after_complete_fixed_domain_enumeration(self):
        result = self.engine.find_model(
            "Human(socrates) and not Human(socrates)",
            ["socrates"],
            constants={"socrates": "socrates"},
            predicate_arities={"Human": 1},
        )
        self.assertEqual(result["status"], "no_model_for_given_domain")
        self.assertTrue(result["complete_enumeration"])
        self.assertEqual(result["models_examined"], 2)
        self.assertTrue(verify_finite_model_search_certificate(result))

    def test_reports_no_countermodel_without_claiming_global_validity(self):
        result = self.engine.find_countermodel(
            "Human(socrates) -> Human(socrates)",
            ["socrates"],
            constants={"socrates": "socrates"},
            predicate_arities={"Human": 1},
        )
        self.assertEqual(result["status"], "no_countermodel_for_given_domain")
        self.assertTrue(result["complete_enumeration"])
        self.assertEqual(result["models_examined"], 2)

    def test_exhaustion_of_model_budget_is_unknown_not_unsatisfiable(self):
        engine = FiniteModelSearchEngine(max_models=1)
        result = engine.find_model(
            "exists x. Human(x)",
            ["socrates"],
            predicate_arities={"Human": 1},
        )
        self.assertEqual(result["status"], "search_limit_exceeded")
        self.assertFalse(result["complete_enumeration"])
        self.assertEqual(result["models_examined"], 1)

    def test_total_evaluation_budget_bounds_work_across_many_models(self):
        engine = FiniteModelSearchEngine(
            max_domain_size=2,
            max_ground_atoms=4,
            max_models=16,
            max_total_evaluation_steps=32,
        )
        result = engine.find_model(
            "forall x. forall y. Related(x, y)",
            ["a", "b"],
            predicate_arities={"Related": 2},
        )
        self.assertEqual(result["status"], "search_limit_exceeded")
        self.assertEqual(result["reason"], "total_evaluation_budget_exhausted")
        self.assertLess(result["models_examined"], result["total_models"])
        self.assertGreaterEqual(result["total_evaluation_steps"], 32)
        self.assertTrue(verify_finite_model_search_certificate(result))

    def test_ground_atom_budget_is_checked_before_expansion(self):
        engine = FiniteModelSearchEngine(max_ground_atoms=8)
        result = engine.find_model(
            "forall x. exists y. Related(x, y)",
            ["a", "b", "c"],
            predicate_arities={"Related": 2},
        )
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "ground_atom_limit_exceeded")
        self.assertEqual(result["ground_atom_count"], 9)

    def test_predicate_signature_must_match_the_formula(self):
        result = self.engine.find_model(
            "Known(socrates)",
            ["socrates"],
            constants={"socrates": "socrates"},
            predicate_arities={},
        )
        self.assertEqual(result["status"], "unknown")
        self.assertIn("predicate_signature_mismatch", result["reason"])

    def test_predicate_signature_arity_must_match_formula_usage(self):
        result = self.engine.find_model(
            "Related(socrates, plato)",
            ["socrates", "plato"],
            constants={"socrates": "socrates", "plato": "plato"},
            predicate_arities={"Related": 1},
        )
        self.assertEqual(result["status"], "unknown")
        self.assertIn("predicate_signature_mismatch", result["reason"])

    def test_invalid_constants_are_not_used_as_domain_values(self):
        result = self.engine.find_model(
            "Known(socrates)",
            ["plato"],
            constants={"socrates": "socrates"},
            predicate_arities={"Known": 1},
        )
        self.assertEqual(result["status"], "unknown")
        self.assertIn("constant_outside_domain", result["reason"])

    def test_equality_only_formula_can_be_searched_without_predicates(self):
        result = self.engine.find_model(
            "forall x. x = x",
            ["a", "b"],
            predicate_arities={},
        )
        self.assertEqual(result["status"], "model_found")
        self.assertEqual(result["total_models"], 1)
        self.assertTrue(result["model_certificate"]["truth_value"])

    def test_domain_limit_is_enforced(self):
        engine = FiniteModelSearchEngine(max_domain_size=1)
        result = engine.find_model(
            "exists x. P(x)",
            ["a", "b"],
            predicate_arities={"P": 1},
        )
        self.assertEqual(result["status"], "unknown")
        self.assertIn("domain_size_limit_exceeded", result["reason"])

    def test_search_certificate_detects_model_tampering(self):
        result = self.engine.find_model(
            "exists x. P(x)",
            ["a"],
            predicate_arities={"P": 1},
        )
        changed = dict(result)
        changed["model"] = {
            "domain": ["a"],
            "constants": {},
            "predicates": {"P": {"arity": 1, "tuples": []}},
        }
        self.assertFalse(verify_finite_model_search_certificate(changed))

    def test_search_certificate_replays_an_exhaustive_no_model_result(self):
        result = self.engine.find_model(
            "P(a) and not P(a)",
            ["a"],
            constants={"a": "a"},
            predicate_arities={"P": 1},
        )
        self.assertEqual(result["status"], "no_model_for_given_domain")
        self.assertTrue(verify_finite_model_search_certificate(result))

    def test_invalid_search_limits_are_rejected(self):
        with self.assertRaises(ValueError):
            FiniteModelSearchEngine(max_ground_atoms=21)
        with self.assertRaises(ValueError):
            FiniteModelSearchEngine(max_models=0)


if __name__ == "__main__":
    unittest.main()
