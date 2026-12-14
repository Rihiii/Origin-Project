import unittest

from src.origin.first_order_horn import (
    FirstOrderHornProver,
    verify_first_order_horn_certificate,
)
from src.origin.truth_verification import TruthVerificationEngine


def atom(predicate, *terms):
    return {"predicate": predicate, "terms": list(terms)}


def var(name):
    return {"var": name}


def const(name):
    return {"const": name}


def clause(head, *body):
    return {"head": head, "body": list(body)}


class FirstOrderHornTests(unittest.TestCase):
    def setUp(self):
        self.prover = FirstOrderHornProver()

    def test_proves_ground_fact(self):
        result = self.prover.prove([clause(atom("Human", const("socrates")))],
                                   atom("Human", const("socrates")))
        self.assertEqual(result["status"], "proved")
        self.assertEqual(result["answers"], [{}])
        self.assertTrue(verify_first_order_horn_certificate(result))

    def test_multi_step_sld_resolution_and_variable_answer(self):
        clauses = [
            clause(atom("Parent", const("alice"), const("bob"))),
            clause(atom("Parent", const("bob"), const("carol"))),
            clause(atom("Grandparent", var("x"), var("z")),
                   atom("Parent", var("x"), var("y")),
                   atom("Parent", var("y"), var("z"))),
        ]
        result = self.prover.prove(clauses, atom("Grandparent", const("alice"), var("who")))
        self.assertEqual(result["status"], "proved")
        self.assertEqual(result["answers"], [{"who": const("carol")}])
        self.assertTrue(verify_first_order_horn_certificate(result))

    def test_unification_handles_nested_function_terms(self):
        clauses = [clause(atom("Wrapped", {"fun": "box", "args": [const("a")]}))]
        result = self.prover.prove(
            clauses, atom("Wrapped", {"fun": "box", "args": [var("item")]})
        )
        self.assertEqual(result["status"], "proved")
        self.assertEqual(result["answers"], [{"item": const("a")}])

    def test_occurs_check_rejects_infinite_term(self):
        result = self.prover.prove(
            [clause(atom("P", var("x"), {"fun": "f", "args": [var("x")]}))],
            atom("P", var("y"), var("y")),
        )
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "no_sld_refutation_found_within_fragment")

    def test_predicate_and_arity_mismatch_do_not_unify(self):
        result = self.prover.prove(
            [clause(atom("P", const("a")))], atom("Q", const("a"))
        )
        self.assertEqual(result["status"], "unknown")
        result = self.prover.prove(
            [clause(atom("P", const("a")))], atom("P", const("a"), const("b"))
        )
        self.assertEqual(result["status"], "unknown")

    def test_clause_variables_are_standardized_apart(self):
        clauses = [
            clause(atom("Edge", const("a"), const("b"))),
            clause(atom("Edge", const("b"), const("c"))),
            clause(atom("Reach", var("x"), var("z")),
                   atom("Edge", var("x"), var("y")),
                   atom("Edge", var("y"), var("z"))),
        ]
        result = self.prover.prove(clauses, atom("Reach", const("a"), var("end")))
        self.assertEqual(result["status"], "proved")
        self.assertEqual(result["answers"], [{"end": const("c")}])

    def test_fresh_variable_names_cannot_collide_with_query_variables(self):
        result = self.prover.prove(
            [clause(atom("P", var("x")))],
            atom("P", var("__origin_clause1_x")),
        )
        self.assertEqual(result["status"], "proved")
        self.assertNotEqual(
            result["answers"][0]["__origin_clause1_x"],
            var("__origin_clause1_x"),
        )

    def test_search_limit_never_becomes_a_proof(self):
        prover = FirstOrderHornProver(max_steps=1)
        clauses = [
            clause(atom("P", const("a"))),
            clause(atom("P", const("b"))),
        ]
        result = prover.prove(clauses, atom("P", const("b")))
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "search_limit_exceeded")

    def test_invalid_terms_are_unknown(self):
        result = self.prover.prove(
            [clause(atom("P", {"var": ""}))], atom("P", const("a"))
        )
        self.assertEqual(result["status"], "unknown")
        self.assertIn("term_symbol", result["reason"])

    def test_first_order_horn_is_available_through_formal_claim_dispatch(self):
        result = TruthVerificationEngine().verify_claim({
            "kind": "first_order_horn",
            "clauses": [clause(atom("Human", const("socrates")))],
            "query": atom("Human", const("socrates")),
        })
        self.assertEqual(result["status"], "proved")
        self.assertEqual(result["kind"], "first_order_horn")

    def test_certificate_tampering_is_rejected_even_after_resealing(self):
        result = self.prover.prove(
            [clause(atom("P", const("a")))], atom("P", const("a"))
        )
        forged = dict(result)
        forged["answers"] = [{"forged": const("yes")}]
        from src.origin.truth_verification import _seal
        forged = _seal({key: value for key, value in forged.items()
                        if key != "certificate_sha256"})
        self.assertFalse(verify_first_order_horn_certificate(forged))


if __name__ == "__main__":
    unittest.main()
