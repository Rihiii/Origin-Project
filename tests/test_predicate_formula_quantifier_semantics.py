"""Exhaustive finite-model cross-checks for nested quantified alpha-renaming."""

import unittest

from examples.evaluate_architect_taskbench import (
    _predicate_formula_key,
    _predicate_formula_value,
)


class NestedTernaryAlphaSemanticsTests(unittest.TestCase):
    def test_three_level_quantifier_renaming_preserves_all_binary_domain_models(self):
        domain = ["a", "b"]
        triples = [
            (first, second, third)
            for first in domain
            for second in domain
            for third in domain
        ]
        source = {"forall": {"var": "x", "formula": {
            "implies": [
                {"atom": {"predicate": "P", "args": ["x"]}},
                {"exists": {"var": "y", "formula": {
                    "and": [
                        {"atom": {"predicate": "Q", "args": ["y"]}},
                        {"forall": {"var": "z", "formula": {
                            "atom": {
                                "predicate": "R",
                                "args": ["x", "y", "z"],
                            }
                        }}},
                    ]
                }}},
            ]
        }}}
        renamed = {"forall": {"var": "u", "formula": {
            "implies": [
                {"atom": {"predicate": "P", "args": ["u"]}},
                {"exists": {"var": "v", "formula": {
                    "and": [
                        {"atom": {"predicate": "Q", "args": ["v"]}},
                        {"forall": {"var": "w", "formula": {
                            "atom": {
                                "predicate": "R",
                                "args": ["u", "v", "w"],
                            }
                        }}},
                    ]
                }}},
            ]
        }}}

        self.assertEqual(_predicate_formula_key(source), _predicate_formula_key(renamed))

        # Exhaust all unary P/Q extensions (4 each) and all ternary R
        # extensions (256) over a two-individual domain: 4,096 models.
        for p_mask in range(4):
            predicates_p = {
                domain[index] for index in range(2)
                if p_mask & (1 << index)
            }
            for q_mask in range(4):
                predicates_q = {
                    domain[index] for index in range(2)
                    if q_mask & (1 << index)
                }
                for relation_mask in range(1 << len(triples)):
                    relation = {
                        triple for index, triple in enumerate(triples)
                        if relation_mask & (1 << index)
                    }
                    predicates = {"P": predicates_p, "Q": predicates_q}
                    relations = {"R": relation}
                    original_value = _predicate_formula_value(
                        source, predicates, domain, {}, relations, {"R": 3}
                    )
                    renamed_value = _predicate_formula_value(
                        renamed, predicates, domain, {}, relations, {"R": 3}
                    )
                    self.assertEqual(original_value, renamed_value)

    def test_quantifier_reordering_is_not_alpha_renaming_for_ternary_relation(self):
        forall_exists = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "atom": {"predicate": "R", "args": ["x", "y", "a"]}
            }}
        }}}
        exists_forall = {"exists": {"var": "y", "formula": {
            "forall": {"var": "x", "formula": {
                "atom": {"predicate": "R", "args": ["x", "y", "a"]}
            }}
        }}}
        self.assertNotEqual(
            _predicate_formula_key(forall_exists),
            _predicate_formula_key(exists_forall),
        )

        # The diagonal ternary relation witnesses the semantic distinction:
        # each x has a matching y, but no single y works for every x.
        domain = ["a", "b"]
        diagonal = {"R": {("a", "a", "a"), ("b", "b", "a")}}
        self.assertTrue(_predicate_formula_value(
            forall_exists, {}, domain, {}, diagonal, {"R": 3}
        ))
        self.assertFalse(_predicate_formula_value(
            exists_forall, {}, domain, {}, diagonal, {"R": 3}
        ))


if __name__ == "__main__":
    unittest.main()
