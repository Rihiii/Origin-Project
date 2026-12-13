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


    def test_four_level_alternating_quantifiers_preserve_all_binary_relation_models(self):
        domain = ["a", "b"]
        tuples = [
            (x, y, z, w)
            for x in domain for y in domain
            for z in domain for w in domain
        ]
        source = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "forall": {"var": "z", "formula": {
                    "exists": {"var": "w", "formula": {
                        "atom": {"predicate": "S", "args": ["x", "y", "z", "w"]}
                    }}
                }}
            }}
        }}}
        renamed = {"forall": {"var": "p", "formula": {
            "exists": {"var": "q", "formula": {
                "forall": {"var": "r", "formula": {
                    "exists": {"var": "s", "formula": {
                        "atom": {"predicate": "S", "args": ["p", "q", "r", "s"]}
                    }}
                }}
            }}
        }}}
        self.assertEqual(_predicate_formula_key(source), _predicate_formula_key(renamed))

        # There are 2^16 interpretations of a four-place relation on a
        # two-element domain. Exhaust all of them, not a sampled subset.
        for mask in range(1 << len(tuples)):
            relation = {
                item for index, item in enumerate(tuples)
                if mask & (1 << index)
            }
            interpretation = {"S": relation}
            left = _predicate_formula_value(
                source, {}, domain, {}, interpretation, {"S": 4}
            )
            right = _predicate_formula_value(
                renamed, {}, domain, {}, interpretation, {"S": 4}
            )
            self.assertEqual(left, right, msg=f"relation interpretation mask={mask}")

    def test_four_level_shadowing_keeps_outer_and_inner_binders_distinct(self):
        source = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "forall": {"var": "x", "formula": {
                    "exists": {"var": "y", "formula": {
                        "atom": {
                            "predicate": "T",
                            "args": ["x", "y", "z"],
                        }
                    }}
                }}
            }}
        }}}
        renamed = {"forall": {"var": "a", "formula": {
            "exists": {"var": "b", "formula": {
                "forall": {"var": "c", "formula": {
                    "exists": {"var": "d", "formula": {
                        "atom": {
                            "predicate": "T",
                            "args": ["c", "d", "z"],
                        }
                    }}
                }}
            }}
        }}}
        self.assertEqual(_predicate_formula_key(source), _predicate_formula_key(renamed))

        # The free z must remain free and retain its literal identity.
        changed_free = {"forall": {"var": "a", "formula": {
            "exists": {"var": "b", "formula": {
                "forall": {"var": "c", "formula": {
                    "exists": {"var": "d", "formula": {
                        "atom": {
                            "predicate": "T",
                            "args": ["c", "d", "z2"],
                        }
                    }}
                }}
            }}
        }}}
        self.assertNotEqual(
            _predicate_formula_key(renamed),
            _predicate_formula_key(changed_free),
        )

    def test_four_level_quantifier_order_change_is_not_alpha_equivalence(self):
        alternating = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "forall": {"var": "z", "formula": {
                    "exists": {"var": "w", "formula": {
                        "atom": {"predicate": "S", "args": ["x", "y", "z", "w"]}
                    }}
                }}
            }}
        }}}
        swapped = {"exists": {"var": "y", "formula": {
            "forall": {"var": "x", "formula": {
                "forall": {"var": "z", "formula": {
                    "exists": {"var": "w", "formula": {
                        "atom": {"predicate": "S", "args": ["x", "y", "z", "w"]}
                    }}
                }}
            }}
        }}}
        self.assertNotEqual(
            _predicate_formula_key(alternating),
            _predicate_formula_key(swapped),
        )


    def test_four_level_quantifier_order_has_a_concrete_finite_countermodel(self):
        domain = ["a", "b"]
        original = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "forall": {"var": "z", "formula": {
                    "exists": {"var": "w", "formula": {
                        "atom": {"predicate": "S", "args": ["x", "y", "z", "w"]}
                    }}
                }}
            }}
        }}}
        reordered = {"exists": {"var": "y", "formula": {
            "forall": {"var": "x", "formula": {
                "forall": {"var": "z", "formula": {
                    "exists": {"var": "w", "formula": {
                        "atom": {"predicate": "S", "args": ["x", "y", "z", "w"]}
                    }}
                }}
            }}
        }}}
        relation = {
            (x, y, z, "a")
            for x in domain for y in domain for z in domain
            if x == y
        }
        interpretation = {"S": relation}
        self.assertTrue(_predicate_formula_value(
            original, {}, domain, {}, interpretation, {"S": 4}
        ))
        self.assertFalse(_predicate_formula_value(
            reordered, {}, domain, {}, interpretation, {"S": 4}
        ))


if __name__ == "__main__":
    unittest.main()
