"""Exhaustive finite-model cross-checks for nested quantified alpha-renaming."""

import unittest

from examples.evaluate_architect_taskbench import (
    _predicate_formula_key,
    _predicate_formula_value,
    _predicate_replace_term,
    _predicate_substitute,
    _predicate_generalize,
    _predicate_term_occurs,
    _verify_predicate_proof,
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


class EqualityReplacementQuantifierSemanticsTests(unittest.TestCase):
    def test_replacement_renames_repeated_conflicting_binders_and_preserves_meaning(self):
        source = {"forall": {"var": "y", "formula": {
            "implies": [
                {"atom": {"predicate": "R", "args": ["a", "y"]}},
                {"exists": {"var": "y", "formula": {
                    "and": [
                        {"atom": {"predicate": "R", "args": ["a", "y"]}},
                        {"not_equals": ["a", "y"]},
                    ]
                }}},
            ]
        }}}
        replaced = _predicate_replace_term(source, "a", "y")

        # Both the outer and shadowing inner y binders conflict with the
        # inserted free y and therefore must be renamed independently.
        outer = replaced["forall"]["var"]
        inner = replaced["forall"]["formula"]["implies"][1]["exists"]["var"]
        self.assertNotEqual(outer, "y")
        self.assertNotEqual(inner, "y")
        self.assertNotEqual(outer, inner)
        self.assertEqual(
            replaced["forall"]["formula"]["implies"][0]["atom"]["args"][0],
            "y",
        )
        self.assertEqual(
            replaced["forall"]["formula"]["implies"][1]["exists"]["formula"]["and"][1],
            {"not_equals": ["y", inner]},
        )

        domain = ["a", "b"]
        pairs = [(left, right) for left in domain for right in domain]
        for mask in range(1 << len(pairs)):
            relation = {
                pair for index, pair in enumerate(pairs)
                if mask & (1 << index)
            }
            interpretation = {"R": relation}
            original_value = _predicate_formula_value(
                source, {}, domain, {"a": "a", "y": "a"},
                interpretation, {"R": 2},
            )
            replaced_value = _predicate_formula_value(
                replaced, {}, domain, {"a": "a", "y": "a"},
                interpretation, {"R": 2},
            )
            self.assertEqual(
                original_value, replaced_value,
                msg=f"relation interpretation mask={mask}",
            )

    def test_replacement_does_not_rewrite_occurrences_bound_by_old_term(self):
        source = {"exists": {"var": "a", "formula": {
            "and": [
                {"atom": {"predicate": "R", "args": ["a", "b"]}},
                {"equals": ["a", "a"]},
            ]
        }}}
        self.assertEqual(_predicate_replace_term(source, "a", "b"), source)

    def test_replacement_covers_equality_terms_and_nested_connectives(self):
        source = {"forall": {"var": "z", "formula": {
            "not": {"or": [
                {"equals": ["a", "z"]},
                {"implies": [
                    {"not_equals": ["b", "a"]},
                    {"equals": ["a", "a"]},
                ]},
            ]}
        }}}
        expected = {"forall": {"var": "z", "formula": {
            "not": {"or": [
                {"equals": ["c", "z"]},
                {"implies": [
                    {"not_equals": ["b", "c"]},
                    {"equals": ["c", "c"]},
                ]},
            ]}
        }}}
        self.assertEqual(_predicate_replace_term(source, "a", "c"), expected)


class EqualityEliminationProofIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.equality = {"equals": ["a", "b"]}
        self.source = {"forall": {"var": "b", "formula": {
            "implies": [
                {"atom": {"predicate": "P", "args": ["a"]}},
                {"atom": {"predicate": "Q", "args": ["b"]}},
            ]
        }}}
        self.correct = {"forall": {"var": "_origin_alpha_0", "formula": {
            "implies": [
                {"atom": {"predicate": "P", "args": ["b"]}},
                {"atom": {"predicate": "Q", "args": ["_origin_alpha_0"]}},
            ]
        }}}
        self.expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a", "b"], "Q": ["a", "b"]},
            "premises": [self.equality, self.source],
            "conclusion": self.correct,
        }

    def proof_with_result(self, result):
        return {"steps": [
            {"id": "eq", "formula": self.equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "source", "formula": self.source, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "rewrite", "formula": result, "rule": "equality_elim",
             "from": ["eq", "source"]},
        ]}

    def test_equality_elimination_accepts_capture_avoiding_quantified_rewrite(self):
        passed, reason = _verify_predicate_proof(
            self.expected, self.proof_with_result(self.correct)
        )
        self.assertTrue(passed, reason)

    def test_equality_elimination_rejects_capture_of_inserted_free_term(self):
        captured = {"forall": {"var": "b", "formula": {
            "implies": [
                {"atom": {"predicate": "P", "args": ["b"]}},
                {"atom": {"predicate": "Q", "args": ["b"]}},
            ]
        }}}
        passed, reason = _verify_predicate_proof(
            self.expected, self.proof_with_result(captured)
        )
        self.assertFalse(passed)
        self.assertIn("invalid 'equality_elim' derivation", reason)

    def test_equality_elimination_does_not_rewrite_shadowed_source_variable(self):
        source = {"forall": {"var": "a", "formula": {
            "and": [
                {"atom": {"predicate": "P", "args": ["a"]}},
                {"atom": {"predicate": "Q", "args": ["b"]}},
            ]
        }}}
        expected_formula = source
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a", "b"], "Q": ["a", "b"]},
            "premises": [self.equality, source],
            "conclusion": expected_formula,
        }
        proof = {"steps": [
            {"id": "eq", "formula": self.equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "source", "formula": source, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "rewrite", "formula": expected_formula, "rule": "equality_elim",
             "from": ["eq", "source"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)


if __name__ == "__main__":
    unittest.main()


class BiconditionalLogicTests(unittest.TestCase):
    def setUp(self):
        self.p = {"atom": {"predicate": "P", "args": ["a"]}}
        self.q = {"atom": {"predicate": "Q", "args": ["a"]}}
        self.iff = {"iff": [self.p, self.q]}

    def test_iff_semantics_matches_boolean_equivalence_for_all_unary_interpretations(self):
        domain = ["a", "b"]
        for p_mask in range(4):
            for q_mask in range(4):
                predicates = {
                    "P": {domain[i] for i in range(2) if p_mask & (1 << i)},
                    "Q": {domain[i] for i in range(2) if q_mask & (1 << i)},
                }
                expected = ("a" in predicates["P"]) == ("a" in predicates["Q"])
                self.assertEqual(
                    _predicate_formula_value(self.iff, predicates, domain, {}),
                    expected,
                )

    def test_iff_is_alpha_normalized_and_keeps_quantifier_order(self):
        left = {"forall": {"var": "x", "formula": {
            "iff": [
                {"atom": {"predicate": "P", "args": ["x"]}},
                {"exists": {"var": "y", "formula": {
                    "atom": {"predicate": "R", "args": ["x", "y"]}
                }}},
            ]
        }}}
        renamed = {"forall": {"var": "u", "formula": {
            "iff": [
                {"atom": {"predicate": "P", "args": ["u"]}},
                {"exists": {"var": "v", "formula": {
                    "atom": {"predicate": "R", "args": ["u", "v"]}
                }}},
            ]
        }}}
        self.assertEqual(_predicate_formula_key(left), _predicate_formula_key(renamed))
        swapped = {"exists": {"var": "y", "formula": {
            "forall": {"var": "x", "formula": {
                "iff": [
                    {"atom": {"predicate": "P", "args": ["x"]}},
                    {"atom": {"predicate": "Q", "args": ["y"]}},
                ]
            }}
        }}}
        self.assertNotEqual(_predicate_formula_key(left), _predicate_formula_key(swapped))

    def test_quantifier_substitution_and_generalization_traverse_iff(self):
        quantified = {"forall": {"var": "x", "formula": {
            "iff": [
                {"atom": {"predicate": "P", "args": ["x"]}},
                {"equals": ["x", "a"]},
            ]
        }}}
        expected = {"iff": [
            {"atom": {"predicate": "P", "args": ["a"]}},
            {"equals": ["a", "a"]},
        ]}
        self.assertEqual(_predicate_substitute(quantified["forall"]["formula"], "x", "a"), expected)
        self.assertEqual(
            _predicate_generalize(expected, "a", "z"),
            {"iff": [
                {"atom": {"predicate": "P", "args": ["z"]}},
                {"equals": ["z", "z"]},
            ]},
        )

    def test_equality_replacement_and_free_occurrence_traverse_iff(self):
        source = {"iff": [
            {"atom": {"predicate": "P", "args": ["a"]}},
            {"not_equals": ["a", "b"]},
        ]}
        replaced = {"iff": [
            {"atom": {"predicate": "P", "args": ["b"]}},
            {"not_equals": ["b", "b"]},
        ]}
        self.assertEqual(_predicate_replace_term(source, "a", "b"), replaced)
        self.assertTrue(_predicate_term_occurs(source, "a"))
        self.assertFalse(_predicate_term_occurs(
            {"forall": {"var": "a", "formula": source}}, "a"
        ))

    def test_iff_intro_and_elim_verify_both_directions(self):
        p_to_q = {"implies": [self.p, self.q]}
        q_to_p = {"implies": [self.q, self.p]}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"]},
            "premises": [p_to_q, q_to_p, self.p],
            "conclusion": self.q,
        }
        proof = {"steps": [
            {"id": "pq", "formula": p_to_q, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "qp", "formula": q_to_p, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "iff", "formula": self.iff, "rule": "iff_intro", "from": ["pq", "qp"]},
            {"id": "p", "formula": self.p, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "q", "formula": self.q, "rule": "iff_elim", "from": ["iff", "p"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

        expected["premises"] = [p_to_q, q_to_p, self.q]
        reverse = {"steps": [
            {"id": "pq", "formula": p_to_q, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "qp", "formula": q_to_p, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "iff", "formula": self.iff, "rule": "iff_intro", "from": ["pq", "qp"]},
            {"id": "q", "formula": self.q, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "p", "formula": self.p, "rule": "iff_elim", "from": ["iff", "q"]},
        ]}
        expected["conclusion"] = self.p
        passed, reason = _verify_predicate_proof(expected, reverse)
        self.assertTrue(passed, reason)

    def test_iff_rules_reject_wrong_reverse_implication_and_unrelated_elimination(self):
        p_to_q = {"implies": [self.p, self.q]}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"]},
            "premises": [p_to_q, p_to_q],
            "conclusion": self.iff,
        }
        bad_intro = {"steps": [
            {"id": "pq1", "formula": p_to_q, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "pq2", "formula": p_to_q, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "bad", "formula": self.iff, "rule": "iff_intro", "from": ["pq1", "pq2"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, bad_intro)
        self.assertFalse(passed)
        self.assertIn("iff_intro", reason)

        unrelated = {"atom": {"predicate": "R", "args": ["a"]}}
        expected["premises"] = [self.iff, unrelated]
        expected["conclusion"] = self.q
        bad_elim = {"steps": [
            {"id": "iff", "formula": self.iff, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "r", "formula": unrelated, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "bad", "formula": self.q, "rule": "iff_elim", "from": ["iff", "r"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, bad_elim)
        self.assertFalse(passed)
        self.assertIn("iff_elim", reason)

    def test_malformed_iff_is_rejected_by_formula_semantics_and_key(self):
        malformed = {"iff": [self.p]}
        with self.assertRaises(ValueError):
            _predicate_formula_value(malformed, {"P": ["a"]}, ["a"], {})
        with self.assertRaises(ValueError):
            _predicate_formula_key(malformed)


    def test_quantified_iff_preserves_truth_across_all_two_element_unary_models(self):
        domain = ["a", "b"]
        formula = {"forall": {"var": "x", "formula": {
            "iff": [
                {"atom": {"predicate": "P", "args": ["x"]}},
                {"atom": {"predicate": "Q", "args": ["x"]}},
            ]
        }}}
        for p_mask in range(4):
            for q_mask in range(4):
                predicates = {
                    "P": {domain[i] for i in range(2) if p_mask & (1 << i)},
                    "Q": {domain[i] for i in range(2) if q_mask & (1 << i)},
                }
                expected = predicates["P"] == predicates["Q"]
                self.assertEqual(
                    _predicate_formula_value(formula, predicates, domain, {}),
                    expected,
                )
