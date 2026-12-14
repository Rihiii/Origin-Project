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

    def test_equality_elimination_renames_repeated_shadowing_binders_in_proof_trace(self):
        equality = {"equals": ["a", "b"]}
        source = {"forall": {"var": "b", "formula": {
            "exists": {"var": "b", "formula": {
                "atom": {"predicate": "R", "args": ["a", "b"]}
            }}
        }}}
        rewritten = {"forall": {"var": "_origin_alpha_0", "formula": {
            "exists": {"var": "_origin_alpha_1", "formula": {
                "atom": {
                    "predicate": "R",
                    "args": ["b", "_origin_alpha_1"],
                }
            }}
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {},
            "relations": {"R": [["a", "a"], ["a", "b"], ["b", "a"], ["b", "b"]]},
            "relation_arities": {"R": 2},
            "premises": [equality, source],
            "conclusion": rewritten,
        }
        proof = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "source", "formula": source, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "rewrite", "formula": rewritten, "rule": "equality_elim",
             "from": ["eq", "source"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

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



class PredicateTripleNestedQuantifierFiniteModelTests(unittest.TestCase):
    @staticmethod
    def _relation(first, second, third):
        return {"atom": {"predicate": "R", "args": [first, second, third]}}

    def test_three_level_quantifier_negation_dualities_for_all_ternary_relations(self):
        domain = ["a", "b"]
        triples = [
            (first, second, third)
            for first in domain
            for second in domain
            for third in domain
        ]
        forall_exists_forall = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "forall": {"var": "z", "formula": self._relation("x", "y", "z")}
            }}
        }}}
        exists_forall_exists_not = {"exists": {"var": "x", "formula": {
            "forall": {"var": "y", "formula": {
                "exists": {"var": "z", "formula": {
                    "not": self._relation("x", "y", "z")
                }}
            }}
        }}}
        exists_forall_exists = {"exists": {"var": "x", "formula": {
            "forall": {"var": "y", "formula": {
                "exists": {"var": "z", "formula": self._relation("x", "y", "z")}
            }}
        }}}
        forall_exists_forall_not = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "forall": {"var": "z", "formula": {
                    "not": self._relation("x", "y", "z")
                }}
            }}
        }}}
        dualities = [
            {"iff": [forall_exists_forall,
                     {"not": exists_forall_exists_not}]},
            {"iff": [exists_forall_exists,
                     {"not": forall_exists_forall_not}]},
        ]

        checked_models = 0
        for mask in range(1 << len(triples)):
            extension = {
                triples[index] for index in range(len(triples))
                if mask & (1 << index)
            }
            relations = {"R": extension}
            for formula in dualities:
                self.assertTrue(
                    _predicate_formula_value(
                        formula, {}, domain, {}, relations, {"R": 3}
                    ),
                    msg=f"ternary relation mask={mask}, extension={extension}",
                )
            checked_models += 1
        self.assertEqual(checked_models, 256)

    def test_quantifier_order_change_has_a_three_level_countermodel(self):
        domain = ["a", "b"]
        triples = {
            (first, second, third)
            for first in domain
            for second in domain
            for third in domain
            if first == second
        }
        local_witnesses = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "forall": {"var": "z", "formula": self._relation("x", "y", "z")}
            }}
        }}}
        common_witness = {"exists": {"var": "y", "formula": {
            "forall": {"var": "x", "formula": {
                "forall": {"var": "z", "formula": self._relation("x", "y", "z")}
            }}
        }}}
        relations = {"R": triples}
        self.assertTrue(
            _predicate_formula_value(
                local_witnesses, {}, domain, {}, relations, {"R": 3}
            )
        )
        self.assertFalse(
            _predicate_formula_value(
                common_witness, {}, domain, {}, relations, {"R": 3}
            )
        )



class PredicateTripleQuantifierProofTraceTests(unittest.TestCase):
    def test_universal_elimination_preserves_nested_existential_and_universal_scope(self):
        atom = {"atom": {"predicate": "R", "args": ["x", "y", "z"]}}
        premise = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "forall": {"var": "z", "formula": atom}
            }}
        }}}
        conclusion = {"exists": {"var": "y", "formula": {
            "forall": {"var": "z", "formula": {
                "atom": {"predicate": "R", "args": ["a", "y", "z"]}
            }}
        }}}
        # A single common witness y=a makes the premise true for every x,z.
        relation = [
            [first, "a", third]
            for first in ("a", "b")
            for third in ("a", "b")
        ]
        expected = {
            "domain": ["a", "b"],
            "predicates": {},
            "relations": {"R": relation},
            "relation_arities": {"R": 3},
            "premises": [premise],
            "conclusion": conclusion,
        }
        proof = {"steps": [
            {"id": "premise-nested", "formula": premise, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "instantiate-x-a", "formula": conclusion,
             "rule": "forall_elim", "individual": "a",
             "from": ["premise-nested"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)



class PredicateGeneralizationBoundIndividualRegressionTests(unittest.TestCase):
    def test_generalization_does_not_rewrite_individuals_bound_by_same_named_quantifier(self):
        source = {"and": [
            {"forall": {"var": "a", "formula": {
                "atom": {"predicate": "R", "args": ["a", "a"]}
            }}},
            {"atom": {"predicate": "R", "args": ["a", "b"]}},
        ]}
        expected = {"and": [
            {"forall": {"var": "_origin_alpha_0", "formula": {
                "atom": {"predicate": "R", "args": ["_origin_alpha_0", "_origin_alpha_0"]}
            }}},
            {"atom": {"predicate": "R", "args": ["x", "b"]}},
        ]}
        self.assertEqual(_predicate_generalize(source, "a", "x"), expected)

    def test_generalization_preserves_truth_for_all_binary_models_and_eigenvalues(self):
        domain = ["a", "b"]
        source = {"and": [
            {"forall": {"var": "a", "formula": {
                "atom": {"predicate": "R", "args": ["a", "a"]}
            }}},
            {"atom": {"predicate": "R", "args": ["a", "b"]}},
        ]}
        generalized = _predicate_generalize(source, "a", "x")
        for mask in range(1 << 4):
            relation = {
                (domain[i], domain[j])
                for i in range(2) for j in range(2)
                if mask & (1 << (i * 2 + j))
            }
            for eigenvalue in domain:
                before = _predicate_formula_value(
                    source, {}, domain, {"a": eigenvalue, "b": "a"},
                    {"R": relation}, {"R": 2}
                )
                after = _predicate_formula_value(
                    generalized, {}, domain, {"x": eigenvalue, "b": "a"},
                    {"R": relation}, {"R": 2}
                )
                self.assertEqual(
                    before, after,
                    msg=f"mask={mask}, eigenvalue={eigenvalue}"
                )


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


class BiconditionalExistentialScopeIntegrationTests(unittest.TestCase):
    def _problem(self):
        atom = lambda name, term: {"atom": {"predicate": name, "args": [term]}}
        p_x, q_x = atom("P", "x"), atom("Q", "x")
        exists_p = {"exists": {"var": "x", "formula": p_x}}
        p_to_q = {"forall": {"var": "x", "formula": {"implies": [p_x, q_x]}}}
        q_to_p = {"forall": {"var": "x", "formula": {"implies": [q_x, p_x]}}}
        exists_iff = {"exists": {"var": "x", "formula": {
            "iff": [p_x, q_x]
        }}}
        return atom, exists_p, p_to_q, q_to_p, exists_iff

    def test_iff_intro_elim_and_exists_intro_discharge_one_witness(self):
        atom, exists_p, p_to_q, q_to_p, exists_iff = self._problem()
        p_w, q_w = atom("P", "w"), atom("Q", "w")
        iff_w = {"iff": [p_w, q_w]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["a"]},
            "premises": [exists_p, p_to_q, q_to_p],
            "conclusion": exists_iff,
        }
        steps = [
            {"id": "prem-exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "prem-pq", "formula": p_to_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "prem-qp", "formula": q_to_p, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "open-w", "formula": p_w, "rule": "exists_assumption",
             "witness": "w", "scope": "w-scope", "from": ["prem-exists-p"]},
            {"id": "pq-w", "formula": {"implies": [p_w, q_w]},
             "rule": "forall_elim", "individual": "w", "from": ["prem-pq"]},
            {"id": "qp-w", "formula": {"implies": [q_w, p_w]},
             "rule": "forall_elim", "individual": "w", "from": ["prem-qp"]},
            {"id": "iff-w", "formula": iff_w, "rule": "iff_intro",
             "from": ["pq-w", "qp-w"]},
            {"id": "q-from-iff", "formula": q_w, "rule": "iff_elim",
             "from": ["iff-w", "open-w"]},
            {"id": "package-exists-iff", "formula": exists_iff,
             "rule": "exists_intro", "individual": "w", "from": ["iff-w"]},
            {"id": "close-w", "formula": exists_iff, "rule": "exists_elim",
             "discharge": "w-scope",
             "from": ["prem-exists-p", "package-exists-iff"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_exists_elim_rejects_biconditional_that_leaks_witness(self):
        atom, exists_p, p_to_q, q_to_p, exists_iff = self._problem()
        p_w, q_w = atom("P", "w"), atom("Q", "w")
        iff_w = {"iff": [p_w, q_w]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["a"]},
            "premises": [exists_p, p_to_q, q_to_p],
            "conclusion": exists_iff,
        }
        steps = [
            {"id": "prem-exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "prem-pq", "formula": p_to_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "prem-qp", "formula": q_to_p, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "open-w", "formula": p_w, "rule": "exists_assumption",
             "witness": "w", "scope": "w-scope", "from": ["prem-exists-p"]},
            {"id": "pq-w", "formula": {"implies": [p_w, q_w]},
             "rule": "forall_elim", "individual": "w", "from": ["prem-pq"]},
            {"id": "qp-w", "formula": {"implies": [q_w, p_w]},
             "rule": "forall_elim", "individual": "w", "from": ["prem-qp"]},
            {"id": "iff-w", "formula": iff_w, "rule": "iff_intro",
             "from": ["pq-w", "qp-w"]},
            {"id": "leak-w", "formula": iff_w, "rule": "exists_elim",
             "discharge": "w-scope", "from": ["prem-exists-p", "iff-w"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("invalid 'exists_elim' derivation", reason)

    def test_biconditional_line_cannot_be_reused_after_witness_scope_closes(self):
        atom = lambda name, term: {"atom": {"predicate": name, "args": [term]}}
        p_w, t_a, u_a = atom("P", "w"), atom("T", "a"), atom("U", "a")
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        p_to_tu = {"forall": {"var": "x", "formula": {"implies": [
            atom("P", "x"), {"implies": [t_a, u_a]}
        ]}}}
        p_to_ut = {"forall": {"var": "x", "formula": {"implies": [
            atom("P", "x"), {"implies": [u_a, t_a]}
        ]}}}
        iff_a = {"iff": [t_a, u_a]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "T": ["a"], "U": ["a"]},
            "premises": [exists_p, p_to_tu, p_to_ut, t_a],
            "conclusion": iff_a,
        }
        steps = [
            {"id": "prem-exists", "formula": exists_p, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "prem-tu", "formula": p_to_tu, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "prem-ut", "formula": p_to_ut, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "prem-t", "formula": t_a, "rule": "premise", "premise_index": 3, "from": []},
            {"id": "open-w", "formula": p_w, "rule": "exists_assumption",
             "witness": "w", "scope": "w-scope", "from": ["prem-exists"]},
            {"id": "instantiate-tu", "formula": {"implies": [p_w, {"implies": [t_a, u_a]}]},
             "rule": "forall_elim", "individual": "w", "from": ["prem-tu"]},
            {"id": "instantiate-ut", "formula": {"implies": [p_w, {"implies": [u_a, t_a]}]},
             "rule": "forall_elim", "individual": "w", "from": ["prem-ut"]},
            {"id": "derive-tu", "formula": {"implies": [t_a, u_a]},
             "rule": "modus_ponens", "from": ["instantiate-tu", "open-w"]},
            {"id": "derive-ut", "formula": {"implies": [u_a, t_a]},
             "rule": "modus_ponens", "from": ["instantiate-ut", "open-w"]},
            {"id": "iff-a-under-w", "formula": iff_a, "rule": "iff_intro",
             "from": ["derive-tu", "derive-ut"]},
            {"id": "close-w", "formula": iff_a, "rule": "exists_elim",
             "discharge": "w-scope", "from": ["prem-exists", "iff-a-under-w"]},
            {"id": "reuse-closed-iff", "formula": u_a, "rule": "iff_elim",
             "from": ["iff-a-under-w", "prem-t"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)

    def test_nested_witnesses_keep_biconditional_dependencies_separate(self):
        atom = lambda name, term: {"atom": {"predicate": name, "args": [term]}}
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "y", "formula": atom("Q", "y")}}
        p_w, q_v = atom("P", "w"), atom("Q", "v")
        r_w, s_v = atom("R", "w"), atom("S", "v")
        left_iff, right_iff = {"iff": [p_w, r_w]}, {"iff": [q_v, s_v]}
        exists_left = {"exists": {"var": "x", "formula": {
            "iff": [atom("P", "x"), atom("R", "x")]
        }}}
        exists_right = {"exists": {"var": "y", "formula": {
            "iff": [atom("Q", "y"), atom("S", "y")]
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "R": ["a"], "Q": ["b"], "S": ["b"]},
            "premises": [exists_p, exists_q,
                {"forall": {"var": "x", "formula": {"implies": [atom("P", "x"), atom("R", "x")]}}},
                {"forall": {"var": "x", "formula": {"implies": [atom("R", "x"), atom("P", "x")]}}},
                {"forall": {"var": "y", "formula": {"implies": [atom("Q", "y"), atom("S", "y")]}}},
                {"forall": {"var": "y", "formula": {"implies": [atom("S", "y"), atom("Q", "y")]}}},
            ],
            "conclusion": {"and": [exists_left, exists_right]},
        }
        steps = [
            {"id": "ep", "formula": exists_p, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "eq", "formula": exists_q, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "pr", "formula": expected["premises"][2], "rule": "premise", "premise_index": 2, "from": []},
            {"id": "rp", "formula": expected["premises"][3], "rule": "premise", "premise_index": 3, "from": []},
            {"id": "qs", "formula": expected["premises"][4], "rule": "premise", "premise_index": 4, "from": []},
            {"id": "sq", "formula": expected["premises"][5], "rule": "premise", "premise_index": 5, "from": []},
            {"id": "open-w", "formula": p_w, "rule": "exists_assumption", "witness": "w", "scope": "w-scope", "from": ["ep"]},
            {"id": "open-v", "formula": q_v, "rule": "exists_assumption", "witness": "v", "scope": "v-scope", "from": ["eq"]},
            {"id": "pr-w", "formula": {"implies": [p_w, r_w]}, "rule": "forall_elim", "individual": "w", "from": ["pr"]},
            {"id": "rp-w", "formula": {"implies": [r_w, p_w]}, "rule": "forall_elim", "individual": "w", "from": ["rp"]},
            {"id": "iff-w", "formula": left_iff, "rule": "iff_intro", "from": ["pr-w", "rp-w"]},
            {"id": "qs-v", "formula": {"implies": [q_v, s_v]}, "rule": "forall_elim", "individual": "v", "from": ["qs"]},
            {"id": "sq-v", "formula": {"implies": [s_v, q_v]}, "rule": "forall_elim", "individual": "v", "from": ["sq"]},
            {"id": "iff-v", "formula": right_iff, "rule": "iff_intro", "from": ["qs-v", "sq-v"]},
            {"id": "package-right", "formula": exists_right, "rule": "exists_intro", "individual": "v", "from": ["iff-v"]},
            {"id": "close-v", "formula": exists_right, "rule": "exists_elim", "discharge": "v-scope", "from": ["eq", "package-right"]},
            # The earlier w-dependent derivations were made inside v's child scope.
            # Re-derive the left equivalence after v closes, while w remains active.
            {"id": "pr-w-after-v", "formula": {"implies": [p_w, r_w]}, "rule": "forall_elim", "individual": "w", "from": ["pr"]},
            {"id": "rp-w-after-v", "formula": {"implies": [r_w, p_w]}, "rule": "forall_elim", "individual": "w", "from": ["rp"]},
            {"id": "iff-w-after-v", "formula": left_iff, "rule": "iff_intro", "from": ["pr-w-after-v", "rp-w-after-v"]},
            {"id": "package-left", "formula": exists_left, "rule": "exists_intro", "individual": "w", "from": ["iff-w-after-v"]},
            {"id": "combine-under-w", "formula": {"and": [exists_left, exists_right]}, "rule": "and_intro", "from": ["package-left", "close-v"]},
            {"id": "close-w", "formula": {"and": [exists_left, exists_right]}, "rule": "exists_elim", "discharge": "w-scope", "from": ["ep", "combine-under-w"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        wrong_order = [dict(step) for step in steps]
        wrong_order[15] = dict(
            wrong_order[15], discharge="w-scope",
            **{"from": ["ep", "iff-w"]}
        )
        passed, reason = _verify_predicate_proof(expected, {"steps": wrong_order})
        self.assertFalse(passed, "outer witness was discharged before inner witness")
        self.assertIn("invalid 'exists_elim' derivation", reason)



class BiconditionalEqualityProofIntegrationTests(unittest.TestCase):
    def _atom(self, predicate, term):
        return {"atom": {"predicate": predicate, "args": [term]}}

    def _fixture(self):
        equality = {"equals": ["a", "b"]}
        source = {"forall": {"var": "b", "formula": {
            "iff": [self._atom("P", "a"), self._atom("Q", "b")]
        }}}
        rewritten = {"forall": {"var": "_origin_alpha_0", "formula": {
            "iff": [
                self._atom("P", "b"),
                self._atom("Q", "_origin_alpha_0"),
            ]
        }}}
        p_b = self._atom("P", "b")
        q_a = self._atom("Q", "a")
        return equality, source, rewritten, p_b, q_a

    def test_equality_rewrite_inside_quantified_iff_then_eliminate(self):
        equality, source, rewritten, p_b, q_a = self._fixture()
        instantiated = {"iff": [p_b, self._atom("Q", "a")]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["b"], "Q": ["a"]},
            "premises": [equality, source, p_b],
            "conclusion": q_a,
        }
        proof = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "source", "formula": source, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "pb", "formula": p_b, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "rewrite", "formula": rewritten, "rule": "equality_elim", "from": ["eq", "source"]},
            {"id": "instantiate", "formula": instantiated, "rule": "forall_elim",
             "individual": "a", "from": ["rewrite"]},
            {"id": "derive", "formula": q_a, "rule": "iff_elim", "from": ["instantiate", "pb"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_equality_rewrite_inside_quantified_iff_rejects_variable_capture(self):
        equality, source, rewritten, p_b, q_a = self._fixture()
        captured = {"forall": {"var": "b", "formula": {
            "iff": [self._atom("P", "b"), self._atom("Q", "b")]
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a", "b"], "Q": ["a", "b"]},
            "premises": [equality, source],
            "conclusion": captured,
        }
        proof = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "source", "formula": source, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "captured", "formula": captured, "rule": "equality_elim", "from": ["eq", "source"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'equality_elim' derivation", reason)

    def test_reversed_equality_direction_rewrites_iff_without_changing_bound_term(self):
        equality = {"equals": ["b", "a"]}
        source = {"forall": {"var": "a", "formula": {
            "iff": [self._atom("P", "b"), self._atom("Q", "a")]
        }}}
        expected_result = {"forall": {"var": "_origin_alpha_0", "formula": {
            "iff": [
                self._atom("P", "a"),
                self._atom("Q", "_origin_alpha_0"),
            ]
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["a"]},
            "premises": [equality, source],
            "conclusion": expected_result,
        }
        proof = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "source", "formula": source, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "rewrite", "formula": expected_result, "rule": "equality_elim", "from": ["eq", "source"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)


class AlphaEquivalentBiconditionalProofIntegrationTests(unittest.TestCase):
    def test_iff_elimination_accepts_alpha_equivalent_quantified_sides(self):
        atom = lambda name, term: {"atom": {"predicate": name, "args": [term]}}
        left = {"forall": {"var": "x", "formula": atom("P", "x")}}
        left_renamed = {"forall": {"var": "z", "formula": atom("P", "z")}}
        right = {"exists": {"var": "y", "formula": atom("Q", "y")}}
        right_renamed = {"exists": {"var": "w", "formula": atom("Q", "w")}}
        equivalence = {"iff": [left, right]}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"]},
            "premises": [equivalence, left_renamed],
            "conclusion": right_renamed,
        }
        proof = {"steps": [
            {"id": "equivalence", "formula": equivalence, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "source", "formula": left_renamed, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "result", "formula": right_renamed, "rule": "iff_elim",
             "from": ["equivalence", "source"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_iff_elimination_rejects_quantifier_reordered_source(self):
        relation = lambda x, y: {
            "atom": {"predicate": "R", "args": [x, y]}
        }
        forall_exists = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": relation("x", "y")}
        }}}
        exists_forall = {"exists": {"var": "y", "formula": {
            "forall": {"var": "x", "formula": relation("x", "y")}
        }}}
        target = {"atom": {"predicate": "T", "args": ["a"]}}
        equivalence = {"iff": [forall_exists, target]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"T": ["a"]},
            "relations": {"R": [["a", "a"], ["a", "b"], ["b", "a"], ["b", "b"]]},
            "relation_arities": {"R": 2},
            "premises": [equivalence, exists_forall],
            "conclusion": target,
        }
        proof = {"steps": [
            {"id": "equivalence", "formula": equivalence, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "wrong-source", "formula": exists_forall, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "invalid-result", "formula": target, "rule": "iff_elim",
             "from": ["equivalence", "wrong-source"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'iff_elim' derivation", reason)


class BiconditionalDisjunctionProofCompositionTests(unittest.TestCase):
    def _fixture(self):
        atom = lambda name: {"atom": {"predicate": name, "args": ["a"]}}
        p, q, result = atom("P"), atom("Q"), atom("R")
        disjunction = {"or": [p, q]}
        p_iff_r, q_iff_r = {"iff": [p, result]}, {"iff": [q, result]}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"], "R": ["a"]},
            "premises": [disjunction, p_iff_r, q_iff_r],
            "conclusion": result,
        }
        proof = {"steps": [
            {"id": "cases", "formula": disjunction, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "p-iff-r", "formula": p_iff_r, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "q-iff-r", "formula": q_iff_r, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "assume-p", "formula": p, "rule": "assumption",
             "scope": "p-case", "from": []},
            {"id": "derive-r-p", "formula": result, "rule": "iff_elim",
             "from": ["p-iff-r", "assume-p"]},
            {"id": "p-branch", "formula": {"implies": [p, result]},
             "rule": "implication_intro", "discharge": "p-case",
             "from": ["assume-p", "derive-r-p"]},
            {"id": "assume-q", "formula": q, "rule": "assumption",
             "scope": "q-case", "from": []},
            {"id": "derive-r-q", "formula": result, "rule": "iff_elim",
             "from": ["q-iff-r", "assume-q"]},
            {"id": "q-branch", "formula": {"implies": [q, result]},
             "rule": "implication_intro", "discharge": "q-case",
             "from": ["assume-q", "derive-r-q"]},
            {"id": "merge", "formula": result, "rule": "or_elim",
             "from": ["cases", "p-branch", "q-branch"]},
        ]}
        return expected, proof

    def test_disjunction_elimination_composes_two_biconditional_directions(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_disjunction_elimination_rejects_wrong_biconditional_in_second_branch(self):
        expected, proof = self._fixture()
        proof["steps"][7] = dict(
            proof["steps"][7], **{"from": ["p-iff-r", "assume-q"]}
        )
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'iff_elim' derivation", reason)

    def test_disjunction_elimination_rejects_branch_conclusion_leakage(self):
        expected, proof = self._fixture()
        proof["steps"][9] = dict(
            proof["steps"][9], **{"from": ["cases", "p-branch", "derive-r-q"]}
        )
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)


class NestedExistentialBiconditionalCaseCompositionTests(unittest.TestCase):
    def _proof_fixture(self):
        atom = lambda predicate, term: {"atom": {"predicate": predicate, "args": [term]}}
        p_w, q_w = atom("P", "inner_w"), atom("Q", "inner_w")
        result = atom("R", "a")
        disjunction_w = {"or": [p_w, q_w]}
        outer_exists = {"exists": {"var": "u", "formula": atom("T", "u")}}
        inner_exists = {"exists": {"var": "x", "formula": {
            "or": [atom("P", "x"), atom("Q", "x")]
        }}}
        p_iff_r = {"forall": {"var": "x", "formula": {"iff": [
            atom("P", "x"), result
        ]}}}
        q_iff_r = {"forall": {"var": "x", "formula": {"iff": [
            atom("Q", "x"), result
        ]}}}
        expected = {
            "domain": ["a"],
            "predicates": {"T": ["a"], "P": ["a"], "Q": [], "R": ["a"]},
            "premises": [outer_exists, inner_exists, p_iff_r, q_iff_r],
            "conclusion": result,
        }
        proof = {"steps": [
            {"id": "outer-premise", "formula": outer_exists, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "inner-premise", "formula": inner_exists, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "p-universal", "formula": p_iff_r, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "q-universal", "formula": q_iff_r, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "open-outer", "formula": atom("T", "outer_w"),
             "rule": "exists_assumption", "witness": "outer_w",
             "scope": "outer-scope", "from": ["outer-premise"]},
            {"id": "open-inner", "formula": disjunction_w,
             "rule": "exists_assumption", "witness": "inner_w",
             "scope": "inner-scope", "from": ["inner-premise"]},
            {"id": "p-inst", "formula": {"iff": [p_w, result]},
             "rule": "forall_elim", "individual": "inner_w", "from": ["p-universal"]},
            {"id": "q-inst", "formula": {"iff": [q_w, result]},
             "rule": "forall_elim", "individual": "inner_w", "from": ["q-universal"]},
            {"id": "assume-p", "formula": p_w, "rule": "assumption",
             "scope": "p-branch", "from": []},
            {"id": "derive-r-p", "formula": result, "rule": "iff_elim",
             "from": ["p-inst", "assume-p"]},
            {"id": "close-p", "formula": {"implies": [p_w, result]},
             "rule": "implication_intro", "discharge": "p-branch",
             "from": ["assume-p", "derive-r-p"]},
            {"id": "assume-q", "formula": q_w, "rule": "assumption",
             "scope": "q-branch", "from": []},
            {"id": "derive-r-q", "formula": result, "rule": "iff_elim",
             "from": ["q-inst", "assume-q"]},
            {"id": "close-q", "formula": {"implies": [q_w, result]},
             "rule": "implication_intro", "discharge": "q-branch",
             "from": ["assume-q", "derive-r-q"]},
            {"id": "merge", "formula": result, "rule": "or_elim",
             "from": ["open-inner", "close-p", "close-q"]},
            {"id": "close-inner", "formula": result, "rule": "exists_elim",
             "discharge": "inner-scope", "from": ["inner-premise", "merge"]},
            {"id": "close-outer", "formula": result, "rule": "exists_elim",
             "discharge": "outer-scope", "from": ["outer-premise", "close-inner"]},
        ]}
        return expected, proof

    def test_nested_existentials_recombine_biconditional_case_branches(self):
        expected, proof = self._proof_fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_nested_existential_case_proof_rejects_inner_witness_leak(self):
        expected, proof = self._proof_fixture()
        proof["steps"][-2] = dict(
            proof["steps"][-2],
            **{"formula": {"atom": {"predicate": "R", "args": ["inner_w"]}}}
        )
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'exists_elim' derivation", reason)

    def test_nested_existential_case_proof_requires_inner_scope_to_close_first(self):
        expected, proof = self._proof_fixture()
        premature = {"steps": [dict(step) for step in proof["steps"][:-1]]}
        premature["steps"][-1] = {
            "id": "close-outer-first", "formula": expected["conclusion"],
            "rule": "exists_elim", "discharge": "outer-scope",
            "from": ["outer-premise", "merge"],
        }
        passed, reason = _verify_predicate_proof(expected, premature)
        self.assertFalse(passed)
        self.assertIn("invalid 'exists_elim' derivation", reason)


class AlphaEquivalentNestedExistentialCaseMergeTests(unittest.TestCase):
    def _alpha_fixture(self):
        expected, proof = NestedExistentialBiconditionalCaseCompositionTests()._proof_fixture()
        old_result = {"atom": {"predicate": "R", "args": ["a"]}}
        new_result = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "S", "args": ["a"]}
        }}}

        def replace(node):
            if node == old_result:
                return new_result
            if isinstance(node, dict):
                return {key: replace(value) for key, value in node.items()}
            if isinstance(node, list):
                return [replace(value) for value in node]
            return node

        expected = replace(expected)
        expected["domain"] = ["a", "b"]
        expected["predicates"]["S"] = ["a"]
        proof = replace(proof)
        return expected, proof, new_result

    def test_nested_existential_or_merge_accepts_alpha_equivalent_branch_result(self):
        expected, proof, result = self._alpha_fixture()
        alpha_result = {"forall": {"var": "y", "formula": {
            "atom": {"predicate": "S", "args": ["a"]}
        }}}
        proof["steps"][12]["formula"] = alpha_result
        proof["steps"][13]["formula"] = {
            "implies": [proof["steps"][11]["formula"], alpha_result]
        }
        proof["steps"][14]["formula"] = result
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_nested_existential_or_merge_rejects_non_alpha_equivalent_branch_result(self):
        expected, proof, _ = self._alpha_fixture()
        wrong_result = {"exists": {"var": "y", "formula": {
            "atom": {"predicate": "S", "args": ["y"]}
        }}}
        proof["steps"][12]["formula"] = wrong_result
        proof["steps"][13]["formula"] = {
            "implies": [proof["steps"][11]["formula"], wrong_result]
        }
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)


    def test_nested_existential_or_merge_preserves_free_term_under_alpha_renaming(self):
        expected, proof, result = self._alpha_fixture()
        renamed = {"forall": {"var": "y", "formula": {
            "atom": {"predicate": "S", "args": ["a"]}
        }}}
        proof["steps"][12]["formula"] = renamed
        proof["steps"][13]["formula"] = {
            "implies": [proof["steps"][11]["formula"], renamed]
        }
        proof["steps"][14]["formula"] = result
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_nested_existential_or_merge_rejects_changed_free_term(self):
        expected, proof, _ = self._alpha_fixture()
        changed_free = {"forall": {"var": "y", "formula": {
            "atom": {"predicate": "S", "args": ["b"]}
        }}}
        proof["steps"][12]["formula"] = changed_free
        proof["steps"][13]["formula"] = {
            "implies": [proof["steps"][11]["formula"], changed_free]
        }
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)



class NestedExistentialThreeWayDisjunctionCompositionTests(unittest.TestCase):
    def _fixture(self):
        atom = lambda predicate, term: {
            "atom": {"predicate": predicate, "args": [term]}
        }
        p_w, q_w, u_w = (
            atom("P", "inner_w"),
            atom("Q", "inner_w"),
            atom("U", "inner_w"),
        )
        result = atom("R", "a")
        left_disjunction = {"or": [p_w, q_w]}
        full_disjunction = {"or": [left_disjunction, u_w]}
        outer_exists = {"exists": {"var": "t", "formula": atom("T", "t")}}
        inner_exists = {"exists": {"var": "x", "formula": {
            "or": [
                {"or": [atom("P", "x"), atom("Q", "x")]},
                atom("U", "x"),
            ]
        }}}
        universal_iffs = [
            {"forall": {"var": "x", "formula": {"iff": [atom(name, "x"), result]}}}
            for name in ("P", "Q", "U")
        ]
        expected = {
            "domain": ["a"],
            "predicates": {
                "T": ["a"], "P": ["a"], "Q": [], "U": ["a"], "R": ["a"]
            },
            "premises": [outer_exists, inner_exists, *universal_iffs],
            "conclusion": result,
        }
        proof = {"steps": [
            {"id": "outer-premise", "formula": outer_exists, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "inner-premise", "formula": inner_exists, "rule": "premise",
             "premise_index": 1, "from": []},
            *[
                {"id": f"{name.lower()}-universal", "formula": formula,
                 "rule": "premise", "premise_index": index + 2, "from": []}
                for index, (name, formula) in enumerate(zip(("P", "Q", "U"), universal_iffs))
            ],
            {"id": "open-outer", "formula": atom("T", "outer_w"),
             "rule": "exists_assumption", "witness": "outer_w",
             "scope": "outer-scope", "from": ["outer-premise"]},
            {"id": "open-inner", "formula": full_disjunction,
             "rule": "exists_assumption", "witness": "inner_w",
             "scope": "inner-scope", "from": ["inner-premise"]},
            {"id": "p-inst", "formula": {"iff": [p_w, result]},
             "rule": "forall_elim", "individual": "inner_w", "from": ["p-universal"]},
            {"id": "q-inst", "formula": {"iff": [q_w, result]},
             "rule": "forall_elim", "individual": "inner_w", "from": ["q-universal"]},
            {"id": "u-inst", "formula": {"iff": [u_w, result]},
             "rule": "forall_elim", "individual": "inner_w", "from": ["u-universal"]},
            {"id": "assume-left", "formula": left_disjunction,
             "rule": "assumption", "scope": "left-branch", "from": []},
            {"id": "assume-p", "formula": p_w, "rule": "assumption",
             "scope": "p-branch", "from": []},
            {"id": "derive-r-p", "formula": result, "rule": "iff_elim",
             "from": ["p-inst", "assume-p"]},
            {"id": "close-p", "formula": {"implies": [p_w, result]},
             "rule": "implication_intro", "discharge": "p-branch",
             "from": ["assume-p", "derive-r-p"]},
            {"id": "assume-q", "formula": q_w, "rule": "assumption",
             "scope": "q-branch", "from": []},
            {"id": "derive-r-q", "formula": result, "rule": "iff_elim",
             "from": ["q-inst", "assume-q"]},
            {"id": "close-q", "formula": {"implies": [q_w, result]},
             "rule": "implication_intro", "discharge": "q-branch",
             "from": ["assume-q", "derive-r-q"]},
            {"id": "merge-pq", "formula": result, "rule": "or_elim",
             "from": ["assume-left", "close-p", "close-q"]},
            {"id": "close-left", "formula": {"implies": [left_disjunction, result]},
             "rule": "implication_intro", "discharge": "left-branch",
             "from": ["assume-left", "merge-pq"]},
            {"id": "assume-u", "formula": u_w, "rule": "assumption",
             "scope": "u-branch", "from": []},
            {"id": "derive-r-u", "formula": result, "rule": "iff_elim",
             "from": ["u-inst", "assume-u"]},
            {"id": "close-u", "formula": {"implies": [u_w, result]},
             "rule": "implication_intro", "discharge": "u-branch",
             "from": ["assume-u", "derive-r-u"]},
            {"id": "merge-three", "formula": result, "rule": "or_elim",
             "from": ["open-inner", "close-left", "close-u"]},
            {"id": "close-inner", "formula": result, "rule": "exists_elim",
             "discharge": "inner-scope", "from": ["inner-premise", "merge-three"]},
            {"id": "close-outer", "formula": result, "rule": "exists_elim",
             "discharge": "outer-scope", "from": ["outer-premise", "close-inner"]},
        ]}
        return expected, proof

    def test_nested_existentials_recombine_three_disjuncts_via_nested_or_elim(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_three_way_merge_rejects_wrong_formula_for_second_inner_branch(self):
        expected, proof = self._fixture()
        close_q = next(step for step in proof["steps"] if step["id"] == "close-q")
        close_q["formula"] = {
            "implies": [
                {"atom": {"predicate": "P", "args": ["inner_w"]}},
                expected["conclusion"],
            ]
        }
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_three_way_merge_rejects_outer_witness_closed_before_inner(self):
        expected, proof = self._fixture()
        premature = {"steps": [dict(step) for step in proof["steps"][:-1]]}
        premature["steps"][-1] = {
            "id": "close-outer-first", "formula": expected["conclusion"],
            "rule": "exists_elim", "discharge": "outer-scope",
            "from": ["outer-premise", "merge-three"],
        }
        passed, reason = _verify_predicate_proof(expected, premature)
        self.assertFalse(passed)


    def test_three_way_merge_rejects_wrong_outer_disjunction_source(self):
        expected, proof = self._fixture()
        merge = next(step for step in proof["steps"] if step["id"] == "merge-three")
        merge["from"] = ["inner-premise", "close-left", "close-u"]
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_three_way_merge_rejects_wrong_outer_branch_conclusion(self):
        expected, proof = self._fixture()
        close_left = next(step for step in proof["steps"] if step["id"] == "close-left")
        close_left["formula"] = {
            "implies": [
                {"or": [
                    {"atom": {"predicate": "P", "args": ["inner_w"]}},
                    {"atom": {"predicate": "Q", "args": ["inner_w"]}},
                ]},
                {"atom": {"predicate": "U", "args": ["inner_w"]}},
            ]
        }
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_three_way_merge_rejects_reuse_of_closed_sibling_branch_line(self):
        expected, proof = self._fixture()
        derive_q = next(step for step in proof["steps"] if step["id"] == "derive-r-q")
        derive_q["from"] = ["p-inst", "assume-p"]
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)


    def test_three_way_merge_rejects_wrong_first_inner_branch_conclusion(self):
        expected, proof = self._fixture()
        close_p = next(step for step in proof["steps"] if step["id"] == "close-p")
        close_p["formula"] = {
            "implies": [
                {"atom": {"predicate": "P", "args": ["inner_w"]}},
                {"atom": {"predicate": "U", "args": ["inner_w"]}},
            ]
        }
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_three_way_merge_rejects_wrong_outer_right_branch_conclusion(self):
        expected, proof = self._fixture()
        close_u = next(step for step in proof["steps"] if step["id"] == "close-u")
        close_u["formula"] = {
            "implies": [
                {"atom": {"predicate": "U", "args": ["inner_w"]}},
                {"atom": {"predicate": "Q", "args": ["inner_w"]}},
            ]
        }
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_three_way_merge_rejects_discharge_of_already_closed_inner_branch(self):
        expected, proof = self._fixture()
        close_u = next(step for step in proof["steps"] if step["id"] == "close-u")
        close_u["discharge"] = "q-branch"
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_closed_sibling_branch_line_cannot_be_reused_after_or_elimination(self):
        expected, proof = self._fixture()
        merge_index = next(i for i, step in enumerate(proof["steps"]) if step["id"] == "merge-pq")
        proof["steps"].insert(merge_index + 1, {
            "id": "reuse-closed-q-branch",
            "formula": {"and": [
                expected["conclusion"],
                {"atom": {"predicate": "Q", "args": ["inner_w"]}},
            ]},
            "rule": "and_intro",
            "from": ["merge-pq", "derive-r-q"],
        })
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)

    def test_left_or_branch_cannot_depend_on_unopened_right_branch_assumption(self):
        expected, proof = self._fixture()
        derive_p = next(step for step in proof["steps"] if step["id"] == "derive-r-p")
        derive_p["from"] = ["p-inst", "assume-q"]
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)


    def test_universal_instantiation_inside_each_disjunction_branch_is_accepted(self):
        expected, proof = self._fixture()
        steps = proof["steps"]
        for instantiation_id, assumption_id in (
            ("p-inst", "assume-p"),
            ("q-inst", "assume-q"),
            ("u-inst", "assume-u"),
        ):
            instantiation = next(step for step in steps if step["id"] == instantiation_id)
            steps.remove(instantiation)
            assumption_index = next(
                index for index, step in enumerate(steps)
                if step["id"] == assumption_id
            )
            steps.insert(assumption_index + 1, instantiation)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_branch_local_universal_instantiation_cannot_escape_closed_branch(self):
        expected, proof = self._fixture()
        steps = proof["steps"]
        instantiation = next(step for step in steps if step["id"] == "p-inst")
        steps.remove(instantiation)
        assumption_index = next(
            index for index, step in enumerate(steps) if step["id"] == "assume-p"
        )
        steps.insert(assumption_index + 1, instantiation)
        merge_index = next(
            index for index, step in enumerate(steps) if step["id"] == "merge-pq"
        )
        steps.insert(merge_index + 1, {
            "id": "reuse-closed-branch-instantiation",
            "formula": {"and": [expected["conclusion"], instantiation["formula"]]},
            "rule": "and_intro",
            "from": ["merge-pq", "p-inst"],
        })
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)


class NestedExistentialFourWayDisjunctionCompositionTests(unittest.TestCase):
    def _four_way_fixture(self):
        expected, proof = NestedExistentialThreeWayDisjunctionCompositionTests()._fixture()
        atom = lambda predicate, term: {
            "atom": {"predicate": predicate, "args": [term]}
        }
        witness = "inner_w"
        p_w, q_w, u_w, v_w = [atom(name, witness) for name in ("P", "Q", "U", "V")]
        result = expected["conclusion"]
        left = {"or": [p_w, q_w]}
        right = {"or": [u_w, v_w]}
        full = {"or": [left, right]}
        inner_exists = {"exists": {"var": "x", "formula": {
            "or": [
                {"or": [atom("P", "x"), atom("Q", "x")]},
                {"or": [atom("U", "x"), atom("V", "x")]},
            ]
        }}}
        v_universal = {"forall": {"var": "x", "formula": {"iff": [atom("V", "x"), result]}}}
        expected["premises"][1] = inner_exists
        expected["premises"].append(v_universal)
        expected["predicates"]["V"] = ["a"]

        steps = proof["steps"]
        next(step for step in steps if step["id"] == "inner-premise")["formula"] = inner_exists
        next(step for step in steps if step["id"] == "open-inner")["formula"] = full
        steps.insert(5, {
            "id": "v-universal", "formula": v_universal, "rule": "premise",
            "premise_index": 5, "from": [],
        })
        steps.insert(next(i for i, step in enumerate(steps) if step["id"] == "assume-left"), {
            "id": "v-inst", "formula": {"iff": [v_w, result]},
            "rule": "forall_elim", "individual": witness, "from": ["v-universal"],
        })
        assume_u_index = next(i for i, step in enumerate(steps) if step["id"] == "assume-u")
        steps.insert(assume_u_index, {
            "id": "assume-right", "formula": right, "rule": "assumption",
            "scope": "right-branch", "from": [],
        })
        merge_index = next(i for i, step in enumerate(steps) if step["id"] == "merge-three")
        steps[merge_index:merge_index] = [
            {"id": "assume-v", "formula": v_w, "rule": "assumption",
             "scope": "v-branch", "from": []},
            {"id": "derive-r-v", "formula": result, "rule": "iff_elim",
             "from": ["v-inst", "assume-v"]},
            {"id": "close-v", "formula": {"implies": [v_w, result]},
             "rule": "implication_intro", "discharge": "v-branch",
             "from": ["assume-v", "derive-r-v"]},
            {"id": "merge-uv", "formula": result, "rule": "or_elim",
             "from": ["assume-right", "close-u", "close-v"]},
            {"id": "close-right", "formula": {"implies": [right, result]},
             "rule": "implication_intro", "discharge": "right-branch",
             "from": ["assume-right", "merge-uv"]},
        ]
        merge = next(step for step in steps if step["id"] == "merge-three")
        merge["from"] = ["open-inner", "close-left", "close-right"]
        return expected, proof

    def test_nested_existentials_recombine_four_disjuncts_through_two_binary_levels(self):
        expected, proof = self._four_way_fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_four_way_merge_rejects_wrong_fourth_branch_conclusion(self):
        expected, proof = self._four_way_fixture()
        close_v = next(step for step in proof["steps"] if step["id"] == "close-v")
        close_v["formula"] = {"implies": [
            {"atom": {"predicate": "V", "args": ["inner_w"]}},
            {"atom": {"predicate": "U", "args": ["inner_w"]}},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_four_way_merge_rejects_cross_branch_evidence_in_fourth_leaf(self):
        expected, proof = self._four_way_fixture()
        derive_v = next(step for step in proof["steps"] if step["id"] == "derive-r-v")
        derive_v["from"] = ["u-inst", "assume-v"]
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_four_way_merge_rejects_reuse_of_closed_fourth_leaf_after_inner_merge(self):
        expected, proof = self._four_way_fixture()
        merge_index = next(i for i, step in enumerate(proof["steps"]) if step["id"] == "merge-uv")
        proof["steps"].insert(merge_index + 1, {
            "id": "reuse-closed-v-leaf",
            "formula": {"and": [
                expected["conclusion"],
                {"atom": {"predicate": "V", "args": ["inner_w"]}},
            ]},
            "rule": "and_intro",
            "from": ["merge-uv", "derive-r-v"],
        })
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)


class NestedExistentialFiveWayDisjunctionCompositionTests(unittest.TestCase):
    def _five_way_fixture(self):
        expected, proof = NestedExistentialFourWayDisjunctionCompositionTests()._four_way_fixture()
        atom = lambda predicate, term: {
            "atom": {"predicate": predicate, "args": [term]}
        }
        witness = "inner_w"
        p_w, q_w, u_w, v_w, w_w = [
            atom(name, witness) for name in ("P", "Q", "U", "V", "W")
        ]
        result = expected["conclusion"]
        left = {"or": [p_w, q_w]}
        uv = {"or": [u_w, v_w]}
        right = {"or": [uv, w_w]}
        full = {"or": [left, right]}
        inner_exists = {"exists": {"var": "x", "formula": {
            "or": [
                {"or": [atom("P", "x"), atom("Q", "x")]},
                {"or": [
                    {"or": [atom("U", "x"), atom("V", "x")]},
                    atom("W", "x"),
                ]},
            ]
        }}}
        w_universal = {"forall": {"var": "x", "formula": {
            "iff": [atom("W", "x"), result]
        }}}
        expected["premises"][1] = inner_exists
        expected["premises"].append(w_universal)
        expected["predicates"]["W"] = ["a"]

        steps = proof["steps"]
        next(step for step in steps if step["id"] == "inner-premise")["formula"] = inner_exists
        next(step for step in steps if step["id"] == "open-inner")["formula"] = full
        steps.insert(6, {
            "id": "w-universal", "formula": w_universal, "rule": "premise",
            "premise_index": 6, "from": [],
        })
        assume_left_index = next(i for i, step in enumerate(steps)
                                 if step["id"] == "assume-left")
        steps.insert(assume_left_index, {
            "id": "w-inst", "formula": {"iff": [w_w, result]},
            "rule": "forall_elim", "individual": witness, "from": ["w-universal"],
        })

        assume_right = next(step for step in steps if step["id"] == "assume-right")
        assume_right["formula"] = right
        assume_uv_index = next(i for i, step in enumerate(steps)
                               if step["id"] == "assume-u")
        steps.insert(assume_uv_index, {
            "id": "assume-subright", "formula": uv, "rule": "assumption",
            "scope": "subright-branch", "from": [],
        })

        merge_uv = next(step for step in steps if step["id"] == "merge-uv")
        merge_uv["from"] = ["assume-subright", "close-u", "close-v"]
        close_subright_index = steps.index(merge_uv) + 1
        steps.insert(close_subright_index, {
            "id": "close-subright",
            "formula": {"implies": [uv, result]},
            "rule": "implication_intro", "discharge": "subright-branch",
            "from": ["assume-subright", "merge-uv"],
        })
        assume_w_index = next(i for i, step in enumerate(steps)
                              if step["id"] == "close-right")
        steps[assume_w_index:assume_w_index] = [
            {"id": "assume-w", "formula": w_w, "rule": "assumption",
             "scope": "w-branch", "from": []},
            {"id": "derive-r-w", "formula": result, "rule": "iff_elim",
             "from": ["w-inst", "assume-w"]},
            {"id": "close-w", "formula": {"implies": [w_w, result]},
             "rule": "implication_intro", "discharge": "w-branch",
             "from": ["assume-w", "derive-r-w"]},
            {"id": "merge-vw", "formula": result, "rule": "or_elim",
             "from": ["assume-right", "close-subright", "close-w"]},
        ]
        close_right = next(step for step in steps if step["id"] == "close-right")
        close_right["formula"] = {"implies": [right, result]}
        close_right["from"] = ["assume-right", "merge-vw"]
        return expected, proof

    def test_five_way_nested_disjunction_recombines_all_five_branches(self):
        expected, proof = self._five_way_fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_five_way_merge_rejects_cross_branch_evidence_in_fifth_leaf(self):
        expected, proof = self._five_way_fixture()
        derive_w = next(step for step in proof["steps"] if step["id"] == "derive-r-w")
        derive_w["from"] = ["v-inst", "assume-w"]
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_five_way_merge_rejects_reuse_of_closed_fifth_leaf(self):
        expected, proof = self._five_way_fixture()
        merge_index = next(i for i, step in enumerate(proof["steps"])
                           if step["id"] == "merge-vw")
        proof["steps"].insert(merge_index + 1, {
            "id": "reuse-closed-w-leaf",
            "formula": {"and": [
                expected["conclusion"],
                {"atom": {"predicate": "W", "args": ["inner_w"]}},
            ]},
            "rule": "and_intro",
            "from": ["merge-vw", "derive-r-w"],
        })
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)


class ArbitraryArityNestedDisjunctionProofAuditTests(unittest.TestCase):
    @staticmethod
    def _atom(name):
        return {"atom": {"predicate": name, "args": ["a"]}}

    @staticmethod
    def _balanced_tree(items):
        if len(items) == 1:
            return items[0]
        midpoint = len(items) // 2
        return {"or": [
            ArbitraryArityNestedDisjunctionProofAuditTests._balanced_tree(items[:midpoint]),
            ArbitraryArityNestedDisjunctionProofAuditTests._balanced_tree(items[midpoint:]),
        ]}

    def _proof_fixture(self, arity=6):
        names = [f"P{i}" for i in range(arity)]
        leaves = [self._atom(name) for name in names]
        target = self._atom("R")
        disjunction = self._balanced_tree(leaves)
        equivalences = [
            {"iff": [leaf, target]} for leaf in leaves
        ]
        expected = {
            "premises": [disjunction, *equivalences],
            "conclusion": target,
            "domain": ["a"],
            "predicates": {**{name: ["a"] for name in names}, "R": ["a"]},
        }
        steps = [{
            "id": "root-disjunction", "formula": disjunction,
            "rule": "premise", "premise_index": 0, "from": [],
        }]
        for index, equivalence in enumerate(equivalences):
            steps.append({
                "id": f"equiv-{index}", "formula": equivalence,
                "rule": "premise", "premise_index": index + 1, "from": [],
            })

        serial = 0

        def prove_implication(node, label):
            nonlocal serial
            serial += 1
            node_number = serial
            scope = f"scope-{node_number}"
            assumption_id = f"assume-{node_number}"
            result_id = f"result-{node_number}"
            steps.append({
                "id": assumption_id, "formula": node,
                "rule": "assumption", "scope": scope, "from": [],
            })
            if "or" not in node:
                leaf_index = names.index(node["atom"]["predicate"])
                steps.append({
                    "id": result_id, "formula": target, "rule": "iff_elim",
                    "from": [f"equiv-{leaf_index}", assumption_id],
                })
            else:
                left, right = node["or"]
                left_imp = prove_implication(left, f"{label}-L")
                right_imp = prove_implication(right, f"{label}-R")
                steps.append({
                    "id": result_id, "formula": target, "rule": "or_elim",
                    "from": [assumption_id, left_imp, right_imp],
                })
            implication_id = f"imp-{node_number}"
            steps.append({
                "id": implication_id, "formula": {"implies": [node, target]},
                "rule": "implication_intro", "discharge": scope,
                "from": [assumption_id, result_id],
            })
            return implication_id

        left_imp = prove_implication(disjunction["or"][0], "root-L")
        right_imp = prove_implication(disjunction["or"][1], "root-R")
        steps.append({
            "id": "final-merge", "formula": target, "rule": "or_elim",
            "from": ["root-disjunction", left_imp, right_imp],
        })
        return expected, {"steps": steps}

    def test_six_leaf_balanced_disjunction_proof_is_accepted(self):
        expected, proof = self._proof_fixture(6)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_seven_leaf_unbalanced_disjunction_proof_is_accepted(self):
        expected, proof = self._proof_fixture(7)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_eight_leaf_balanced_disjunction_proof_is_accepted(self):
        expected, proof = self._proof_fixture(8)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_nine_leaf_unbalanced_disjunction_proof_is_accepted(self):
        expected, proof = self._proof_fixture(9)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_eighteen_leaf_nested_disjunction_stays_within_step_limit(self):
        expected, proof = self._proof_fixture(18)
        self.assertEqual(len(proof["steps"]), 122)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_nineteen_leaf_nested_disjunction_exceeds_step_limit(self):
        expected, proof = self._proof_fixture(19)
        self.assertEqual(len(proof["steps"]), 129)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("128-step limit", reason)

    def test_seven_leaf_proof_rejects_cross_branch_equivalence_evidence(self):
        expected, proof = self._proof_fixture(7)
        wrong = next(
            step for step in proof["steps"]
            if step["rule"] == "iff_elim"
            and step["from"][0] == "equiv-6"
        )
        wrong["from"] = ["equiv-0", wrong["from"][1]]
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'iff_elim' derivation", reason)

    def test_six_leaf_proof_rejects_cross_branch_equivalence_evidence(self):
        expected, proof = self._proof_fixture(6)
        wrong = next(
            step for step in proof["steps"]
            if step["rule"] == "iff_elim"
            and step["from"][0] == "equiv-5"
        )
        wrong["from"] = ["equiv-0", wrong["from"][1]]
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_six_leaf_proof_rejects_reuse_of_closed_leaf_assumption(self):
        expected, proof = self._proof_fixture(6)
        fifth_leaf_assumption = next(
            step for step in proof["steps"]
            if step["rule"] == "assumption"
            and step["formula"] == self._atom("P5")
        )
        proof["steps"].append({
            "id": "reuse-closed-assumption",
            "formula": expected["conclusion"],
            "rule": "iff_elim",
            "from": ["equiv-5", fifth_leaf_assumption["id"]],
        })
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)


class DuplicateDisjunctOrEliminationAuditTests(unittest.TestCase):
    def _duplicate_fixture(self):
        expected, proof = NestedExistentialThreeWayDisjunctionCompositionTests()._fixture()
        atom = lambda predicate, term: {
            "atom": {"predicate": predicate, "args": [term]}
        }
        witness = "inner_w"
        p_w = atom("P", witness)
        result = expected["conclusion"]
        duplicate = {"or": [p_w, p_w]}
        inner_exists = {"exists": {"var": "x", "formula": {
            "or": [
                {"or": [atom("P", "x"), atom("P", "x")]},
                atom("U", "x"),
            ]
        }}}
        expected["premises"][1] = inner_exists
        next(step for step in proof["steps"] if step["id"] == "inner-premise")["formula"] = inner_exists
        next(step for step in proof["steps"] if step["id"] == "open-inner")["formula"] = {
            "or": [duplicate, atom("U", witness)]
        }
        assume_left = next(step for step in proof["steps"] if step["id"] == "assume-left")
        assume_left["formula"] = duplicate
        close_left = next(step for step in proof["steps"] if step["id"] == "close-left")
        close_left["formula"] = {"implies": [duplicate, result]}
        assume_q = next(step for step in proof["steps"] if step["id"] == "assume-q")
        assume_q["formula"] = p_w
        derive_q = next(step for step in proof["steps"] if step["id"] == "derive-r-q")
        derive_q["from"] = ["p-inst", "assume-q"]
        close_q = next(step for step in proof["steps"] if step["id"] == "close-q")
        close_q["formula"] = {"implies": [p_w, result]}
        return expected, proof

    def test_or_elim_accepts_duplicate_disjuncts_with_independent_branch_scopes(self):
        expected, proof = self._duplicate_fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_or_elim_rejects_reusing_one_branch_discharge_for_both_duplicate_sides(self):
        expected, proof = self._duplicate_fixture()
        merge = next(step for step in proof["steps"] if step["id"] == "merge-pq")
        merge["from"] = ["assume-left", "close-p", "close-p"]
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_or_elim_rejects_duplicate_branch_reference_even_if_disjuncts_match(self):
        expected, proof = self._duplicate_fixture()
        merge = next(step for step in proof["steps"] if step["id"] == "merge-pq")
        merge["from"] = ["assume-left", "close-q", "close-q"]
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)


class DisjunctionSemanticAlgebraAuditTests(unittest.TestCase):
    def _atom(self, predicate, term="a"):
        return {"atom": {"predicate": predicate, "args": [term]}}

    def test_duplicate_disjunct_is_idempotent_over_all_unary_interpretations(self):
        domain = ["a", "b"]
        p = self._atom("P")
        duplicate = {"or": [p, p]}
        for mask in range(4):
            predicates = {
                "P": {domain[i] for i in range(2) if mask & (1 << i)}
            }
            self.assertEqual(
                _predicate_formula_value(duplicate, predicates, domain, {}),
                _predicate_formula_value(p, predicates, domain, {}),
            )

    def test_disjunction_is_commutative_over_all_binary_unary_interpretations(self):
        domain = ["a", "b"]
        p, q = self._atom("P"), self._atom("Q")
        pq, qp = {"or": [p, q]}, {"or": [q, p]}
        for p_mask in range(4):
            for q_mask in range(4):
                predicates = {
                    "P": {domain[i] for i in range(2) if p_mask & (1 << i)},
                    "Q": {domain[i] for i in range(2) if q_mask & (1 << i)},
                }
                self.assertEqual(
                    _predicate_formula_value(pq, predicates, domain, {}),
                    _predicate_formula_value(qp, predicates, domain, {}),
                )

    def test_nested_disjunction_is_associative_over_all_three_predicate_interpretations(self):
        domain = ["a", "b"]
        p, q, r = (self._atom(name) for name in ("P", "Q", "R"))
        left = {"or": [{"or": [p, q]}, r]}
        right = {"or": [p, {"or": [q, r]}]}
        for p_mask in range(4):
            for q_mask in range(4):
                for r_mask in range(4):
                    predicates = {
                        name: {domain[i] for i in range(2) if mask & (1 << i)}
                        for name, mask in (("P", p_mask), ("Q", q_mask), ("R", r_mask))
                    }
                    self.assertEqual(
                        _predicate_formula_value(left, predicates, domain, {}),
                        _predicate_formula_value(right, predicates, domain, {}),
                    )

    def test_de_morgan_laws_hold_over_all_three_predicate_interpretations(self):
        domain = ["a", "b"]
        p, q = self._atom("P"), self._atom("Q")
        laws = [
            ({"not": {"or": [p, q]}},
             {"and": [{"not": p}, {"not": q}]}),
            ({"not": {"and": [p, q]}},
             {"or": [{"not": p}, {"not": q}]}),
        ]
        for p_mask in range(4):
            for q_mask in range(4):
                predicates = {
                    "P": {domain[i] for i in range(2) if p_mask & (1 << i)},
                    "Q": {domain[i] for i in range(2) if q_mask & (1 << i)},
                }
                for left, right in laws:
                    self.assertEqual(
                        _predicate_formula_value(left, predicates, domain, {}),
                        _predicate_formula_value(right, predicates, domain, {}),
                    )

    def test_disjunction_distributes_over_conjunction_for_all_interpretations(self):
        domain = ["a", "b"]
        p, q, r = (self._atom(name) for name in ("P", "Q", "R"))
        left = {"or": [p, {"and": [q, r]}]}
        right = {"and": [{"or": [p, q]}, {"or": [p, r]}]}
        for p_mask in range(4):
            for q_mask in range(4):
                for r_mask in range(4):
                    predicates = {
                        name: {domain[i] for i in range(2) if mask & (1 << i)}
                        for name, mask in (("P", p_mask), ("Q", q_mask), ("R", r_mask))
                    }
                    self.assertEqual(
                        _predicate_formula_value(left, predicates, domain, {}),
                        _predicate_formula_value(right, predicates, domain, {}),
                    )

    def test_absorption_laws_hold_over_all_binary_unary_interpretations(self):
        domain = ["a", "b"]
        p, q = self._atom("P"), self._atom("Q")
        laws = [
            ({"or": [p, {"and": [p, q]}]}, p),
            ({"and": [p, {"or": [p, q]}]}, p),
        ]
        for p_mask in range(4):
            for q_mask in range(4):
                predicates = {
                    "P": {domain[i] for i in range(2) if p_mask & (1 << i)},
                    "Q": {domain[i] for i in range(2) if q_mask & (1 << i)},
                }
                for left, right in laws:
                    self.assertEqual(
                        _predicate_formula_value(left, predicates, domain, {}),
                        _predicate_formula_value(right, predicates, domain, {}),
                    )


class TernaryDomainBinaryRelationSemanticAuditTests(unittest.TestCase):
    DOMAIN = ["a", "b", "c"]

    def _relation_formula(self, left, right):
        return {"atom": {"predicate": "R", "args": [left, right]}}

    def _interpretation(self, mask):
        return {
            "R": {
                (self.DOMAIN[i], self.DOMAIN[j])
                for i in range(3)
                for j in range(3)
                if mask & (1 << (i * 3 + j))
            }
        }

    def test_binary_relation_de_morgan_and_connective_laws_for_all_512_models(self):
        r_ab = self._relation_formula("a", "b")
        r_bc = self._relation_formula("b", "c")
        r_ca = self._relation_formula("c", "a")
        formulas = [
            ({"not": {"or": [r_ab, r_bc]}},
             {"and": [{"not": r_ab}, {"not": r_bc}]}),
            ({"not": {"and": [r_ab, r_ca]}},
             {"or": [{"not": r_ab}, {"not": r_ca}]}),
            ({"or": [r_ab, r_bc]}, {"or": [r_bc, r_ab]}),
            ({"or": [{"or": [r_ab, r_bc]}, r_ca]},
             {"or": [r_ab, {"or": [r_bc, r_ca]}]}),
        ]
        for mask in range(1 << 9):
            relations = self._interpretation(mask)
            for left, right in formulas:
                self.assertEqual(
                    _predicate_formula_value(
                        left, {}, self.DOMAIN, {}, relations, {"R": 2}
                    ),
                    _predicate_formula_value(
                        right, {}, self.DOMAIN, {}, relations, {"R": 2}
                    ),
                    msg=f"binary relation interpretation mask={mask}",
                )

    def test_quantifier_negation_duality_for_all_512_binary_relation_models(self):
        body = self._relation_formula("x", "a")
        not_forall = {"not": {"forall": {"var": "x", "formula": body}}}
        exists_not = {"exists": {"var": "x", "formula": {"not": body}}}
        forall_not = {"not": {"exists": {"var": "x", "formula": body}}}
        exists_forall_not = {"forall": {"var": "x", "formula": {"not": body}}}
        for mask in range(1 << 9):
            relations = self._interpretation(mask)
            for left, right in (
                (not_forall, exists_not),
                (forall_not, exists_forall_not),
            ):
                self.assertEqual(
                    _predicate_formula_value(
                        left, {}, self.DOMAIN, {}, relations, {"R": 2}
                    ),
                    _predicate_formula_value(
                        right, {}, self.DOMAIN, {}, relations, {"R": 2}
                    ),
                    msg=f"quantifier duality relation mask={mask}",
                )

    def test_binary_relation_quantifier_order_has_distinguishing_finite_models(self):
        first = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": self._relation_formula("x", "y")}
        }}}
        second = {"exists": {"var": "y", "formula": {
            "forall": {"var": "x", "formula": self._relation_formula("x", "y")}
        }}}
        countermodels = []
        for mask in range(1 << 9):
            relations = self._interpretation(mask)
            left = _predicate_formula_value(
                first, {}, self.DOMAIN, {}, relations, {"R": 2}
            )
            right = _predicate_formula_value(
                second, {}, self.DOMAIN, {}, relations, {"R": 2}
            )
            if left != right:
                countermodels.append(mask)
        self.assertTrue(countermodels, "quantifier order must have a finite countermodel")


class QuantifierConnectiveDistributionAuditTests(unittest.TestCase):
    DOMAIN = ["a", "b", "c"]

    def _atom(self, name, term):
        return {"atom": {"predicate": name, "args": [term]}}

    def _predicates(self, p_mask, q_mask):
        return {
            "P": {self.DOMAIN[i] for i in range(3) if p_mask & (1 << i)},
            "Q": {self.DOMAIN[i] for i in range(3) if q_mask & (1 << i)},
        }

    def test_exists_distributes_over_disjunction_for_all_unary_models(self):
        x_p = self._atom("P", "x")
        x_q = self._atom("Q", "x")
        left = {"exists": {"var": "x", "formula": {"or": [x_p, x_q]}}}
        right = {"or": [
            {"exists": {"var": "x", "formula": x_p}},
            {"exists": {"var": "x", "formula": x_q}},
        ]}
        for p_mask in range(8):
            for q_mask in range(8):
                predicates = self._predicates(p_mask, q_mask)
                self.assertEqual(
                    _predicate_formula_value(left, predicates, self.DOMAIN, {}),
                    _predicate_formula_value(right, predicates, self.DOMAIN, {}),
                    msg=f"P mask={p_mask}, Q mask={q_mask}",
                )

    def test_forall_distributes_over_conjunction_for_all_unary_models(self):
        x_p = self._atom("P", "x")
        x_q = self._atom("Q", "x")
        left = {"forall": {"var": "x", "formula": {"and": [x_p, x_q]}}}
        right = {"and": [
            {"forall": {"var": "x", "formula": x_p}},
            {"forall": {"var": "x", "formula": x_q}},
        ]}
        for p_mask in range(8):
            for q_mask in range(8):
                predicates = self._predicates(p_mask, q_mask)
                self.assertEqual(
                    _predicate_formula_value(left, predicates, self.DOMAIN, {}),
                    _predicate_formula_value(right, predicates, self.DOMAIN, {}),
                    msg=f"P mask={p_mask}, Q mask={q_mask}",
                )

    def test_exists_does_not_distribute_over_conjunction_and_has_countermodel(self):
        x_p = self._atom("P", "x")
        x_q = self._atom("Q", "x")
        left = {"exists": {"var": "x", "formula": {"and": [x_p, x_q]}}}
        right = {"and": [
            {"exists": {"var": "x", "formula": x_p}},
            {"exists": {"var": "x", "formula": x_q}},
        ]}
        witnesses = []
        for p_mask in range(8):
            for q_mask in range(8):
                predicates = self._predicates(p_mask, q_mask)
                if (_predicate_formula_value(left, predicates, self.DOMAIN, {})
                        != _predicate_formula_value(right, predicates, self.DOMAIN, {})):
                    witnesses.append((p_mask, q_mask))
        self.assertTrue(witnesses)

    def test_forall_does_not_distribute_over_disjunction_and_has_countermodel(self):
        x_p = self._atom("P", "x")
        x_q = self._atom("Q", "x")
        left = {"forall": {"var": "x", "formula": {"or": [x_p, x_q]}}}
        right = {"or": [
            {"forall": {"var": "x", "formula": x_p}},
            {"forall": {"var": "x", "formula": x_q}},
        ]}
        witnesses = []
        for p_mask in range(8):
            for q_mask in range(8):
                predicates = self._predicates(p_mask, q_mask)
                if (_predicate_formula_value(left, predicates, self.DOMAIN, {})
                        != _predicate_formula_value(right, predicates, self.DOMAIN, {})):
                    witnesses.append((p_mask, q_mask))
        self.assertTrue(witnesses)



class BinaryRelationQuantifierLawAuditTests(unittest.TestCase):
    DOMAIN = ["a", "b", "c"]

    def _relation(self, left, right):
        return {"atom": {"predicate": "R", "args": [left, right]}}

    def _models(self, mask):
        return {
            "R": {
                (self.DOMAIN[i], self.DOMAIN[j])
                for i in range(3)
                for j in range(3)
                if mask & (1 << (i * 3 + j))
            }
        }

    def _value(self, formula, relations):
        return _predicate_formula_value(
            formula, {}, self.DOMAIN, {}, relations, {"R": 2}
        )

    def test_exists_forall_implies_forall_exists_for_all_512_models(self):
        exists_forall = {"exists": {"var": "y", "formula": {
            "forall": {"var": "x", "formula": self._relation("x", "y")}
        }}}
        forall_exists = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": self._relation("x", "y")}
        }}}
        countermodels = []
        for mask in range(1 << 9):
            relations = self._models(mask)
            if (self._value(exists_forall, relations)
                    and not self._value(forall_exists, relations)):
                countermodels.append(mask)
        self.assertEqual(countermodels, [])

    def test_forall_exists_does_not_imply_exists_forall_and_has_countermodel(self):
        forall_exists = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": self._relation("x", "y")}
        }}}
        exists_forall = {"exists": {"var": "y", "formula": {
            "forall": {"var": "x", "formula": self._relation("x", "y")}
        }}}
        countermodels = []
        for mask in range(1 << 9):
            relations = self._models(mask)
            if (self._value(forall_exists, relations)
                    and not self._value(exists_forall, relations)):
                countermodels.append(mask)
        self.assertTrue(countermodels)

    def test_same_kind_quantifiers_commute_for_all_512_models(self):
        universal_xy = {"forall": {"var": "x", "formula": {
            "forall": {"var": "y", "formula": self._relation("x", "y")}
        }}}
        universal_yx = {"forall": {"var": "y", "formula": {
            "forall": {"var": "x", "formula": self._relation("x", "y")}
        }}}
        existential_xy = {"exists": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": self._relation("x", "y")}
        }}}
        existential_yx = {
            "exists": {
                "var": "y",
                "formula": {
                    "exists": {
                        "var": "x",
                        "formula": self._relation("x", "y"),
                    },
                },
            },
        }
        for mask in range(1 << 9):
            relations = self._models(mask)
            self.assertEqual(
                self._value(universal_xy, relations),
                self._value(universal_yx, relations),
                msg=f"universal quantifier order mask={mask}",
            )
            self.assertEqual(
                self._value(existential_xy, relations),
                self._value(existential_yx, relations),
                msg=f"existential quantifier order mask={mask}",
            )


class BinaryRelationQuantifierAlphaRenameAuditTests(unittest.TestCase):
    DOMAIN = ["a", "b", "c"]

    def _relation(self, left, right):
        return {"atom": {"predicate": "R", "args": [left, right]}}

    def _models(self, mask):
        return {
            "R": {
                (self.DOMAIN[i], self.DOMAIN[j])
                for i in range(3)
                for j in range(3)
                if mask & (1 << (i * 3 + j))
            }
        }

    def _value(self, formula, relations):
        return _predicate_formula_value(
            formula, {}, self.DOMAIN, {}, relations, {"R": 2}
        )

    def test_universal_bound_variable_alpha_rename_preserves_all_512_models(self):
        original = {"forall": {"var": "x", "formula": self._relation("x", "a")}}
        renamed = {"forall": {"var": "z", "formula": self._relation("z", "a")}}
        for mask in range(1 << 9):
            self.assertEqual(
                self._value(original, self._models(mask)),
                self._value(renamed, self._models(mask)),
                msg=f"universal alpha-renaming mask={mask}",
            )

    def test_existential_bound_variable_alpha_rename_preserves_all_512_models(self):
        original = {"exists": {"var": "x", "formula": self._relation("a", "x")}}
        renamed = {"exists": {"var": "z", "formula": self._relation("a", "z")}}
        for mask in range(1 << 9):
            self.assertEqual(
                self._value(original, self._models(mask)),
                self._value(renamed, self._models(mask)),
                msg=f"existential alpha-renaming mask={mask}",
            )


class BinaryRelationVariableCaptureAuditTests(unittest.TestCase):
    DOMAIN = ["a", "b", "c"]

    def _relation(self, left, right):
        return {"atom": {"predicate": "R", "args": [left, right]}}

    def _models(self, mask):
        return {
            "R": {
                (self.DOMAIN[i], self.DOMAIN[j])
                for i in range(3)
                for j in range(3)
                if mask & (1 << (i * 3 + j))
            }
        }

    def _value(self, formula, env, relations):
        return _predicate_formula_value(
            formula, {}, self.DOMAIN, env, relations, {"R": 2}
        )

    def _audit_capture(self, quantifier):
        original = {
            quantifier: {
                "var": "x",
                "formula": self._relation("x", "y"),
            },
        }
        safely_renamed = {
            quantifier: {
                "var": "z",
                "formula": self._relation("z", "y"),
            },
        }
        captured = {
            quantifier: {
                "var": "y",
                "formula": self._relation("x", "y"),
            },
        }
        witness = None
        for mask in range(1 << 9):
            relations = self._models(mask)
            for free_x in self.DOMAIN:
                for free_y in self.DOMAIN:
                    env = {"x": free_x, "y": free_y}
                    expected = self._value(original, env, relations)
                    safe = self._value(safely_renamed, env, relations)
                    self.assertEqual(
                        expected,
                        safe,
                        msg=f"safe alpha rename q={quantifier}, mask={mask}, env={env}",
                    )
                    if self._value(captured, env, relations) != expected:
                        witness = (mask, free_x, free_y)
                        break
                if witness:
                    break
            if witness:
                break
        self.assertIsNotNone(
            witness,
            f"{quantifier} binder capture must have a finite countermodel",
        )

    def test_free_variable_is_not_captured_by_universal_binder(self):
        self._audit_capture("forall")

    def test_free_variable_is_not_captured_by_existential_binder(self):
        self._audit_capture("exists")


class PredicateSubstitutionCaptureAuditTests(unittest.TestCase):
    def test_substitution_alpha_renames_repeated_shadowing_binders(self):
        source = {
            "forall": {
                "var": "y",
                "formula": {
                    "and": [
                        {"atom": {"predicate": "R", "args": ["x", "y"]}},
                        {
                            "exists": {
                                "var": "y",
                                "formula": {
                                    "atom": {
                                        "predicate": "R",
                                        "args": ["x", "y"],
                                    },
                                },
                            },
                        },
                    ],
                },
            },
        }
        result = _predicate_substitute(source, "x", "y")
        outer = result["forall"]["var"]
        inner = result["forall"]["formula"]["and"][1]["exists"]["var"]
        self.assertNotEqual(outer, "y")
        self.assertNotEqual(inner, "y")
        self.assertNotEqual(outer, inner)
        self.assertEqual(
            result["forall"]["formula"]["and"][0]["atom"]["args"],
            ["y", outer],
        )
        self.assertEqual(
            result["forall"]["formula"]["and"][1]["exists"]["formula"]["atom"]["args"],
            ["y", inner],
        )

    def test_substitution_stops_at_binder_for_the_substituted_variable(self):
        source = {
            "exists": {
                "var": "x",
                "formula": {
                    "atom": {"predicate": "R", "args": ["x", "y"]},
                },
            },
        }
        self.assertEqual(_predicate_substitute(source, "x", "a"), source)

    def test_substitution_preserves_free_occurrences_outside_shadowed_scope(self):
        source = {
            "and": [
                {"atom": {"predicate": "R", "args": ["x", "a"]}},
                {
                    "forall": {
                        "var": "x",
                        "formula": {
                            "atom": {"predicate": "R", "args": ["x", "a"]},
                        },
                    },
                },
            ],
        }
        expected = {
            "and": [
                {"atom": {"predicate": "R", "args": ["b", "a"]}},
                {
                    "forall": {
                        "var": "x",
                        "formula": {
                            "atom": {"predicate": "R", "args": ["x", "a"]},
                        },
                    },
                },
            ],
        }
        self.assertEqual(_predicate_substitute(source, "x", "b"), expected)


class PredicateSubstitutionFiniteSemanticsAuditTests(unittest.TestCase):
    DOMAIN = ["a", "b", "c"]

    def _models(self, mask):
        return {
            "R": {
                (self.DOMAIN[i], self.DOMAIN[j])
                for i in range(3)
                for j in range(3)
                if mask & (1 << (i * 3 + j))
            }
        }

    def test_quantified_substitution_preserves_truth_for_all_512_relation_models(self):
        for quantifier in ("forall", "exists"):
            source = {
                quantifier: {
                    "var": "y",
                    "formula": {
                        "atom": {"predicate": "R", "args": ["x", "y"]},
                    },
                },
            }
            substituted = _predicate_substitute(source, "x", "a")
            for mask in range(1 << 9):
                relations = self._models(mask)
                before = _predicate_formula_value(
                    source, {}, self.DOMAIN, {"x": "a"},
                    relations, {"R": 2},
                )
                after = _predicate_formula_value(
                    substituted, {}, self.DOMAIN, {},
                    relations, {"R": 2},
                )
                self.assertEqual(
                    before,
                    after,
                    msg=f"q={quantifier}, relation interpretation mask={mask}",
                )


class EqualityReplacementCaptureFiniteSemanticsTests(unittest.TestCase):
    DOMAIN = ["a", "b", "c"]

    def _models(self, mask):
        return {
            "R": {
                (self.DOMAIN[i], self.DOMAIN[j])
                for i in range(3)
                for j in range(3)
                if mask & (1 << (i * 3 + j))
            }
        }

    def _value(self, formula, env, relations):
        return _predicate_formula_value(
            formula, {}, self.DOMAIN, env, relations, {"R": 2}
        )

    def test_replacement_avoids_capture_for_both_quantifiers_all_512_models(self):
        for quantifier in ("forall", "exists"):
            source = {
                quantifier: {
                    "var": "b",
                    "formula": {
                        "atom": {"predicate": "R", "args": ["a", "b"]},
                    },
                },
            }
            replaced = _predicate_replace_term(source, "a", "b")
            renamed_binder = replaced[quantifier]["var"]
            self.assertNotEqual(renamed_binder, "b")
            self.assertEqual(
                replaced[quantifier]["formula"]["atom"]["args"],
                ["b", renamed_binder],
            )
            for mask in range(1 << 9):
                relations = self._models(mask)
                for individual in self.DOMAIN:
                    before = self._value(
                        source, {"a": individual, "b": individual}, relations
                    )
                    after = self._value(
                        replaced, {"b": individual}, relations
                    )
                    self.assertEqual(
                        before,
                        after,
                        msg=f"q={quantifier}, mask={mask}, individual={individual}",
                    )

    def test_replacement_does_not_cross_binder_for_old_term(self):
        source = {
            "forall": {
                "var": "a",
                "formula": {
                    "atom": {"predicate": "R", "args": ["a", "b"]},
                },
            },
        }
        self.assertEqual(_predicate_replace_term(source, "a", "c"), source)


class NestedEqualityReplacementProofTraceTests(unittest.TestCase):
    def _fixture(self):
        equality = {"equals": ["a", "b"]}
        source = {
            "forall": {
                "var": "c",
                "formula": {
                    "exists": {
                        "var": "b",
                        "formula": {
                            "atom": {"predicate": "R", "args": ["a", "b"]},
                        },
                    },
                },
            },
        }
        expected_result = {
            "forall": {
                "var": "c",
                "formula": {
                    "exists": {
                        "var": "_origin_alpha_0",
                        "formula": {
                            "atom": {
                                "predicate": "R",
                                "args": ["b", "_origin_alpha_0"],
                            },
                        },
                    },
                },
            },
        }
        expected = {
            "domain": ["a", "b"],
            "predicates": {},
            "relations": {"R": [["a", "a"], ["a", "b"], ["b", "a"], ["b", "b"]]},
            "relation_arities": {"R": 2},
            "premises": [equality, source],
            "conclusion": expected_result,
        }
        return equality, source, expected_result, expected

    def _proof(self, equality, source, result):
        return {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "source", "formula": source, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "rewrite", "formula": result, "rule": "equality_elim",
             "from": ["eq", "source"]},
        ]}

    def test_equality_elimination_accepts_nested_capture_avoiding_rewrite(self):
        equality, source, result, expected = self._fixture()
        passed, reason = _verify_predicate_proof(
            expected, self._proof(equality, source, result)
        )
        self.assertTrue(passed, reason)

    def test_equality_elimination_rejects_nested_variable_capture(self):
        equality, source, result, expected = self._fixture()
        captured = {
            "forall": {
                "var": "c",
                "formula": {
                    "exists": {
                        "var": "b",
                        "formula": {
                            "atom": {"predicate": "R", "args": ["b", "b"]},
                        },
                    },
                },
            },
        }
        passed, reason = _verify_predicate_proof(
            expected, self._proof(equality, source, captured)
        )
        self.assertFalse(passed)
        self.assertIn("invalid 'equality_elim' derivation", reason)

class ChainedEqualityReplacementProofTraceTests(unittest.TestCase):
    def _relation(self):
        import itertools
        individuals = ["a", "b", "c"]
        return [list(item) for item in itertools.product(individuals, repeat=3)]

    def test_two_step_equality_elimination_renames_distinct_nested_binders(self):
        first_equality = {"equals": ["a", "b"]}
        second_equality = {"equals": ["b", "c"]}
        source = {"forall": {"var": "b", "formula": {
            "exists": {"var": "c", "formula": {
                "atom": {"predicate": "R", "args": ["a", "b", "c"]}
            }}
        }}}
        after_first = {"forall": {"var": "_origin_alpha_0", "formula": {
            "exists": {"var": "c", "formula": {
                "atom": {
                    "predicate": "R",
                    "args": ["b", "_origin_alpha_0", "c"],
                }
            }}
        }}}
        after_second = {"forall": {"var": "_origin_alpha_0", "formula": {
            "exists": {"var": "_origin_alpha_1", "formula": {
                "atom": {
                    "predicate": "R",
                    "args": ["c", "_origin_alpha_0", "_origin_alpha_1"],
                }
            }}
        }}}
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {},
            "relations": {"R": self._relation()},
            "relation_arities": {"R": 3},
            "premises": [first_equality, second_equality, source],
            "conclusion": after_second,
        }
        proof = {"steps": [
            {"id": "eq_ab", "formula": first_equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "eq_bc", "formula": second_equality, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "source", "formula": source, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "rewrite_ab", "formula": after_first, "rule": "equality_elim",
             "from": ["eq_ab", "source"]},
            {"id": "rewrite_bc", "formula": after_second, "rule": "equality_elim",
             "from": ["eq_bc", "rewrite_ab"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_reverse_direction_equality_elimination_avoids_capture(self):
        equality = {"equals": ["b", "a"]}
        source = {"forall": {"var": "a", "formula": {
            "atom": {"predicate": "R", "args": ["b", "a"]}
        }}}
        rewritten = {"forall": {"var": "_origin_alpha_0", "formula": {
            "atom": {
                "predicate": "R",
                "args": ["a", "_origin_alpha_0"],
            }
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {},
            "relations": {"R": [["a", "a"], ["a", "b"], ["b", "a"], ["b", "b"]]},
            "relation_arities": {"R": 2},
            "premises": [equality, source],
            "conclusion": rewritten,
        }
        proof = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "source", "formula": source, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "rewrite", "formula": rewritten, "rule": "equality_elim",
             "from": ["eq", "source"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_chained_trace_rejects_capture_in_first_intermediate_step(self):
        first_equality = {"equals": ["a", "b"]}
        second_equality = {"equals": ["b", "c"]}
        source = {"forall": {"var": "b", "formula": {
            "atom": {"predicate": "R", "args": ["a", "b"]}
        }}}
        captured_intermediate = {"forall": {"var": "b", "formula": {
            "atom": {"predicate": "R", "args": ["b", "b"]}
        }}}
        final_formula = {"forall": {"var": "_origin_alpha_0", "formula": {
            "atom": {
                "predicate": "R",
                "args": ["c", "_origin_alpha_0"],
            }
        }}}
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {},
            "relations": {"R": [
                [x, y] for x in ("a", "b", "c") for y in ("a", "b", "c")
            ]},
            "relation_arities": {"R": 2},
            "premises": [first_equality, second_equality, source],
            "conclusion": final_formula,
        }
        proof = {"steps": [
            {"id": "eq_ab", "formula": first_equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "eq_bc", "formula": second_equality, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "source", "formula": source, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "bad_first", "formula": captured_intermediate,
             "rule": "equality_elim", "from": ["eq_ab", "source"]},
            {"id": "rewrite_second", "formula": final_formula,
             "rule": "equality_elim", "from": ["eq_bc", "bad_first"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'equality_elim' derivation", reason)

class DeepChainedEqualityTraceAuditTests(unittest.TestCase):
    def test_three_stage_rewrite_preserves_nested_connectives_and_renames_each_binder(self):
        import itertools

        def atom(name, *args):
            return {"atom": {"predicate": name, "args": list(args)}}

        equalities = [
            {"equals": ["a", "b"]},
            {"equals": ["b", "c"]},
            {"equals": ["c", "d"]},
        ]
        source = {"forall": {"var": "b", "formula": {
            "exists": {"var": "c", "formula": {
                "forall": {"var": "d", "formula": {
                    "and": [
                        atom("R", "a", "b", "c", "d"),
                        {"implies": [
                            atom("S", "a", "b", "c", "d"),
                            {"or": [
                                atom("T", "a", "b", "c", "d"),
                                atom("U", "a", "b", "c", "d"),
                            ]},
                        ]},
                    ]
                }}
            }}
        }}}

        after_first = {"forall": {"var": "_origin_alpha_0", "formula": {
            "exists": {"var": "c", "formula": {
                "forall": {"var": "d", "formula": {
                    "and": [
                        atom("R", "b", "_origin_alpha_0", "c", "d"),
                        {"implies": [
                            atom("S", "b", "_origin_alpha_0", "c", "d"),
                            {"or": [
                                atom("T", "b", "_origin_alpha_0", "c", "d"),
                                atom("U", "b", "_origin_alpha_0", "c", "d"),
                            ]},
                        ]},
                    ]
                }}
            }}
        }}}
        after_second = {"forall": {"var": "_origin_alpha_0", "formula": {
            "exists": {"var": "_origin_alpha_1", "formula": {
                "forall": {"var": "d", "formula": {
                    "and": [
                        atom("R", "c", "_origin_alpha_0", "_origin_alpha_1", "d"),
                        {"implies": [
                            atom("S", "c", "_origin_alpha_0", "_origin_alpha_1", "d"),
                            {"or": [
                                atom("T", "c", "_origin_alpha_0", "_origin_alpha_1", "d"),
                                atom("U", "c", "_origin_alpha_0", "_origin_alpha_1", "d"),
                            ]},
                        ]},
                    ]
                }}
            }}
        }}}
        final_formula = {"forall": {"var": "_origin_alpha_0", "formula": {
            "exists": {"var": "_origin_alpha_1", "formula": {
                "forall": {"var": "_origin_alpha_2", "formula": {
                    "and": [
                        atom("R", "d", "_origin_alpha_0", "_origin_alpha_1", "_origin_alpha_2"),
                        {"implies": [
                            atom("S", "d", "_origin_alpha_0", "_origin_alpha_1", "_origin_alpha_2"),
                            {"or": [
                                atom("T", "d", "_origin_alpha_0", "_origin_alpha_1", "_origin_alpha_2"),
                                atom("U", "d", "_origin_alpha_0", "_origin_alpha_1", "_origin_alpha_2"),
                            ]},
                        ]},
                    ]
                }}
            }}
        }}}

        tuples = [list(item) for item in itertools.product(
            ("a", "b", "c", "d"), repeat=4
        )]
        expected = {
            "domain": ["a", "b", "c", "d"],
            "predicates": {},
            "relations": {name: tuples for name in ("R", "S", "T", "U")},
            "relation_arities": {name: 4 for name in ("R", "S", "T", "U")},
            "premises": [*equalities, source],
            "conclusion": final_formula,
        }
        proof = {"steps": [
            {"id": "eq_ab", "formula": equalities[0], "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "eq_bc", "formula": equalities[1], "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "eq_cd", "formula": equalities[2], "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "source", "formula": source, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "rewrite_ab", "formula": after_first, "rule": "equality_elim",
             "from": ["eq_ab", "source"]},
            {"id": "rewrite_bc", "formula": after_second, "rule": "equality_elim",
             "from": ["eq_bc", "rewrite_ab"]},
            {"id": "rewrite_cd", "formula": final_formula, "rule": "equality_elim",
             "from": ["eq_cd", "rewrite_bc"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_proof_trace_rejects_forward_reference_to_later_step(self):
        equality = {"equals": ["a", "b"]}
        source = {"atom": {"predicate": "R", "args": ["a", "b"]}}
        conclusion = {"atom": {"predicate": "R", "args": ["b", "b"]}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {},
            "relations": {"R": [["a", "a"], ["a", "b"], ["b", "a"], ["b", "b"]]},
            "relation_arities": {"R": 2},
            "premises": [equality, source],
            "conclusion": conclusion,
        }
        proof = {"steps": [
            {"id": "rewrite", "formula": conclusion, "rule": "equality_elim",
             "from": ["eq", "source"]},
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "source", "formula": source, "rule": "premise",
             "premise_index": 1, "from": []},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("unavailable earlier steps", reason)

class EqualityRewriteAssumptionScopeAuditTests(unittest.TestCase):
    def _problem(self):
        equality = {"equals": ["a", "b"]}
        assumption = {"atom": {"predicate": "P", "args": ["a"]}}
        rewritten = {"atom": {"predicate": "P", "args": ["b"]}}
        conclusion = {"implies": [assumption, rewritten]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a", "b"]},
            "premises": [equality],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "open-assumption", "formula": assumption, "rule": "assumption",
             "scope": "rewrite-scope", "from": []},
            {"id": "rewrite-in-scope", "formula": rewritten, "rule": "equality_elim",
             "from": ["eq", "open-assumption"]},
            {"id": "close-scope", "formula": conclusion, "rule": "implication_intro",
             "discharge": "rewrite-scope",
             "from": ["open-assumption", "rewrite-in-scope"]},
        ]
        return expected, steps, rewritten

    def test_equality_elimination_is_valid_inside_active_assumption_scope(self):
        expected, steps, _ = self._problem()
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_rewritten_line_cannot_be_reused_after_its_assumption_scope_closes(self):
        expected, steps, rewritten = self._problem()
        steps.append({
            "id": "reuse-after-close",
            "formula": rewritten,
            "rule": "equality_elim",
            "from": ["eq", "rewrite-in-scope"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)

    def _nested_problem(self):
        equality = {"equals": ["a", "b"]}
        outer = {"atom": {"predicate": "P", "args": ["a"]}}
        inner = {"atom": {"predicate": "Q", "args": ["a"]}}
        rewritten = {"atom": {"predicate": "P", "args": ["b"]}}
        inner_result = {"implies": [inner, rewritten]}
        conclusion = {"implies": [outer, rewritten]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a", "b"], "Q": ["a"]},
            "premises": [equality],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "outer-open", "formula": outer, "rule": "assumption",
             "scope": "outer-scope", "from": []},
            {"id": "inner-open", "formula": inner, "rule": "assumption",
             "scope": "inner-scope", "from": []},
            {"id": "inner-rewrite", "formula": rewritten, "rule": "equality_elim",
             "from": ["eq", "outer-open"]},
            {"id": "inner-close", "formula": inner_result, "rule": "implication_intro",
             "discharge": "inner-scope", "from": ["inner-open", "inner-rewrite"]},
        ]
        return expected, steps, outer, rewritten, inner_result

    def test_parent_scope_remains_visible_after_nested_child_scope_closes(self):
        expected, steps, outer, rewritten, _ = self._nested_problem()
        steps.extend([
            {"id": "parent-rewrite-after-child-close", "formula": rewritten,
             "rule": "equality_elim", "from": ["eq", "outer-open"]},
            {"id": "outer-close", "formula": expected["conclusion"],
             "rule": "implication_intro", "discharge": "outer-scope",
             "from": ["outer-open", "parent-rewrite-after-child-close"]},
        ])
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_child_scope_line_is_not_visible_after_child_closes_inside_parent(self):
        expected, steps, _, rewritten, _ = self._nested_problem()
        steps.append({
            "id": "reuse-child-line",
            "formula": rewritten,
            "rule": "equality_elim",
            "from": ["eq", "inner-rewrite"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)



    def test_inner_discharge_result_remains_parent_scoped_after_parent_closes(self):
        expected, steps, _, _, inner_result = self._nested_problem()
        expected["predicates"]["Q"] = ["a", "b"]
        steps.extend([
            {"id": "outer-rewrite-after-child-close",
             "formula": {"atom": {"predicate": "P", "args": ["b"]}},
             "rule": "equality_elim", "from": ["eq", "outer-open"]},
            {"id": "outer-close", "formula": expected["conclusion"],
             "rule": "implication_intro", "discharge": "outer-scope",
             "from": ["outer-open", "outer-rewrite-after-child-close"]},
            {"id": "reuse-parent-scoped-child-discharge",
             "formula": {"implies": [
                 {"atom": {"predicate": "Q", "args": ["b"]}},
                 {"atom": {"predicate": "P", "args": ["b"]}},
             ]},
             "rule": "equality_elim", "from": ["eq", "inner-close"]},
        ])
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)

    def test_parent_scope_cannot_close_while_child_scope_is_active(self):
        expected, steps, outer, _, _ = self._nested_problem()
        premature_close = {
            "id": "premature-parent-close",
            "formula": {"implies": [
                outer,
                {"atom": {"predicate": "Q", "args": ["a"]}},
            ]},
            "rule": "implication_intro",
            "discharge": "outer-scope",
            "from": ["outer-open", "inner-open"],
        }
        steps.insert(-1, premature_close)
        passed, _ = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)

    def test_closed_sibling_scope_line_is_not_visible_in_next_sibling(self):
        expected, steps, _, rewritten, _ = self._nested_problem()
        sibling = {"atom": {"predicate": "S", "args": ["a"]}}
        expected["predicates"]["S"] = ["a"]
        steps.extend([
            {"id": "sibling-open", "formula": sibling, "rule": "assumption",
             "scope": "sibling-scope", "from": []},
            {"id": "reuse-closed-sibling-line", "formula": rewritten,
             "rule": "equality_elim", "from": ["eq", "inner-rewrite"]},
        ])
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)



    def test_sibling_scopes_can_independently_use_parent_scoped_lines(self):
        expected, steps, _, rewritten, _ = self._nested_problem()
        sibling_s = {"atom": {"predicate": "S", "args": ["a"]}}
        sibling_t = {"atom": {"predicate": "T", "args": ["a"]}}
        rewritten_s = {"atom": {"predicate": "S", "args": ["b"]}}
        rewritten_t = {"atom": {"predicate": "T", "args": ["b"]}}
        expected["predicates"].update({"S": ["a", "b"], "T": ["a", "b"]})
        steps.extend([
            {"id": "sibling-s-open", "formula": sibling_s, "rule": "assumption",
             "scope": "sibling-s-scope", "from": []},
            {"id": "sibling-s-rewrite", "formula": rewritten_s,
             "rule": "equality_elim", "from": ["eq", "sibling-s-open"]},
            {"id": "sibling-s-close",
             "formula": {"implies": [sibling_s, rewritten_s]},
             "rule": "implication_intro", "discharge": "sibling-s-scope",
             "from": ["sibling-s-open", "sibling-s-rewrite"]},
            {"id": "sibling-t-open", "formula": sibling_t, "rule": "assumption",
             "scope": "sibling-t-scope", "from": []},
            {"id": "sibling-t-rewrite", "formula": rewritten_t,
             "rule": "equality_elim", "from": ["eq", "sibling-t-open"]},
            {"id": "sibling-t-close",
             "formula": {"implies": [sibling_t, rewritten_t]},
             "rule": "implication_intro", "discharge": "sibling-t-scope",
             "from": ["sibling-t-open", "sibling-t-rewrite"]},
            {"id": "parent-rewrite-after-both-siblings", "formula": rewritten,
             "rule": "equality_elim", "from": ["eq", "outer-open"]},
            {"id": "outer-close-after-both-siblings",
             "formula": expected["conclusion"], "rule": "implication_intro",
             "discharge": "outer-scope",
             "from": ["outer-open", "parent-rewrite-after-both-siblings"]},
        ])
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_closed_first_sibling_line_cannot_be_reused_in_second_sibling(self):
        expected, steps, _, _, _ = self._nested_problem()
        sibling_s = {"atom": {"predicate": "S", "args": ["a"]}}
        sibling_t = {"atom": {"predicate": "T", "args": ["a"]}}
        rewritten_s = {"atom": {"predicate": "S", "args": ["b"]}}
        expected["predicates"].update({"S": ["a", "b"], "T": ["a"]})
        steps.extend([
            {"id": "sibling-s-open", "formula": sibling_s, "rule": "assumption",
             "scope": "sibling-s-scope", "from": []},
            {"id": "sibling-s-rewrite", "formula": rewritten_s,
             "rule": "equality_elim", "from": ["eq", "sibling-s-open"]},
            {"id": "sibling-s-close",
             "formula": {"implies": [sibling_s, rewritten_s]},
             "rule": "implication_intro", "discharge": "sibling-s-scope",
             "from": ["sibling-s-open", "sibling-s-rewrite"]},
            {"id": "sibling-t-open", "formula": sibling_t, "rule": "assumption",
             "scope": "sibling-t-scope", "from": []},
            {"id": "reuse-first-sibling-line-in-second",
             "formula": sibling_s, "rule": "equality_elim",
             "from": ["eq", "sibling-s-rewrite"]},
        ])
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)


    def test_sibling_discharge_result_is_available_in_parent_scope(self):
        expected, steps, _, rewritten, _ = self._nested_problem()
        sibling = {"atom": {"predicate": "S", "args": ["a"]}}
        sibling_rewritten = {"atom": {"predicate": "S", "args": ["b"]}}
        sibling_discharge = {"implies": [sibling, sibling_rewritten]}
        sibling_rewritten_again = {"implies": [sibling_rewritten, sibling_rewritten]}
        expected["predicates"]["S"] = ["a", "b"]
        steps.extend([
            {"id": "sibling-open", "formula": sibling, "rule": "assumption",
             "scope": "sibling-scope", "from": []},
            {"id": "sibling-rewrite", "formula": sibling_rewritten,
             "rule": "equality_elim", "from": ["eq", "sibling-open"]},
            {"id": "sibling-close", "formula": sibling_discharge,
             "rule": "implication_intro", "discharge": "sibling-scope",
             "from": ["sibling-open", "sibling-rewrite"]},
            {"id": "rewrite-sibling-discharge-in-parent",
             "formula": sibling_rewritten_again, "rule": "equality_elim",
             "from": ["eq", "sibling-close"]},
            {"id": "parent-rewrite", "formula": rewritten,
             "rule": "equality_elim", "from": ["eq", "outer-open"]},
            {"id": "outer-close", "formula": expected["conclusion"],
             "rule": "implication_intro", "discharge": "outer-scope",
             "from": ["outer-open", "parent-rewrite"]},
        ])
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_sibling_discharge_result_cannot_escape_parent_scope(self):
        expected, steps, _, rewritten, _ = self._nested_problem()
        sibling = {"atom": {"predicate": "S", "args": ["a"]}}
        sibling_rewritten = {"atom": {"predicate": "S", "args": ["b"]}}
        sibling_discharge = {"implies": [sibling, sibling_rewritten]}
        expected["predicates"]["S"] = ["a", "b"]
        steps.extend([
            {"id": "sibling-open", "formula": sibling, "rule": "assumption",
             "scope": "sibling-scope", "from": []},
            {"id": "sibling-rewrite", "formula": sibling_rewritten,
             "rule": "equality_elim", "from": ["eq", "sibling-open"]},
            {"id": "sibling-close", "formula": sibling_discharge,
             "rule": "implication_intro", "discharge": "sibling-scope",
             "from": ["sibling-open", "sibling-rewrite"]},
            {"id": "parent-rewrite", "formula": rewritten,
             "rule": "equality_elim", "from": ["eq", "outer-open"]},
            {"id": "outer-close", "formula": expected["conclusion"],
             "rule": "implication_intro", "discharge": "outer-scope",
             "from": ["outer-open", "parent-rewrite"]},
            {"id": "reuse-sibling-discharge-after-parent-close",
             "formula": {"implies": [sibling_rewritten, sibling_rewritten]},
             "rule": "equality_elim", "from": ["eq", "sibling-close"]},
        ])
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)


    def test_nested_discharge_inside_sibling_remains_available_until_sibling_closes(self):
        expected, steps, _, rewritten, _ = self._nested_problem()
        sibling = {"atom": {"predicate": "S", "args": ["a"]}}
        nested = {"atom": {"predicate": "Q", "args": ["a"]}}
        nested_rewritten = {"atom": {"predicate": "Q", "args": ["b"]}}
        nested_result = {"implies": [nested, nested_rewritten]}
        sibling_result = {"implies": [sibling, nested_result]}
        expected["predicates"].update({"Q": ["a", "b"], "S": ["a"]})
        steps.extend([
            {"id": "sibling-open", "formula": sibling, "rule": "assumption",
             "scope": "sibling-scope", "from": []},
            {"id": "nested-open", "formula": nested, "rule": "assumption",
             "scope": "nested-scope", "from": []},
            {"id": "nested-rewrite", "formula": nested_rewritten,
             "rule": "equality_elim", "from": ["eq", "nested-open"]},
            {"id": "nested-close", "formula": nested_result,
             "rule": "implication_intro", "discharge": "nested-scope",
             "from": ["nested-open", "nested-rewrite"]},
            {"id": "sibling-close", "formula": sibling_result,
             "rule": "implication_intro", "discharge": "sibling-scope",
             "from": ["sibling-open", "nested-close"]},
            {"id": "parent-rewrite", "formula": rewritten,
             "rule": "equality_elim", "from": ["eq", "outer-open"]},
            {"id": "outer-close", "formula": expected["conclusion"],
             "rule": "implication_intro", "discharge": "outer-scope",
             "from": ["outer-open", "parent-rewrite"]},
        ])
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_nested_child_line_is_not_visible_after_child_closes_inside_sibling(self):
        expected, steps, _, rewritten, _ = self._nested_problem()
        sibling = {"atom": {"predicate": "S", "args": ["a"]}}
        nested = {"atom": {"predicate": "Q", "args": ["a"]}}
        nested_rewritten = {"atom": {"predicate": "Q", "args": ["b"]}}
        expected["predicates"].update({"Q": ["a", "b"], "S": ["a"]})
        steps.extend([
            {"id": "sibling-open", "formula": sibling, "rule": "assumption",
             "scope": "sibling-scope", "from": []},
            {"id": "nested-open", "formula": nested, "rule": "assumption",
             "scope": "nested-scope", "from": []},
            {"id": "nested-rewrite", "formula": nested_rewritten,
             "rule": "equality_elim", "from": ["eq", "nested-open"]},
            {"id": "nested-close", "formula": {"implies": [nested, nested_rewritten]},
             "rule": "implication_intro", "discharge": "nested-scope",
             "from": ["nested-open", "nested-rewrite"]},
            {"id": "reuse-nested-line-after-child-close", "formula": rewritten,
             "rule": "equality_elim", "from": ["eq", "nested-rewrite"]},
        ])
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)


    def test_middle_scope_cannot_close_while_grandchild_scope_is_active(self):
        expected, base_steps, outer, _, _ = self._nested_problem()
        steps = base_steps[:2]
        middle = {"atom": {"predicate": "S", "args": ["a"]}}
        grandchild = {"atom": {"predicate": "T", "args": ["a"]}}
        grandchild_rewritten = {"atom": {"predicate": "T", "args": ["b"]}}
        expected["predicates"].update({"S": ["a"], "T": ["a", "b"]})
        steps.extend([
            {"id": "middle-open", "formula": middle, "rule": "assumption",
             "scope": "middle-scope", "from": []},
            {"id": "grandchild-open", "formula": grandchild, "rule": "assumption",
             "scope": "grandchild-scope", "from": []},
            {"id": "grandchild-rewrite", "formula": grandchild_rewritten,
             "rule": "equality_elim", "from": ["eq", "grandchild-open"]},
            {"id": "premature-middle-close",
             "formula": {"implies": [middle, grandchild_rewritten]},
             "rule": "implication_intro", "discharge": "middle-scope",
             "from": ["middle-open", "grandchild-rewrite"]},
        ])
        passed, _ = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)

    def test_three_level_scope_chain_closes_from_inner_to_outer(self):
        expected, base_steps, _, rewritten, _ = self._nested_problem()
        steps = base_steps[:2]
        middle = {"atom": {"predicate": "S", "args": ["a"]}}
        grandchild = {"atom": {"predicate": "T", "args": ["a"]}}
        grandchild_rewritten = {"atom": {"predicate": "T", "args": ["b"]}}
        grandchild_result = {"implies": [grandchild, grandchild_rewritten]}
        middle_result = {"implies": [middle, grandchild_result]}
        expected["predicates"].update({"S": ["a"], "T": ["a", "b"]})
        steps.extend([
            {"id": "middle-open", "formula": middle, "rule": "assumption",
             "scope": "middle-scope", "from": []},
            {"id": "grandchild-open", "formula": grandchild, "rule": "assumption",
             "scope": "grandchild-scope", "from": []},
            {"id": "grandchild-rewrite", "formula": grandchild_rewritten,
             "rule": "equality_elim", "from": ["eq", "grandchild-open"]},
            {"id": "grandchild-close", "formula": grandchild_result,
             "rule": "implication_intro", "discharge": "grandchild-scope",
             "from": ["grandchild-open", "grandchild-rewrite"]},
            {"id": "middle-close", "formula": middle_result,
             "rule": "implication_intro", "discharge": "middle-scope",
             "from": ["middle-open", "grandchild-close"]},
            {"id": "parent-rewrite", "formula": rewritten,
             "rule": "equality_elim", "from": ["eq", "outer-open"]},
            {"id": "outer-close", "formula": expected["conclusion"],
             "rule": "implication_intro", "discharge": "outer-scope",
             "from": ["outer-open", "parent-rewrite"]},
        ])
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)


    def test_eight_nested_assumption_scopes_are_accepted_at_depth_limit(self):
        depth = 8
        domain = ["a", "b"]
        predicates = {f"P{i}": ["a", "b"] for i in range(depth)}
        equality = {"equals": ["a", "b"]}
        assumptions = [
            {"atom": {"predicate": f"P{i}", "args": ["a"]}}
            for i in range(depth)
        ]
        rewritten = {"atom": {"predicate": f"P{depth - 1}", "args": ["b"]}}
        conclusion = {"implies": [assumptions[-1], rewritten]}
        for formula in reversed(assumptions[:-1]):
            conclusion = {"implies": [formula, conclusion]}
        expected = {
            "domain": domain, "predicates": predicates,
            "premises": [equality], "conclusion": conclusion,
        }
        steps = [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
        ]
        for index, formula in enumerate(assumptions):
            steps.append({
                "id": f"scope-{index}-open", "formula": formula,
                "rule": "assumption", "scope": f"scope-{index}", "from": [],
            })
        steps.append({
            "id": "deepest-rewrite", "formula": rewritten,
            "rule": "equality_elim",
            "from": ["eq", f"scope-{depth - 1}-open"],
        })
        branch_id = "deepest-rewrite"
        for index in reversed(range(depth)):
            if index == depth - 1:
                branch_formula = rewritten
            else:
                branch_formula = steps[-1]["formula"]
            discharged = {"implies": [assumptions[index], branch_formula]}
            close_id = f"scope-{index}-close"
            steps.append({
                "id": close_id, "formula": discharged,
                "rule": "implication_intro", "discharge": f"scope-{index}",
                "from": [f"scope-{index}-open", branch_id],
            })
            branch_id = close_id
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_ninth_nested_assumption_scope_is_rejected(self):
        depth = 9
        domain = ["a"]
        predicates = {f"P{i}": ["a"] for i in range(depth)}
        equality = {"equals": ["a", "a"]}
        assumptions = [
            {"atom": {"predicate": f"P{i}", "args": ["a"]}}
            for i in range(depth)
        ]
        expected = {
            "domain": domain, "predicates": predicates,
            "premises": [equality], "conclusion": assumptions[0],
        }
        steps = [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
        ]
        for index, formula in enumerate(assumptions):
            steps.append({
                "id": f"scope-{index}-open", "formula": formula,
                "rule": "assumption", "scope": f"scope-{index}", "from": [],
            })
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("invalid 'assumption' derivation", reason)

    def test_closed_predicate_assumption_scope_identifier_cannot_be_reused(self):
        expected, steps, _, _, _ = self._nested_problem()
        first = {"atom": {"predicate": "S", "args": ["a"]}}
        rewritten = {"atom": {"predicate": "S", "args": ["b"]}}
        second = {"atom": {"predicate": "T", "args": ["a"]}}
        expected["predicates"].update({"S": ["a", "b"], "T": ["a"]})
        steps.extend([
            {"id": "single-use-open", "formula": first, "rule": "assumption",
             "scope": "single-use", "from": []},
            {"id": "single-use-rewrite", "formula": rewritten,
             "rule": "equality_elim", "from": ["eq", "single-use-open"]},
            {"id": "single-use-close",
             "formula": {"implies": [first, rewritten]},
             "rule": "implication_intro", "discharge": "single-use",
             "from": ["single-use-open", "single-use-rewrite"]},
            {"id": "single-use-reopen", "formula": second, "rule": "assumption",
             "scope": "single-use", "from": []},
        ])
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("invalid 'assumption' derivation", reason)


    def test_active_predicate_assumption_scope_identifier_cannot_be_reused(self):
        expected, steps, _, _, _ = self._nested_problem()
        expected["predicates"]["S"] = ["a"]
        steps.append({
            "id": "duplicate-active-scope",
            "formula": {"atom": {"predicate": "S", "args": ["a"]}},
            "rule": "assumption", "scope": "outer-scope", "from": [],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("invalid 'assumption' derivation", reason)

    def test_blank_predicate_assumption_scope_identifier_is_rejected(self):
        expected, steps, _, _, _ = self._nested_problem()
        expected["predicates"]["S"] = ["a"]
        steps.append({
            "id": "blank-scope",
            "formula": {"atom": {"predicate": "S", "args": ["a"]}},
            "rule": "assumption", "scope": "   ", "from": [],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("invalid 'assumption' derivation", reason)


    def test_duplicate_predicate_proof_step_identifier_is_rejected(self):
        expected, steps, _, _, _ = self._nested_problem()
        steps.append({
            "id": "eq", "formula": expected["premises"][0],
            "rule": "premise", "premise_index": 0, "from": [],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("duplicate predicate proof step id", reason)

    def test_predicate_proof_cannot_reference_a_future_step(self):
        expected, steps, _, _, _ = self._nested_problem()
        steps.append({
            "id": "future-reference", "formula": expected["premises"][0],
            "rule": "equality_elim", "from": ["eq", "declared-later"],
        })
        steps.append({
            "id": "declared-later", "formula": expected["premises"][0],
            "rule": "premise", "premise_index": 0, "from": [],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("duplicate or unavailable earlier steps", reason)

    def test_predicate_proof_rejects_duplicate_references_in_one_step(self):
        expected, steps, _, _, _ = self._nested_problem()
        steps.append({
            "id": "duplicate-reference", "formula": expected["premises"][0],
            "rule": "equality_elim", "from": ["eq", "eq"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("duplicate or unavailable earlier steps", reason)


    def test_predicate_proof_rejects_blank_step_identifier(self):
        expected, steps, _, _, _ = self._nested_problem()
        steps.append({
            "id": "   ", "formula": expected["conclusion"],
            "rule": "premise", "premise_index": 0, "from": [],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("requires a non-empty id", reason)

    def test_predicate_proof_accepts_exactly_128_steps(self):
        equality = {"equals": ["a", "a"]}
        expected = {
            "domain": ["a", "b"], "predicates": {},
            "premises": [{"equals": ["a", "b"]}],
            "conclusion": equality,
        }
        steps = [
            {"id": f"identity-{index}", "formula": equality,
             "rule": "equality_intro", "term": "a", "from": []}
            for index in range(128)
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_predicate_proof_rejects_129_steps(self):
        expected = {
            "domain": ["a"], "predicates": {},
            "premises": [{"equals": ["a", "a"]}],
            "conclusion": {"equals": ["a", "a"]},
        }
        passed, reason = _verify_predicate_proof(
            expected, {"steps": [{} for _ in range(129)]}
        )
        self.assertFalse(passed)
        self.assertIn("128-step limit", reason)



class PredicatePremiseIndexValidationTests(unittest.TestCase):
    def setUp(self):
        self.premise = {"atom": {"predicate": "P", "args": ["a"]}}
        self.expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [self.premise],
            "conclusion": self.premise,
        }

    def verify_index(self, index):
        proof = {"steps": [{
            "id": "premise",
            "formula": self.premise,
            "rule": "premise",
            "premise_index": index,
            "from": [],
        }]}
        return _verify_predicate_proof(self.expected, proof)

    def test_boolean_premise_index_is_not_accepted_as_integer_zero(self):
        passed, reason = self.verify_index(False)
        self.assertFalse(passed)
        self.assertIn("invalid 'premise' derivation", reason)

    def test_negative_premise_index_is_rejected(self):
        passed, reason = self.verify_index(-1)
        self.assertFalse(passed)
        self.assertIn("invalid 'premise' derivation", reason)

    def test_out_of_range_premise_index_is_rejected(self):
        passed, reason = self.verify_index(1)
        self.assertFalse(passed)
        self.assertIn("invalid 'premise' derivation", reason)

    def test_string_premise_index_is_not_coerced_to_integer(self):
        passed, reason = self.verify_index("0")
        self.assertFalse(passed)
        self.assertIn("invalid 'premise' derivation", reason)

    def test_exact_integer_premise_index_is_accepted(self):
        passed, reason = self.verify_index(0)
        self.assertTrue(passed, reason)


class PredicateProofReferenceShapeValidationTests(unittest.TestCase):
    def setUp(self):
        self.formula = {"atom": {"predicate": "P", "args": ["a"]}}
        self.expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [self.formula],
            "conclusion": self.formula,
        }

    def verify_refs(self, refs):
        proof = {"steps": [{
            "id": "premise",
            "formula": self.formula,
            "rule": "premise",
            "premise_index": 0,
            "from": refs,
        }]}
        return _verify_predicate_proof(self.expected, proof)

    def test_missing_from_field_is_rejected(self):
        proof = {"steps": [{
            "id": "premise", "formula": self.formula,
            "rule": "premise", "premise_index": 0,
        }]}
        passed, reason = _verify_predicate_proof(self.expected, proof)
        self.assertFalse(passed)
        self.assertIn("requires a from list", reason)

    def test_non_list_from_field_is_rejected(self):
        for refs in ("premise", None, 0, {}):
            with self.subTest(refs=refs):
                passed, reason = self.verify_refs(refs)
                self.assertFalse(passed)
                self.assertIn("requires a from list", reason)

    def test_non_string_reference_is_rejected(self):
        for refs in ([0], [None], [True], [{}]):
            with self.subTest(refs=refs):
                passed, reason = self.verify_refs(refs)
                self.assertFalse(passed)
                self.assertIn("requires a from list", reason)

    def test_self_reference_is_rejected_as_unavailable(self):
        passed, reason = self.verify_refs(["premise"])
        self.assertFalse(passed)
        self.assertIn("duplicate or unavailable earlier steps", reason)

    def test_unknown_reference_is_rejected(self):
        passed, reason = self.verify_refs(["missing"])
        self.assertFalse(passed)
        self.assertIn("duplicate or unavailable earlier steps", reason)

    def test_empty_reference_list_remains_valid_for_premise(self):
        passed, reason = self.verify_refs([])
        self.assertTrue(passed, reason)


class PredicateComposedInferenceChainTests(unittest.TestCase):
    def setUp(self):
        self.p = {"atom": {"predicate": "P", "args": ["a"]}}
        self.q = {"atom": {"predicate": "Q", "args": ["a"]}}
        self.r = {"atom": {"predicate": "R", "args": ["a"]}}
        self.p_and_q = {"and": [self.p, self.q]}
        self.q_or_r = {"or": [self.q, self.r]}
        self.expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"], "R": []},
            "premises": [self.p, self.q],
            "conclusion": self.q_or_r,
        }

    def verify(self, steps):
        return _verify_predicate_proof(self.expected, {"steps": steps})

    def base_steps(self):
        return [
            {"id": "p", "formula": self.p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "q", "formula": self.q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "pq", "formula": self.p_and_q, "rule": "and_intro",
             "from": ["p", "q"]},
            {"id": "extract-q", "formula": self.q, "rule": "and_elim",
             "from": ["pq"]},
            {"id": "q-or-r", "formula": self.q_or_r, "rule": "or_intro",
             "from": ["extract-q"]},
        ]

    def test_valid_premise_conjunction_elimination_disjunction_chain(self):
        passed, reason = self.verify(self.base_steps())
        self.assertTrue(passed, reason)

    def test_chain_rejects_conjunction_with_unproved_component(self):
        steps = self.base_steps()
        steps[2]["formula"] = {"and": [self.p, self.r]}
        passed, reason = self.verify(steps)
        self.assertFalse(passed)
        self.assertIn("invalid 'and_intro' derivation", reason)

    def test_chain_rejects_elimination_of_non_conjunct(self):
        steps = self.base_steps()
        steps[3]["formula"] = self.r
        passed, reason = self.verify(steps)
        self.assertFalse(passed)
        self.assertIn("invalid 'and_elim' derivation", reason)

    def test_chain_rejects_disjunction_that_omits_derived_formula(self):
        steps = self.base_steps()
        steps[4]["formula"] = {"or": [self.p, self.r]}
        passed, reason = self.verify(steps)
        self.assertFalse(passed)
        self.assertIn("invalid 'or_intro' derivation", reason)

class PredicateQuantifierEqualityCompositionTests(unittest.TestCase):
    def setUp(self):
        self.universal = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "P", "args": ["x"]}
        }}}
        self.equality = {"equals": ["a", "b"]}
        self.pa = {"atom": {"predicate": "P", "args": ["a"]}}
        self.pb = {"atom": {"predicate": "P", "args": ["b"]}}
        self.target = {"exists": {"var": "y", "formula": {
            "atom": {"predicate": "P", "args": ["y"]}
        }}}
        self.expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a", "b"], "Q": []},
            "premises": [self.universal, self.equality],
            "conclusion": self.target,
        }

    def proof(self, equality_result=None):
        return {"steps": [
            {"id": "universal", "formula": self.universal,
             "rule": "premise", "premise_index": 0, "from": []},
            {"id": "equality", "formula": self.equality,
             "rule": "premise", "premise_index": 1, "from": []},
            {"id": "instantiate", "formula": self.pa,
             "rule": "forall_elim", "individual": "a", "from": ["universal"]},
            {"id": "substitute", "formula": equality_result or self.pb,
             "rule": "equality_elim", "from": ["equality", "instantiate"]},
            {"id": "existential", "formula": self.target,
             "rule": "exists_intro", "individual": "b", "from": ["substitute"]},
        ]}

    def test_universal_elimination_equality_substitution_existential_intro_chain(self):
        passed, reason = _verify_predicate_proof(self.expected, self.proof())
        self.assertTrue(passed, reason)

    def test_quantifier_equality_chain_rejects_unrelated_predicate(self):
        unrelated = {"atom": {"predicate": "Q", "args": ["b"]}}
        passed, reason = _verify_predicate_proof(
            self.expected, self.proof(equality_result=unrelated)
        )
        self.assertFalse(passed)
        self.assertIn("invalid 'equality_elim' derivation", reason)

    def test_quantifier_equality_chain_rejects_wrong_existential_witness(self):
        wrong_target = {"exists": {"var": "y", "formula": {
            "atom": {"predicate": "Q", "args": ["y"]}
        }}}
        expected = dict(self.expected, conclusion=wrong_target)
        steps = self.proof()["steps"]
        steps[-1]["formula"] = wrong_target
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("invalid 'exists_intro' derivation", reason)

class PredicateUniversalIntroductionFreshnessTests(unittest.TestCase):
    def setUp(self):
        self.universal_x = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "P", "args": ["x"]}
        }}}
        self.universal_y = {"forall": {"var": "y", "formula": {
            "atom": {"predicate": "P", "args": ["y"]}
        }}}
        self.pb = {"atom": {"predicate": "P", "args": ["b"]}}
        self.pa = {"atom": {"predicate": "P", "args": ["a"]}}
        self.base = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a", "b"]},
            "premises": [self.universal_x],
            "conclusion": self.universal_y,
        }

    def test_universal_intro_accepts_fresh_individual_from_universal_elimination(self):
        steps = [
            {"id": "all-x", "formula": self.universal_x,
             "rule": "premise", "premise_index": 0, "from": []},
            {"id": "instance-b", "formula": self.pb,
             "rule": "forall_elim", "individual": "b", "from": ["all-x"]},
            {"id": "all-y", "formula": self.universal_y,
             "rule": "forall_intro", "individual": "b", "variable": "y",
             "from": ["instance-b"]},
        ]
        passed, reason = _verify_predicate_proof(self.base, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_universal_intro_rejects_individual_named_in_a_premise(self):
        expected = dict(self.base, premises=[self.pa])
        steps = [
            {"id": "p-a", "formula": self.pa,
             "rule": "premise", "premise_index": 0, "from": []},
            {"id": "all-y", "formula": self.universal_y,
             "rule": "forall_intro", "individual": "a", "variable": "y",
             "from": ["p-a"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("invalid 'forall_intro' derivation", reason)

    def test_universal_intro_rejects_individual_in_undischarged_assumption(self):
        assumption = {"atom": {"predicate": "P", "args": ["b"]}}
        expected = dict(self.base, premises=[self.universal_x], conclusion=self.universal_y)
        steps = [
            {"id": "all-x", "formula": self.universal_x,
             "rule": "premise", "premise_index": 0, "from": []},
            {"id": "assume", "formula": assumption,
             "rule": "assumption", "scope": "scope-b", "from": []},
            {"id": "generalized", "formula": self.universal_y,
             "rule": "forall_intro", "individual": "b", "variable": "y",
             "from": ["assume"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("invalid 'forall_intro' derivation", reason)

class PredicateUniversalIntroductionDischargeTests(unittest.TestCase):
    def setUp(self):
        self.p_b = {"atom": {"predicate": "P", "args": ["b"]}}
        self.q_b = {"atom": {"predicate": "Q", "args": ["b"]}}
        self.r_b = {"atom": {"predicate": "R", "args": ["b"]}}
        self.r_all = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "R", "args": ["x"]}
        }}}
        self.expected_base = {
            "domain": ["a", "b"],
            "predicates": {"P": ["b"], "Q": ["b"], "R": ["b"]},
            "premises": [self.r_all],
        }

    def test_universal_intro_accepts_individual_after_its_assumption_is_discharged(self):
        disjunction = {"or": [self.p_b, self.q_b]}
        implication = {"implies": [self.p_b, disjunction]}
        conclusion = {"forall": {"var": "y", "formula": {
            "implies": [
                {"atom": {"predicate": "P", "args": ["y"]}},
                {"or": [
                    {"atom": {"predicate": "P", "args": ["y"]}},
                    {"atom": {"predicate": "Q", "args": ["y"]}},
                ]},
            ]
        }}}
        expected = dict(self.expected_base, conclusion=conclusion)
        steps = [
            {"id": "r-all", "formula": self.r_all, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "assume-pb", "formula": self.p_b, "rule": "assumption",
             "scope": "scope-p", "from": []},
            {"id": "p-or-q", "formula": disjunction, "rule": "or_intro",
             "from": ["assume-pb"]},
            {"id": "p-implies-p-or-q", "formula": implication,
             "rule": "implication_intro", "discharge": "scope-p",
             "from": ["assume-pb", "p-or-q"]},
            {"id": "generalized", "formula": conclusion, "rule": "forall_intro",
             "individual": "b", "variable": "y", "from": ["p-implies-p-or-q"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_universal_intro_rejects_after_inner_but_not_outer_assumption_is_discharged(self):
        q_or_r = {"or": [self.q_b, self.r_b]}
        inner_implication = {"implies": [self.q_b, q_or_r]}
        generalized = {"forall": {"var": "y", "formula": {
            "implies": [
                {"atom": {"predicate": "Q", "args": ["y"]}},
                {"or": [
                    {"atom": {"predicate": "Q", "args": ["y"]}},
                    {"atom": {"predicate": "R", "args": ["y"]}},
                ]},
            ]
        }}}
        expected = dict(self.expected_base, conclusion=generalized)
        steps = [
            {"id": "r-all", "formula": self.r_all, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "outer-p", "formula": self.p_b, "rule": "assumption",
             "scope": "outer-p", "from": []},
            {"id": "inner-q", "formula": self.q_b, "rule": "assumption",
             "scope": "inner-q", "from": []},
            {"id": "q-or-r", "formula": q_or_r, "rule": "or_intro",
             "from": ["inner-q"]},
            {"id": "q-implies-q-or-r", "formula": inner_implication,
             "rule": "implication_intro", "discharge": "inner-q",
             "from": ["inner-q", "q-or-r"]},
            {"id": "generalized", "formula": generalized, "rule": "forall_intro",
             "individual": "b", "variable": "y", "from": ["q-implies-q-or-r"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("invalid 'forall_intro' derivation", reason)



class PredicateUniversalIntroductionVariableFreshnessTests(unittest.TestCase):
    def setUp(self):
        self.r_all = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "R", "args": ["x"]}
        }}}
        self.r_b = {"atom": {"predicate": "R", "args": ["b"]}}
        self.r_y = {"forall": {"var": "y", "formula": {
            "atom": {"predicate": "R", "args": ["y"]}
        }}}

    def test_universal_intro_rejects_variable_free_in_undischarged_assumption(self):
        assumption = {"atom": {"predicate": "P", "args": ["y"]}}
        expected = {
            "domain": ["a", "b", "y"],
            "predicates": {"R": ["a", "b", "y"], "P": ["a", "b", "y"]},
            "premises": [self.r_all],
            "conclusion": self.r_y,
        }
        steps = [
            {"id": "r-all", "formula": self.r_all, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "assume-p-y", "formula": assumption, "rule": "assumption",
             "scope": "assumption-p-y", "from": []},
            {"id": "r-b", "formula": self.r_b, "rule": "forall_elim",
             "individual": "b", "from": ["r-all"]},
            {"id": "all-y-r", "formula": self.r_y, "rule": "forall_intro",
             "individual": "b", "variable": "y", "from": ["r-b"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("invalid 'forall_intro' derivation", reason)

    def test_universal_intro_ignores_bound_variable_in_undischarged_assumption(self):
        assumption = {"forall": {"var": "y", "formula": {
            "atom": {"predicate": "P", "args": ["y"]}
        }}}
        implication = {"implies": [assumption, self.r_y]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"R": ["a", "b"], "P": ["a", "b"]},
            "premises": [self.r_all],
            "conclusion": implication,
        }
        steps = [
            {"id": "r-all", "formula": self.r_all, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "assume-all-p", "formula": assumption, "rule": "assumption",
             "scope": "assumption-all-p", "from": []},
            {"id": "r-b", "formula": self.r_b, "rule": "forall_elim",
             "individual": "b", "from": ["r-all"]},
            {"id": "all-y-r", "formula": self.r_y, "rule": "forall_intro",
             "individual": "b", "variable": "y", "from": ["r-b"]},
            {"id": "implication", "formula": implication,
             "rule": "implication_intro", "discharge": "assumption-all-p",
             "from": ["assume-all-p", "all-y-r"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)


class PredicateExistentialWitnessFreshnessTests(unittest.TestCase):
    @staticmethod
    def _atom(predicate, term):
        return {"atom": {"predicate": predicate, "args": [term]}}

    def test_existential_witness_cannot_be_reused_after_scope_discharge(self):
        p_x = self._atom("P", "x")
        q_x = self._atom("Q", "x")
        p_w = self._atom("P", "w")
        q_w = self._atom("Q", "w")
        r_a = self._atom("R", "a")
        exists_p = {"exists": {"var": "x", "formula": p_x}}
        exists_q = {"exists": {"var": "x", "formula": q_x}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["b"], "R": ["a"]},
            "premises": [exists_p, exists_q, r_a],
            "conclusion": r_a,
        }
        combined = {"and": [p_w, r_a]}
        steps = [
            {"id": "prem-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "prem-q", "formula": exists_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "prem-r", "formula": r_a, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "open-first", "formula": p_w, "rule": "exists_assumption",
             "witness": "w", "scope": "first-witness", "from": ["prem-p"]},
            {"id": "combine", "formula": combined, "rule": "and_intro",
             "from": ["open-first", "prem-r"]},
            {"id": "recover-r", "formula": r_a, "rule": "and_elim",
             "from": ["combine"]},
            {"id": "close-first", "formula": r_a, "rule": "exists_elim",
             "discharge": "first-witness", "from": ["prem-p", "recover-r"]},
            {"id": "reuse-w", "formula": q_w, "rule": "exists_assumption",
             "witness": "w", "scope": "second-witness", "from": ["prem-q"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("invalid 'exists_assumption' derivation", reason)

    def test_existential_witness_must_not_be_a_domain_individual(self):
        p_x = self._atom("P", "x")
        p_a = self._atom("P", "a")
        exists_p = {"exists": {"var": "x", "formula": p_x}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"]},
            "premises": [exists_p],
            "conclusion": p_a,
        }
        steps = [
            {"id": "prem-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "open-a", "formula": p_a, "rule": "exists_assumption",
             "witness": "a", "scope": "domain-witness", "from": ["prem-p"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("invalid 'exists_assumption' derivation", reason)

class PredicateExistentialWitnessShadowingTests(unittest.TestCase):
    @staticmethod
    def _atom(predicate, *terms):
        return {"atom": {"predicate": predicate, "args": list(terms)}}

    def test_witness_name_may_shadow_a_bound_variable_in_outer_assumption(self):
        q_x = self._atom("Q", "x")
        r_a = self._atom("R", "a")
        exists_q = {"exists": {"var": "x", "formula": q_x}}
        outer_assumption = {"forall": {"var": "x", "formula": self._atom("P", "x")}}
        conclusion = {"implies": [outer_assumption, r_a]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"Q": ["a"], "P": ["a", "b"], "R": ["a"]},
            "premises": [exists_q, r_a],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "exists-q", "formula": exists_q, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "open-outer", "formula": outer_assumption, "rule": "assumption",
             "scope": "outer-scope", "from": []},
            {"id": "open-witness-x", "formula": q_x, "rule": "exists_assumption",
             "witness": "x", "scope": "witness-scope", "from": ["exists-q"]},
            {"id": "r-inside-witness", "formula": r_a, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "close-witness", "formula": r_a, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["exists-q", "r-inside-witness"]},
            {"id": "close-outer", "formula": conclusion, "rule": "implication_intro",
             "discharge": "outer-scope", "from": ["open-outer", "close-witness"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_witness_substitution_renames_a_conflicting_inner_binder(self):
        source_body = {"forall": {"var": "x", "formula": self._atom("S", "x", "y")}}
        exists_source = {"exists": {"var": "y", "formula": source_body}}
        witness_instance = {"forall": {"var": "_origin_alpha_0",
            "formula": self._atom("S", "_origin_alpha_0", "x")}}
        r_a = self._atom("R", "a")
        expected = {
            "domain": ["a", "b"],
            "predicates": {"R": ["a"]},
            "relations": {"S": []},
            "relation_arities": {"S": 2},
            "premises": [exists_source, r_a],
            "conclusion": r_a,
        }
        steps = [
            {"id": "exists-source", "formula": exists_source, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "open-x", "formula": witness_instance, "rule": "exists_assumption",
             "witness": "x", "scope": "x-scope", "from": ["exists-source"]},
            {"id": "r-under-x", "formula": r_a, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "close-x", "formula": r_a, "rule": "exists_elim",
             "discharge": "x-scope", "from": ["exists-source", "r-under-x"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

class PredicateMixedQuantifierCompositionTests(unittest.TestCase):
    @staticmethod
    def _atom(predicate, term):
        return {"atom": {"predicate": predicate, "args": [term]}}

    def test_existential_to_universal_elimination_and_existential_intro_chain(self):
        p_x, q_x = self._atom("P", "x"), self._atom("Q", "x")
        p_w, q_w = self._atom("P", "w"), self._atom("Q", "w")
        exists_p = {"exists": {"var": "x", "formula": p_x}}
        universal_rule = {"forall": {"var": "y", "formula": {
            "implies": [self._atom("P", "y"), self._atom("Q", "y")]
        }}}
        exists_q = {"exists": {"var": "z", "formula": self._atom("Q", "z")}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["a"]},
            "premises": [exists_p, universal_rule],
            "conclusion": exists_q,
        }
        steps = [
            {"id": "prem-exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "prem-universal-rule", "formula": universal_rule, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "open-witness", "formula": p_w, "rule": "exists_assumption",
             "witness": "w", "scope": "p-witness-scope", "from": ["prem-exists-p"]},
            {"id": "instantiate-rule", "formula": {"implies": [p_w, q_w]},
             "rule": "forall_elim", "individual": "w", "from": ["prem-universal-rule"]},
            {"id": "derive-q-w", "formula": q_w, "rule": "modus_ponens",
             "from": ["instantiate-rule", "open-witness"]},
            {"id": "introduce-exists-q", "formula": exists_q, "rule": "exists_intro",
             "individual": "w", "from": ["derive-q-w"]},
            {"id": "close-witness", "formula": exists_q, "rule": "exists_elim",
             "discharge": "p-witness-scope", "from": ["prem-exists-p", "introduce-exists-q"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_existential_witness_cannot_be_universally_generalized_inside_its_scope(self):
        p_x = self._atom("P", "x")
        p_w = self._atom("P", "w")
        forall_p = {"forall": {"var": "z", "formula": self._atom("P", "z")}}
        exists_p = {"exists": {"var": "x", "formula": p_x}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"]},
            "premises": [exists_p],
            "conclusion": forall_p,
        }
        steps = [
            {"id": "prem-exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "open-witness", "formula": p_w, "rule": "exists_assumption",
             "witness": "w", "scope": "p-witness-scope", "from": ["prem-exists-p"]},
            {"id": "invalid-generalization", "formula": forall_p, "rule": "forall_intro",
             "individual": "w", "variable": "z", "from": ["open-witness"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("invalid 'forall_intro' derivation", reason)


class PredicateMixedQuantifierFiniteModelTests(unittest.TestCase):
    def test_existential_elimination_chain_is_valid_across_all_unary_models(self):
        exists_p = {"exists": {"var": "x", "formula": {
            "atom": {"predicate": "P", "args": ["x"]}
        }}}
        universal_bridge = {"forall": {"var": "y", "formula": {
            "implies": [
                {"atom": {"predicate": "P", "args": ["y"]}},
                {"atom": {"predicate": "Q", "args": ["y"]}},
            ]
        }}}
        exists_q = {"exists": {"var": "z", "formula": {
            "atom": {"predicate": "Q", "args": ["z"]}
        }}}
        consequence = {"implies": [
            {"and": [exists_p, universal_bridge]},
            exists_q,
        ]}

        # Exhaust all unary P/Q interpretations on domains of size 1, 2,
        # and 3 (4 + 16 + 64 = 84 models).
        checked_models = 0
        for size in (1, 2, 3):
            domain = [f"d{index}" for index in range(size)]
            for p_mask in range(1 << size):
                p_extension = {
                    domain[index] for index in range(size)
                    if p_mask & (1 << index)
                }
                for q_mask in range(1 << size):
                    q_extension = {
                        domain[index] for index in range(size)
                        if q_mask & (1 << index)
                    }
                    predicates = {"P": p_extension, "Q": q_extension}
                    self.assertTrue(
                        _predicate_formula_value(consequence, predicates, domain, {}),
                        msg=f"domain size={size}, P mask={p_mask}, Q mask={q_mask}",
                    )
                    checked_models += 1
        self.assertEqual(checked_models, 84)

    def test_existential_conclusion_without_universal_bridge_has_countermodel(self):
        domain = ["a", "b"]
        exists_p = {"exists": {"var": "x", "formula": {
            "atom": {"predicate": "P", "args": ["x"]}
        }}}
        exists_q = {"exists": {"var": "z", "formula": {
            "atom": {"predicate": "Q", "args": ["z"]}
        }}}
        invalid_shortcut = {"implies": [exists_p, exists_q]}
        predicates = {"P": {"a"}, "Q": set()}
        self.assertFalse(
            _predicate_formula_value(invalid_shortcut, predicates, domain, {})
        )


class PredicateQuantifierNegationFiniteModelExpansionTests(unittest.TestCase):
    @staticmethod
    def _atom(predicate, term):
        return {"atom": {"predicate": predicate, "args": [term]}}

    def test_quantifier_negation_duality_for_unary_predicates_on_sizes_one_to_three(self):
        forall_p = {"forall": {"var": "x", "formula": self._atom("P", "x")}}
        exists_not_p = {"exists": {"var": "y", "formula": {
            "not": self._atom("P", "y")
        }}}
        exists_p = {"exists": {"var": "x", "formula": self._atom("P", "x")}}
        forall_not_p = {"forall": {"var": "y", "formula": {
            "not": self._atom("P", "y")
        }}}
        dualities = [
            {"iff": [forall_p, {"not": exists_not_p}]},
            {"iff": [exists_p, {"not": forall_not_p}]},
        ]

        checked_models = 0
        for size in (1, 2, 3):
            domain = [f"d{index}" for index in range(size)]
            for mask in range(1 << size):
                extension = {
                    domain[index] for index in range(size)
                    if mask & (1 << index)
                }
                for formula in dualities:
                    self.assertTrue(
                        _predicate_formula_value(formula, {"P": extension}, domain, {}),
                        msg=f"domain size={size}, P mask={mask}, formula={formula}",
                    )
                checked_models += 1
        self.assertEqual(checked_models, 14)

    def test_quantifier_negation_duality_detects_empty_and_full_extensions(self):
        domain = ["a", "b", "c"]
        cases = [
            (set(), False, False),
            ({"a"}, False, True),
            ({"a", "b"}, False, True),
            (set(domain), True, True),
        ]
        forall_p = {"forall": {"var": "x", "formula": self._atom("P", "x")}}
        exists_p = {"exists": {"var": "x", "formula": self._atom("P", "x")}}
        for extension, expected_forall, expected_exists in cases:
            with self.subTest(extension=extension):
                predicates = {"P": extension}
                self.assertEqual(
                    _predicate_formula_value(forall_p, predicates, domain, {}),
                    expected_forall,
                )
                self.assertEqual(
                    _predicate_formula_value(exists_p, predicates, domain, {}),
                    expected_exists,
                )


class PredicateNestedQuantifierNegationFiniteModelTests(unittest.TestCase):
    @staticmethod
    def _relation(left, right):
        return {"atom": {"predicate": "R", "args": [left, right]}}

    def test_nested_quantifier_negation_duality_for_all_binary_relations(self):
        forall_x_forall_y = {"forall": {"var": "x", "formula": {
            "forall": {"var": "y", "formula": self._relation("x", "y")}
        }}}
        exists_x_exists_y_not = {"exists": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "not": self._relation("x", "y")
            }}
        }}}
        exists_x_forall_y = {"exists": {"var": "x", "formula": {
            "forall": {"var": "y", "formula": self._relation("x", "y")}
        }}}
        forall_x_exists_y_not = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "not": self._relation("x", "y")
            }}
        }}}
        dualities = [
            {"iff": [forall_x_forall_y, {"not": exists_x_exists_y_not}]},
            {"iff": [exists_x_forall_y, {"not": forall_x_exists_y_not}]},
        ]

        domain = ["a", "b"]
        pairs = [(left, right) for left in domain for right in domain]
        checked_models = 0
        for mask in range(1 << len(pairs)):
            extension = {
                pairs[index] for index in range(len(pairs))
                if mask & (1 << index)
            }
            for formula in dualities:
                self.assertTrue(
                    _predicate_formula_value(formula, {}, domain, {"R": extension}),
                    msg=f"R extension={extension}, formula={formula}",
                )
            checked_models += 1
        self.assertEqual(checked_models, 16)

    def test_nested_quantifier_duality_handles_asymmetric_relation(self):
        domain = ["a", "b"]
        relation = {("a", "a"), ("a", "b"), ("b", "a")}
        exists_x_forall_y = {"exists": {"var": "x", "formula": {
            "forall": {"var": "y", "formula": self._relation("x", "y")}
        }}}
        forall_x_exists_y_not = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "not": self._relation("x", "y")
            }}
        }}}
        self.assertFalse(
            _predicate_formula_value(exists_x_forall_y, {}, domain, {"R": relation})
        )
        self.assertTrue(
            _predicate_formula_value(forall_x_exists_y_not, {}, domain, {"R": relation})
        )


class PredicateSubstitutionDeepCaptureTests(unittest.TestCase):
    def test_nested_shadowing_is_renamed_without_touching_source_variable_binders(self):
        source = {"and": [
            {"atom": {"predicate": "R", "args": ["x", "a"]}},
            {"exists": {"var": "y", "formula": {
                "and": [
                    {"atom": {"predicate": "R", "args": ["x", "y"]}},
                    {"forall": {"var": "y", "formula": {
                        "atom": {"predicate": "R", "args": ["y", "a"]}
                    }}},
                ]
            }}},
            {"exists": {"var": "x", "formula": {
                "atom": {"predicate": "R", "args": ["x", "a"]}
            }}},
        ]}

        substituted = _predicate_substitute(source, "x", "y")
        outer_y = substituted["and"][1]["exists"]["var"]
        inner_y = substituted["and"][1]["exists"]["formula"]["and"][1]["forall"]["var"]

        self.assertNotEqual(outer_y, "y")
        self.assertNotEqual(inner_y, "y")
        self.assertNotEqual(outer_y, inner_y)
        self.assertEqual(substituted["and"][0]["atom"]["args"], ["y", "a"])
        self.assertEqual(
            substituted["and"][1]["exists"]["formula"]["and"][0]["atom"]["args"],
            ["y", outer_y],
        )
        self.assertEqual(
            substituted["and"][1]["exists"]["formula"]["and"][1]["forall"]["formula"]["atom"]["args"],
            [inner_y, "a"],
        )
        # The inner binder for x shadows the substitution source and is untouched.
        self.assertEqual(substituted["and"][2], source["and"][2])

        domain = ["a", "b"]
        pairs = [(left, right) for left in domain for right in domain]
        checked = 0
        for mask in range(1 << len(pairs)):
            relation = {
                pair for index, pair in enumerate(pairs)
                if mask & (1 << index)
            }
            for eigenvalue in domain:
                original_value = _predicate_formula_value(
                    source, {}, domain, {"x": eigenvalue}, {"R": relation}, {"R": 2}
                )
                substituted_value = _predicate_formula_value(
                    substituted, {}, domain, {"y": eigenvalue}, {"R": relation}, {"R": 2}
                )
                self.assertEqual(
                    original_value, substituted_value,
                    msg=f"relation mask={mask}, eigenvalue={eigenvalue}",
                )
                checked += 1
        self.assertEqual(checked, 32)

    def test_substitution_is_idempotent_when_source_variable_is_shadowed(self):
        source = {"forall": {"var": "x", "formula": {
            "or": [
                {"atom": {"predicate": "P", "args": ["x"]}},
                {"exists": {"var": "x", "formula": {
                    "not": {"atom": {"predicate": "Q", "args": ["x"]}}
                }}},
            ]
        }}}
        self.assertEqual(_predicate_substitute(source, "x", "b"), source)


class PredicateUniversalIntroductionBoundEigenNameTests(unittest.TestCase):
    def test_generalization_allows_eigen_name_bound_in_a_premise(self):
        bound_b = {"forall": {"var": "b", "formula": {
            "atom": {"predicate": "P", "args": ["b"]}
        }}}
        universal_r = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "R", "args": ["x"]}
        }}}
        r_b = {"atom": {"predicate": "R", "args": ["b"]}}
        conclusion = {"forall": {"var": "y", "formula": {
            "atom": {"predicate": "R", "args": ["y"]}
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a", "b"], "R": ["a", "b"]},
            "premises": [bound_b, universal_r],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "bound-premise", "formula": bound_b, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "universal-r", "formula": universal_r, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "instantiate-r", "formula": r_b, "rule": "forall_elim",
             "individual": "b", "from": ["universal-r"]},
            {"id": "generalize-r", "formula": conclusion, "rule": "forall_intro",
             "individual": "b", "variable": "y", "from": ["instantiate-r"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_generalization_allows_eigen_name_bound_in_open_assumption(self):
        bound_b = {"forall": {"var": "b", "formula": {
            "atom": {"predicate": "P", "args": ["b"]}
        }}}
        universal_r = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "R", "args": ["x"]}
        }}}
        r_b = {"atom": {"predicate": "R", "args": ["b"]}}
        conclusion = {"implies": [bound_b, {"forall": {"var": "y", "formula": {
            "atom": {"predicate": "R", "args": ["y"]}
        }}}]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a", "b"], "R": ["a", "b"]},
            "premises": [universal_r],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "universal-r", "formula": universal_r, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "assume-bound-b", "formula": bound_b, "rule": "assumption",
             "scope": "bound-b-assumption", "from": []},
            {"id": "instantiate-r", "formula": r_b, "rule": "forall_elim",
             "individual": "b", "from": ["universal-r"]},
            {"id": "generalize-r", "formula": {"forall": {"var": "y", "formula": {
                "atom": {"predicate": "R", "args": ["y"]}
            }}}, "rule": "forall_intro", "individual": "b",
             "variable": "y", "from": ["instantiate-r"]},
            {"id": "discharge", "formula": conclusion, "rule": "implication_intro",
             "discharge": "bound-b-assumption",
             "from": ["assume-bound-b", "generalize-r"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)



class EqualityQuantifierProofPipelineAuditTests(unittest.TestCase):
    def _fixture(self):
        equality = {"equals": ["a", "b"]}
        universal = {"forall": {"var": "z", "formula": {
            "atom": {"predicate": "R", "args": ["a", "z"]}
        }}}
        instantiated = {"atom": {"predicate": "R", "args": ["a", "c"]}}
        rewritten = {"atom": {"predicate": "R", "args": ["b", "c"]}}
        conclusion = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "R", "args": ["b", "x"]}
        }}}
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {},
            "relations": {
                "R": [["a", "a"], ["a", "b"], ["a", "c"],
                      ["b", "a"], ["b", "b"], ["b", "c"]]
            },
            "relation_arities": {"R": 2},
            "premises": [equality, universal],
            "conclusion": conclusion,
        }
        proof = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "all-r", "formula": universal, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "instantiate", "formula": instantiated, "rule": "forall_elim",
             "individual": "c", "from": ["all-r"]},
            {"id": "rewrite", "formula": rewritten, "rule": "equality_elim",
             "from": ["eq", "instantiate"]},
            {"id": "generalize", "formula": conclusion, "rule": "forall_intro",
             "individual": "c", "variable": "x", "from": ["rewrite"]},
        ]}
        return expected, proof

    def test_universal_elimination_equality_rewrite_then_generalization_composes(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_generalization_then_equality_rewrite_under_quantifier_composes(self):
        expected, proof = self._fixture()
        generalized_before_rewrite = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "R", "args": ["a", "x"]}
        }}}
        proof["steps"][3] = {
            "id": "generalize-before-rewrite",
            "formula": generalized_before_rewrite,
            "rule": "forall_intro", "individual": "c", "variable": "x",
            "from": ["instantiate"],
        }
        proof["steps"][4] = {
            "id": "rewrite-under-universal",
            "formula": expected["conclusion"],
            "rule": "equality_elim",
            "from": ["eq", "generalize-before-rewrite"],
        }
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_generalization_then_equality_rewrite_rejects_wrong_target(self):
        expected, proof = self._fixture()
        generalized_before_rewrite = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "R", "args": ["a", "x"]}
        }}}
        proof["steps"][3] = {
            "id": "generalize-before-rewrite",
            "formula": generalized_before_rewrite,
            "rule": "forall_intro", "individual": "c", "variable": "x",
            "from": ["instantiate"],
        }
        proof["steps"][4] = {
            "id": "rewrite-under-universal",
            "formula": {"forall": {"var": "x", "formula": {
                "atom": {"predicate": "R", "args": ["c", "x"]}
            }}},
            "rule": "equality_elim",
            "from": ["eq", "generalize-before-rewrite"],
        }
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'equality_elim' derivation", reason)

    def test_pipeline_rejects_equality_rewrite_that_keeps_old_individual(self):
        expected, proof = self._fixture()
        proof["steps"][3]["formula"] = {
            "atom": {"predicate": "R", "args": ["c", "b"]}
        }
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'equality_elim' derivation", reason)

    def test_pipeline_rejects_generalization_of_a_different_individual(self):
        expected, proof = self._fixture()
        proof["steps"][4]["individual"] = "b"
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'forall_intro' derivation", reason)

    def test_pipeline_rejects_generalization_when_eigen_individual_occurs_in_premise(self):
        expected, proof = self._fixture()
        extra_premise = {"equals": ["c", "c"]}
        expected["premises"].append(extra_premise)
        proof["steps"].insert(2, {
            "id": "eigen-used-in-premise", "formula": extra_premise,
            "rule": "premise", "premise_index": 2, "from": [],
        })
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'forall_intro' derivation", reason)


class NestedExistentialEliminationScopeCompositionAuditTests(unittest.TestCase):
    def _fixture(self):
        atom = lambda name, term: {"atom": {"predicate": name, "args": [term]}}
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "y", "formula": atom("Q", "y")}}
        bridge = {"forall": {"var": "z", "formula": {
            "implies": [atom("P", "z"), atom("R", "z")]
        }}}
        p_outer, q_inner, r_outer = atom("P", "outer_w"), atom("Q", "inner_w"), atom("R", "outer_w")
        result = {"exists": {"var": "t", "formula": atom("R", "t")}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["b"], "R": ["a"]},
            "premises": [exists_p, exists_q, bridge],
            "conclusion": result,
        }
        proof = {"steps": [
            {"id": "exists-p", "formula": exists_p, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "exists-q", "formula": exists_q, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "bridge", "formula": bridge, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "open-outer", "formula": p_outer, "rule": "exists_assumption", "witness": "outer_w", "scope": "outer-witness", "from": ["exists-p"]},
            {"id": "open-inner", "formula": q_inner, "rule": "exists_assumption", "witness": "inner_w", "scope": "inner-witness", "from": ["exists-q"]},
            {"id": "bridge-inst", "formula": {"implies": [p_outer, r_outer]}, "rule": "forall_elim", "individual": "outer_w", "from": ["bridge"]},
            {"id": "derive-r", "formula": r_outer, "rule": "modus_ponens", "from": ["bridge-inst", "open-outer"]},
            {"id": "introduce-result", "formula": result, "rule": "exists_intro", "individual": "outer_w", "from": ["derive-r"]},
            {"id": "close-inner", "formula": result, "rule": "exists_elim", "discharge": "inner-witness", "from": ["exists-q", "introduce-result"]},
            {"id": "close-outer", "formula": result, "rule": "exists_elim", "discharge": "outer-witness", "from": ["exists-p", "close-inner"]},
        ]}
        return expected, proof

    def test_inner_witness_can_be_discharged_while_outer_witness_remains_active(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_inner_elimination_cannot_discharge_outer_witness_scope(self):
        expected, proof = self._fixture()
        proof["steps"][8]["discharge"] = "outer-witness"
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_outer_witness_cannot_escape_after_outer_elimination(self):
        expected, proof = self._fixture()
        proof["steps"][-1]["formula"] = {"atom": {"predicate": "R", "args": ["outer_w"]}}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_inner_witness_cannot_leak_into_inner_elimination_result(self):
        expected, proof = self._fixture()
        leaked = {"atom": {"predicate": "R", "args": ["inner_w"]}}
        proof["steps"][8]["formula"] = leaked
        proof["steps"][9]["from"] = ["exists-p", "close-inner"]
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)


class EqualityReplacementNestedBinderCaptureAuditTests(unittest.TestCase):
    def test_replacement_alpha_renames_nested_binders_matching_target_term(self):
        source = {"forall": {"var": "x", "formula": {"and": [
            {"atom": {"predicate": "P", "args": ["a", "x"]}},
            {"exists": {"var": "b", "formula": {
                "atom": {"predicate": "R", "args": ["a", "x", "b"]}
            }}},
        ]}}}
        expected = {"forall": {"var": "x", "formula": {"and": [
            {"atom": {"predicate": "P", "args": ["b", "x"]}},
            {"exists": {"var": "_origin_alpha_0", "formula": {
                "atom": {"predicate": "R", "args": ["b", "x", "_origin_alpha_0"]}
            }}},
        ]}}}
        self.assertEqual(_predicate_replace_term(source, "a", "b"), expected)

    def test_replacement_renames_each_nested_shadowing_binder_without_capturing(self):
        source = {"exists": {"var": "b", "formula": {"forall": {"var": "b", "formula": {
            "and": [
                {"atom": {"predicate": "R", "args": ["a", "b"]}},
                {"atom": {"predicate": "S", "args": ["_origin_alpha_0", "b"]}},
            ]
        }}}}}
        expected = {"exists": {"var": "_origin_alpha_1", "formula": {"forall": {"var": "_origin_alpha_2", "formula": {
            "and": [
                {"atom": {"predicate": "R", "args": ["b", "_origin_alpha_2"]}},
                {"atom": {"predicate": "S", "args": ["_origin_alpha_0", "_origin_alpha_2"]}},
            ]
        }}}}}
        self.assertEqual(_predicate_replace_term(source, "a", "b"), expected)

    def test_equality_elimination_trace_accepts_capture_avoiding_nested_rewrite(self):
        equality = {"equals": ["a", "b"]}
        source = {"forall": {"var": "x", "formula": {"exists": {"var": "b", "formula": {
            "atom": {"predicate": "R", "args": ["a", "x", "b"]}
        }}}}}
        rewritten = {"forall": {"var": "x", "formula": {"exists": {"var": "_origin_alpha_0", "formula": {
            "atom": {"predicate": "R", "args": ["b", "x", "_origin_alpha_0"]}
        }}}}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {},
            "relations": {"R": []},
            "relation_arities": {"R": 3},
            "premises": [equality, source],
            "conclusion": rewritten,
        }
        proof = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "source", "formula": source, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "rewrite", "formula": rewritten, "rule": "equality_elim", "from": ["eq", "source"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)



class ExistentialToImplicationDischargePipelineAuditTests(unittest.TestCase):
    def _fixture(self):
        atom = lambda name, term: {"atom": {"predicate": name, "args": [term]}}
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        bridge = {"forall": {"var": "z", "formula": {
            "implies": [atom("P", "z"), atom("Q", "z")]
        }}}
        assumed = atom("S", "a")
        witness_p = atom("P", "proof_w")
        witness_q = atom("Q", "proof_w")
        exists_q = {"exists": {"var": "y", "formula": atom("Q", "y")}}
        conclusion = {"implies": [assumed, exists_q]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["a"], "S": ["a"]},
            "premises": [exists_p, bridge],
            "conclusion": conclusion,
        }
        proof = {"steps": [
            {"id": "exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "bridge", "formula": bridge, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "assume-s", "formula": assumed, "rule": "assumption",
             "scope": "condition-scope", "from": []},
            {"id": "open-witness", "formula": witness_p, "rule": "exists_assumption",
             "witness": "proof_w", "scope": "proof-witness", "from": ["exists-p"]},
            {"id": "instantiate-bridge",
             "formula": {"implies": [witness_p, witness_q]},
             "rule": "forall_elim", "individual": "proof_w", "from": ["bridge"]},
            {"id": "derive-q", "formula": witness_q, "rule": "modus_ponens",
             "from": ["instantiate-bridge", "open-witness"]},
            {"id": "pack-q", "formula": exists_q, "rule": "exists_intro",
             "individual": "proof_w", "from": ["derive-q"]},
            {"id": "close-witness", "formula": exists_q, "rule": "exists_elim",
             "discharge": "proof-witness", "from": ["exists-p", "pack-q"]},
            {"id": "close-condition", "formula": conclusion,
             "rule": "implication_intro", "discharge": "condition-scope",
             "from": ["assume-s", "close-witness"]},
        ]}
        return expected, proof

    def test_existential_witness_is_closed_before_outer_implication_discharge(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_outer_condition_cannot_be_discharged_while_witness_scope_is_open(self):
        expected, proof = self._fixture()
        proof["steps"][-1]["from"] = ["assume-s", "pack-q"]
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_existential_witness_cannot_escape_into_implication_consequent(self):
        expected, proof = self._fixture()
        leaked = {"implies": [
            {"atom": {"predicate": "S", "args": ["a"]}},
            {"atom": {"predicate": "Q", "args": ["proof_w"]}},
        ]}
        proof["steps"][-1]["formula"] = leaked
        expected["conclusion"] = leaked
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)


class ExistentialScopeUniversalIntroductionInteractionAuditTests(unittest.TestCase):
    def _problem(self):
        exists_p = {"exists": {"var": "z", "formula": {
            "atom": {"predicate": "P", "args": ["z"]}
        }}}
        reflexive = {"equals": ["a", "a"]}
        generalized = {"forall": {"var": "x", "formula": {
            "equals": ["x", "x"]
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"]},
            "premises": [exists_p],
            "conclusion": generalized,
        }
        prefix = [
            {"id": "exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "open-witness", "formula": {
                "atom": {"predicate": "P", "args": ["proof_w"]}
            }, "rule": "exists_assumption", "witness": "proof_w",
             "scope": "existential-scope", "from": ["exists-p"]},
        ]
        return expected, prefix, reflexive, generalized

    def test_unrelated_domain_individual_can_be_generalized_inside_witness_scope(self):
        expected, steps, reflexive, generalized = self._problem()
        steps.extend([
            {"id": "reflexivity", "formula": reflexive, "rule": "equality_intro",
             "term": "a", "from": []},
            {"id": "generalize-domain-individual", "formula": generalized,
             "rule": "forall_intro", "individual": "a", "variable": "x",
             "from": ["reflexivity"]},
            {"id": "close-existential", "formula": generalized,
             "rule": "exists_elim", "discharge": "existential-scope",
             "from": ["exists-p", "generalize-domain-individual"]},
        ])
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_existential_witness_cannot_be_generalized_while_its_scope_is_active(self):
        expected, steps, _, generalized = self._problem()
        witness_reflexivity = {"equals": ["proof_w", "proof_w"]}
        steps.extend([
            {"id": "witness-reflexivity", "formula": witness_reflexivity,
             "rule": "equality_intro", "term": "proof_w", "from": []},
            {"id": "invalid-generalization", "formula": generalized,
             "rule": "forall_intro", "individual": "proof_w", "variable": "x",
             "from": ["witness-reflexivity"]},
            {"id": "close-existential", "formula": generalized,
             "rule": "exists_elim", "discharge": "existential-scope",
             "from": ["exists-p", "invalid-generalization"]},
        ])
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("forall_intro", reason)


class PredicateRelationInferenceRuleAuditTests(unittest.TestCase):
    """Positive and adversarial checks for declared finite-relation rules."""

    @staticmethod
    def atom(relation, left, right):
        return {"atom": {"predicate": relation, "args": [left, right]}}

    def _run(self, spec, steps):
        return _verify_predicate_proof(spec, {"steps": steps})

    def test_reflexivity_requires_verified_relation_property(self):
        aa = self.atom("R", "a", "a")
        spec = {
            "domain": ["a", "b"], "predicates": {},
            "relations": {"R": [["a", "a"], ["b", "b"]]},
            "relation_arities": {"R": 2},
            "relation_properties": {"R": ["reflexive"]},
            "premises": [{"equals": ["a", "a"]}], "conclusion": aa,
        }
        steps = [
            {"id": "premise", "formula": {"equals": ["a", "a"]},
             "rule": "premise", "premise_index": 0, "from": []},
            {"id": "reflexive", "formula": aa, "rule": "relation_reflexivity",
             "relation": "R", "individual": "a", "from": []},
        ]
        passed, reason = self._run(spec, steps)
        self.assertTrue(passed, reason)
        spec.pop("relation_properties")
        passed, reason = self._run(spec, steps)
        self.assertFalse(passed)
        self.assertIn("relation_reflexivity", reason)

    def test_symmetry_rejects_wrong_orientation(self):
        ab, ba = self.atom("R", "a", "b"), self.atom("R", "b", "a")
        spec = {
            "domain": ["a", "b"], "predicates": {},
            "relations": {"R": [["a", "b"], ["b", "a"]]},
            "relation_arities": {"R": 2},
            "relation_properties": {"R": ["symmetric"]},
            "premises": [ab], "conclusion": ba,
        }
        steps = [
            {"id": "ab", "formula": ab, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "sym", "formula": ba, "rule": "relation_symmetry",
             "relation": "R", "from": ["ab"]},
        ]
        passed, reason = self._run(spec, steps)
        self.assertTrue(passed, reason)
        steps[-1]["formula"] = ab
        passed, _ = self._run(spec, steps)
        self.assertFalse(passed)

    def test_transitivity_requires_matching_middle_individual(self):
        ab, bc, ac = (self.atom("R", "a", "b"),
                      self.atom("R", "b", "c"),
                      self.atom("R", "a", "c"))
        spec = {
            "domain": ["a", "b", "c"], "predicates": {},
            "relations": {"R": [["a", "b"], ["b", "c"], ["a", "c"]]},
            "relation_arities": {"R": 2},
            "relation_properties": {"R": ["transitive"]},
            "premises": [ab, bc], "conclusion": ac,
        }
        steps = [
            {"id": "ab", "formula": ab, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "bc", "formula": bc, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "ac", "formula": ac, "rule": "relation_transitivity",
             "relation": "R", "from": ["ab", "bc"]},
        ]
        passed, reason = self._run(spec, steps)
        self.assertTrue(passed, reason)
        steps[1]["formula"] = self.atom("R", "c", "b")
        passed, _ = self._run(spec, steps)
        self.assertFalse(passed)

    def test_inverse_rule_uses_only_the_declared_exact_inverse(self):
        ab, inverse_ba = self.atom("R", "a", "b"), self.atom("R_inv", "b", "a")
        spec = {
            "domain": ["a", "b"], "predicates": {},
            "relations": {"R": [["a", "b"]], "R_inv": [["b", "a"]]},
            "relation_arities": {"R": 2, "R_inv": 2},
            "relation_inverses": {"R_inv": "R"},
            "premises": [ab], "conclusion": inverse_ba,
        }
        steps = [
            {"id": "ab", "formula": ab, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "inverse", "formula": inverse_ba, "rule": "relation_inverse",
             "relation": "R", "inverse": "R_inv", "from": ["ab"]},
        ]
        passed, reason = self._run(spec, steps)
        self.assertTrue(passed, reason)
        steps[-1]["inverse"] = "R"
        passed, _ = self._run(spec, steps)
        self.assertFalse(passed)

    def test_composition_rule_checks_join_and_declared_result(self):
        ab = self.atom("L", "a", "b")
        bc = self.atom("R", "b", "c")
        ac = self.atom("C", "a", "c")
        spec = {
            "domain": ["a", "b", "c"], "predicates": {},
            "relations": {
                "L": [["a", "b"]], "R": [["b", "c"]], "C": [["a", "c"]],
            },
            "relation_arities": {"L": 2, "R": 2, "C": 2},
            "relation_compositions": [{"result": "C", "left": "L", "right": "R"}],
            "premises": [ab, bc], "conclusion": ac,
        }
        steps = [
            {"id": "ab", "formula": ab, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "bc", "formula": bc, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "ac", "formula": ac, "rule": "relation_composition",
             "relation": "C", "left_relation": "L", "right_relation": "R",
             "from": ["ab", "bc"]},
        ]
        passed, reason = self._run(spec, steps)
        self.assertTrue(passed, reason)
        steps[-1]["formula"] = self.atom("C", "a", "b")
        passed, _ = self._run(spec, steps)
        self.assertFalse(passed)

    def test_inclusion_rule_requires_a_verified_subset_declaration(self):
        ab = self.atom("S", "a", "b")
        super_ab = self.atom("R", "a", "b")
        spec = {
            "domain": ["a", "b"], "predicates": {},
            "relations": {"S": [["a", "b"]], "R": [["a", "b"], ["b", "a"]]},
            "relation_arities": {"S": 2, "R": 2},
            "relation_inclusions": [{"subrelation": "S", "superrelation": "R"}],
            "premises": [ab], "conclusion": super_ab,
        }
        steps = [
            {"id": "ab", "formula": ab, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "include", "formula": super_ab, "rule": "relation_inclusion",
             "subrelation": "S", "superrelation": "R", "from": ["ab"]},
        ]
        passed, reason = self._run(spec, steps)
        self.assertTrue(passed, reason)
        spec["relations"]["R"] = [["b", "a"]]
        passed, _ = self._run(spec, steps)
        self.assertFalse(passed)

    def test_declared_relation_laws_are_checked_against_entire_domain(self):
        spec = {
            "domain": ["a", "b"], "predicates": {},
            "relations": {"R": [["a", "a"]]},
            "relation_arities": {"R": 2},
            "relation_properties": {"R": ["reflexive"]},
            "premises": [{"equals": ["a", "a"]}],
            "conclusion": {"equals": ["a", "a"]},
        }
        passed, reason = self._run(spec, [
            {"id": "p", "formula": {"equals": ["a", "a"]},
             "rule": "premise", "premise_index": 0, "from": []},
        ])
        self.assertFalse(passed)
        self.assertIn("not reflexive", reason)

    def test_declared_composition_must_match_full_finite_extensions(self):
        spec = {
            "domain": ["a", "b", "c"], "predicates": {},
            "relations": {
                "L": [["a", "b"]], "R": [["b", "c"]], "C": [["a", "b"]],
            },
            "relation_arities": {"L": 2, "R": 2, "C": 2},
            "relation_compositions": [{"result": "C", "left": "L", "right": "R"}],
            "premises": [{"equals": ["a", "a"]}],
            "conclusion": {"equals": ["a", "a"]},
        }
        passed, reason = self._run(spec, [
            {"id": "p", "formula": {"equals": ["a", "a"]},
             "rule": "premise", "premise_index": 0, "from": []},
        ])
        self.assertFalse(passed)
        self.assertIn("composition does not match", reason)


class PredicateRelationDeclarationBoundaryAuditTests(unittest.TestCase):
    """Audit whole-extension law checks and malformed relation declarations."""

    @staticmethod
    def _base(relations, arities, **extra):
        spec = {
            "domain": ["a", "b", "c"], "predicates": {},
            "relations": relations, "relation_arities": arities,
            "premises": [{"equals": ["a", "a"]}],
            "conclusion": {"equals": ["a", "a"]},
        }
        spec.update(extra)
        return spec

    @staticmethod
    def _trivial_trace():
        return {"steps": [
            {"id": "p", "formula": {"equals": ["a", "a"]},
             "rule": "premise", "premise_index": 0, "from": []}
        ]}

    def test_false_symmetric_declaration_is_rejected_for_missing_reverse_pair(self):
        spec = self._base(
            {"R": [["a", "b"]]}, {"R": 2},
            relation_properties={"R": ["symmetric"]},
        )
        passed, reason = _verify_predicate_proof(spec, self._trivial_trace())
        self.assertFalse(passed)
        self.assertIn("not symmetric", reason)

    def test_false_transitive_declaration_is_rejected_for_missing_closure_pair(self):
        spec = self._base(
            {"R": [["a", "b"], ["b", "c"]]}, {"R": 2},
            relation_properties={"R": ["transitive"]},
        )
        passed, reason = _verify_predicate_proof(spec, self._trivial_trace())
        self.assertFalse(passed)
        self.assertIn("not transitive", reason)

    def test_valid_symmetric_and_transitive_declarations_are_accepted(self):
        extension = [["a", "a"], ["b", "b"], ["c", "c"], ["a", "b"], ["b", "a"]]
        spec = self._base(
            {"R": extension}, {"R": 2},
            relation_properties={"R": ["reflexive", "symmetric", "transitive"]},
        )
        passed, reason = _verify_predicate_proof(spec, self._trivial_trace())
        self.assertTrue(passed, reason)

    def test_inverse_declaration_rejects_incorrect_reversed_extension(self):
        spec = self._base(
            {"R": [["a", "b"]], "R_inv": [["a", "b"]]},
            {"R": 2, "R_inv": 2},
            relation_inverses={"R_inv": "R"},
        )
        passed, reason = _verify_predicate_proof(spec, self._trivial_trace())
        self.assertFalse(passed)
        self.assertIn("reversed source extension", reason)

    def test_inverse_declaration_rejects_arity_mismatch(self):
        spec = self._base(
            {"R": [["a", "b"]], "R_inv": [["b", "a", "c"]]},
            {"R": 2, "R_inv": 3},
            relation_inverses={"R_inv": "R"},
        )
        passed, reason = _verify_predicate_proof(spec, self._trivial_trace())
        self.assertFalse(passed)
        self.assertIn("matching arities", reason)

    def test_duplicate_composition_declaration_is_rejected(self):
        spec = self._base(
            {"L": [["a", "b"]], "R": [["b", "c"]], "C": [["a", "c"]]},
            {"L": 2, "R": 2, "C": 2},
            relation_compositions=[
                {"result": "C", "left": "L", "right": "R"},
                {"result": "C", "left": "L", "right": "R"},
            ],
        )
        passed, reason = _verify_predicate_proof(spec, self._trivial_trace())
        self.assertFalse(passed)
        self.assertIn("duplicate relation composition", reason)

    def test_duplicate_inclusion_declaration_is_rejected(self):
        spec = self._base(
            {"S": [["a", "b"]], "R": [["a", "b"], ["b", "a"]]},
            {"S": 2, "R": 2},
            relation_inclusions=[
                {"subrelation": "S", "superrelation": "R"},
                {"subrelation": "S", "superrelation": "R"},
            ],
        )
        passed, reason = _verify_predicate_proof(spec, self._trivial_trace())
        self.assertFalse(passed)
        self.assertIn("duplicate relation inclusion", reason)


class PredicateRelationCrossRuleCompositionAuditTests(unittest.TestCase):
    """Exercise several relation rules in one ordered proof trace."""

    def test_inclusion_then_transitivity_then_symmetry_composes(self):
        atom = lambda relation, left, right: {
            "atom": {"predicate": relation, "args": [left, right]}
        }
        ab_s, ab, bc = atom("S", "a", "b"), atom("R", "a", "b"), atom("R", "b", "c")
        ac, ca = atom("R", "a", "c"), atom("R", "c", "a")
        all_pairs = [[left, right] for left in ("a", "b", "c") for right in ("a", "b", "c")]
        spec = {
            "domain": ["a", "b", "c"], "predicates": {},
            "relations": {"S": [["a", "b"]], "R": all_pairs},
            "relation_arities": {"S": 2, "R": 2},
            "relation_properties": {"R": ["symmetric", "transitive"]},
            "relation_inclusions": [{"subrelation": "S", "superrelation": "R"}],
            "premises": [ab_s, bc], "conclusion": ca,
        }
        steps = [
            {"id": "s_ab", "formula": ab_s, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "r_ab", "formula": ab, "rule": "relation_inclusion",
             "subrelation": "S", "superrelation": "R", "from": ["s_ab"]},
            {"id": "r_bc", "formula": bc, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "r_ac", "formula": ac, "rule": "relation_transitivity",
             "relation": "R", "from": ["r_ab", "r_bc"]},
            {"id": "r_ca", "formula": ca, "rule": "relation_symmetry",
             "relation": "R", "from": ["r_ac"]},
        ]
        passed, reason = _verify_predicate_proof(spec, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_cross_rule_trace_rejects_wrong_intermediate_reference(self):
        atom = lambda relation, left, right: {
            "atom": {"predicate": relation, "args": [left, right]}
        }
        ab_s, ab, bc = atom("S", "a", "b"), atom("R", "a", "b"), atom("R", "b", "c")
        ac, ca = atom("R", "a", "c"), atom("R", "c", "a")
        all_pairs = [[left, right] for left in ("a", "b", "c") for right in ("a", "b", "c")]
        spec = {
            "domain": ["a", "b", "c"], "predicates": {},
            "relations": {"S": [["a", "b"]], "R": all_pairs},
            "relation_arities": {"S": 2, "R": 2},
            "relation_properties": {"R": ["symmetric", "transitive"]},
            "relation_inclusions": [{"subrelation": "S", "superrelation": "R"}],
            "premises": [ab_s, bc], "conclusion": ca,
        }
        steps = [
            {"id": "s_ab", "formula": ab_s, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "r_ab", "formula": ab, "rule": "relation_inclusion",
             "subrelation": "S", "superrelation": "R", "from": ["s_ab"]},
            {"id": "r_bc", "formula": bc, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "r_ac", "formula": ac, "rule": "relation_transitivity",
             "relation": "R", "from": ["r_bc", "s_ab"]},
            {"id": "r_ca", "formula": ca, "rule": "relation_symmetry",
             "relation": "R", "from": ["r_ac"]},
        ]
        passed, reason = _verify_predicate_proof(spec, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("r_ac", reason)


class PredicateProofResourceBoundaryAuditTests(unittest.TestCase):
    """Pin the verifier's documented finite-domain and proof-length boundaries."""

    @staticmethod
    def _spec(domain):
        return {
            "domain": domain, "predicates": {},
            "premises": [{"equals": [domain[0], domain[0]]}],
            "conclusion": {"equals": [domain[0], domain[0]]},
        }

    @staticmethod
    def _trace(count):
        return {"steps": [
            {"id": f"p{index}", "formula": {"equals": ["a", "a"]},
             "rule": "premise", "premise_index": 0, "from": []}
            for index in range(count)
        ]}

    def test_exactly_128_steps_are_accepted(self):
        passed, reason = _verify_predicate_proof(
            self._spec(["a"]), self._trace(128)
        )
        self.assertTrue(passed, reason)

    def test_129_steps_are_rejected_before_rule_processing(self):
        passed, reason = _verify_predicate_proof(
            self._spec(["a"]), self._trace(129)
        )
        self.assertFalse(passed)
        self.assertIn("128-step limit", reason)

    def test_eight_individual_finite_domain_is_accepted(self):
        domain = [f"i{index}" for index in range(8)]
        passed, reason = _verify_predicate_proof(
            self._spec(domain),
            {"steps": [{
                "id": "p", "formula": {"equals": ["i0", "i0"]},
                "rule": "premise", "premise_index": 0, "from": [],
            }]},
        )
        self.assertTrue(passed, reason)

    def test_nine_individual_finite_domain_is_rejected(self):
        passed, reason = _verify_predicate_proof(
            self._spec([f"i{index}" for index in range(9)]),
            self._trace(1),
        )
        self.assertFalse(passed)
        self.assertIn("1 to 8 individuals", reason)


class PredicateQuantifierRelationRulePipelineAuditTests(unittest.TestCase):
    """Combine quantified premises and declared relation rules in one trace."""

    @staticmethod
    def _fixture():
        atom = lambda left, right: {
            "atom": {"predicate": "R", "args": [left, right]}
        }
        universal = {"forall": {"var": "x", "formula": atom("a", "x")}}
        spec = {
            "domain": ["a", "b", "c"], "predicates": {},
            "relations": {"R": [
                ["a", "a"], ["a", "b"], ["a", "c"],
                ["b", "a"], ["b", "b"], ["b", "c"],
                ["c", "a"], ["c", "b"], ["c", "c"],
            ]},
            "relation_arities": {"R": 2},
            "relation_properties": {"R": ["symmetric"]},
            "premises": [universal],
            "conclusion": atom("b", "a"),
        }
        steps = [
            {"id": "all-a", "formula": universal, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "a-b", "formula": atom("a", "b"), "rule": "forall_elim",
             "individual": "b", "from": ["all-a"]},
            {"id": "b-a", "formula": atom("b", "a"), "rule": "relation_symmetry",
             "relation": "R", "from": ["a-b"]},
        ]
        return spec, steps

    def test_forall_elimination_then_relation_symmetry_is_accepted(self):
        spec, steps = self._fixture()
        passed, reason = _verify_predicate_proof(spec, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_pipeline_rejects_wrong_relation_orientation_after_quantifier(self):
        spec, steps = self._fixture()
        steps[-1]["formula"] = {"atom": {"predicate": "R", "args": ["a", "b"]}}
        passed, reason = _verify_predicate_proof(spec, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("relation_symmetry", reason)


class PredicateEqualityQuantifierRelationPipelineAuditTests(unittest.TestCase):
    """Compose equality replacement, quantifier elimination, and relation symmetry."""

    @staticmethod
    def _fixture():
        equality = {"equals": ["a", "b"]}
        atom = lambda left, right: {
            "atom": {"predicate": "R", "args": [left, right]}
        }
        universal = {"forall": {"var": "x", "formula": atom("a", "x")}}
        spec = {
            "domain": ["a", "b", "c"], "predicates": {},
            "relations": {"R": [
                ["a", "a"], ["a", "b"], ["a", "c"],
                ["b", "a"], ["b", "b"], ["b", "c"],
                ["c", "a"], ["c", "b"], ["c", "c"],
            ]},
            "relation_arities": {"R": 2},
            "relation_properties": {"R": ["symmetric"]},
            "premises": [equality, universal],
            "conclusion": atom("c", "b"),
        }
        steps = [
            {"id": "eq-ab", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "all-a", "formula": universal, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "instantiate", "formula": atom("a", "c"), "rule": "forall_elim",
             "individual": "c", "from": ["all-a"]},
            {"id": "rewrite", "formula": atom("b", "c"), "rule": "equality_elim",
             "from": ["eq-ab", "instantiate"]},
            {"id": "symmetry", "formula": atom("c", "b"), "rule": "relation_symmetry",
             "relation": "R", "from": ["rewrite"]},
        ]
        return spec, steps

    def test_equality_quantifier_and_relation_rules_compose(self):
        spec, steps = self._fixture()
        passed, reason = _verify_predicate_proof(spec, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_pipeline_rejects_wrong_equality_replacement_target(self):
        spec, steps = self._fixture()
        steps[3]["formula"] = {"atom": {"predicate": "R", "args": ["c", "a"]}}
        passed, reason = _verify_predicate_proof(spec, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("equality_elim", reason)

    def test_pipeline_rejects_wrong_final_symmetry_orientation(self):
        spec, steps = self._fixture()
        steps[4]["formula"] = {"atom": {"predicate": "R", "args": ["b", "c"]}}
        passed, reason = _verify_predicate_proof(spec, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("relation_symmetry", reason)


class PredicateExistentialScopeEqualityRewriteAuditTests(unittest.TestCase):
    """Exercise equality substitution inside a discharged existential witness scope."""

    @staticmethod
    def _fixture():
        exists_r = {"exists": {"var": "x", "formula": {
            "atom": {"predicate": "R", "args": ["a", "x"]}
        }}}
        equality = {"equals": ["a", "b"]}
        witness_r = {"atom": {"predicate": "R", "args": ["a", "scope_w"]}}
        rewritten_r = {"atom": {"predicate": "R", "args": ["b", "scope_w"]}}
        result = {"exists": {"var": "y", "formula": {
            "atom": {"predicate": "R", "args": ["b", "y"]}
        }}}
        spec = {
            "domain": ["a", "b"],
            "predicates": {},
            "relations": {"R": [["a", "a"], ["a", "b"], ["b", "a"], ["b", "b"]]},
            "relation_arities": {"R": 2},
            "premises": [exists_r, equality],
            "conclusion": result,
        }
        steps = [
            {"id": "exists-premise", "formula": exists_r, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "equality-premise", "formula": equality, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "open-witness", "formula": witness_r, "rule": "exists_assumption",
             "witness": "scope_w", "scope": "rewrite-scope",
             "from": ["exists-premise"]},
            {"id": "rewrite-in-scope", "formula": rewritten_r,
             "rule": "equality_elim", "from": ["equality-premise", "open-witness"]},
            {"id": "introduce-result", "formula": result, "rule": "exists_intro",
             "individual": "scope_w", "from": ["rewrite-in-scope"]},
            {"id": "close-scope", "formula": result, "rule": "exists_elim",
             "discharge": "rewrite-scope",
             "from": ["exists-premise", "introduce-result"]},
        ]
        return spec, steps

    def test_equality_rewrite_inside_witness_scope_is_discharged(self):
        spec, steps = self._fixture()
        passed, reason = _verify_predicate_proof(spec, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_witness_cannot_escape_through_existential_result(self):
        spec, steps = self._fixture()
        leaked = {"exists": {"var": "y", "formula": {
            "atom": {"predicate": "R", "args": ["b", "scope_w"]}
        }}}
        steps[4]["formula"] = leaked
        steps[5]["formula"] = leaked
        passed, reason = _verify_predicate_proof(spec, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("exists_elim", reason)

    def test_closed_witness_line_is_not_visible_to_later_equality_rewrite(self):
        spec, steps = self._fixture()
        steps.append({
            "id": "post-close-rewrite",
            "formula": {"atom": {"predicate": "R", "args": ["b", "a"]}},
            "rule": "equality_elim",
            "from": ["equality-premise", "open-witness"],
        })
        passed, reason = _verify_predicate_proof(spec, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)

    def test_existential_elimination_cannot_skip_the_innermost_scope(self):
        spec, steps = self._fixture()
        steps[-1]["discharge"] = "some-other-scope"
        passed, reason = _verify_predicate_proof(spec, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("exists_elim", reason)


class TripleNestedExistentialScopeAuditTests(unittest.TestCase):
    """Audit three nested witness scopes and strict inside-out discharge."""

    @staticmethod
    def _fixture():
        atom = lambda name, term: {"atom": {"predicate": name, "args": [term]}}
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "y", "formula": atom("Q", "y")}}
        exists_s = {"exists": {"var": "z", "formula": atom("S", "z")}}
        bridge = {"forall": {"var": "u", "formula": {
            "implies": [atom("P", "u"), atom("R", "u")]
        }}}
        result = {"exists": {"var": "v", "formula": atom("R", "v")}}
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {"P": ["a"], "Q": ["b"], "S": ["c"], "R": ["a"]},
            "premises": [exists_p, exists_q, exists_s, bridge],
            "conclusion": result,
        }
        proof = {"steps": [
            {"id": "p", "formula": exists_p, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "q", "formula": exists_q, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "s", "formula": exists_s, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "bridge", "formula": bridge, "rule": "premise", "premise_index": 3, "from": []},
            {"id": "open-p", "formula": atom("P", "outer_w"), "rule": "exists_assumption",
             "witness": "outer_w", "scope": "outer", "from": ["p"]},
            {"id": "open-q", "formula": atom("Q", "middle_w"), "rule": "exists_assumption",
             "witness": "middle_w", "scope": "middle", "from": ["q"]},
            {"id": "open-s", "formula": atom("S", "inner_w"), "rule": "exists_assumption",
             "witness": "inner_w", "scope": "inner", "from": ["s"]},
            {"id": "bridge-inst", "formula": {"implies": [atom("P", "outer_w"), atom("R", "outer_w")]},
             "rule": "forall_elim", "individual": "outer_w", "from": ["bridge"]},
            {"id": "derive-r", "formula": atom("R", "outer_w"), "rule": "modus_ponens",
             "from": ["bridge-inst", "open-p"]},
            {"id": "pack-r", "formula": result, "rule": "exists_intro",
             "individual": "outer_w", "from": ["derive-r"]},
            {"id": "close-inner", "formula": result, "rule": "exists_elim",
             "discharge": "inner", "from": ["s", "pack-r"]},
            {"id": "close-middle", "formula": result, "rule": "exists_elim",
             "discharge": "middle", "from": ["q", "close-inner"]},
            {"id": "close-outer", "formula": result, "rule": "exists_elim",
             "discharge": "outer", "from": ["p", "close-middle"]},
        ]}
        return expected, proof

    def test_three_nested_witness_scopes_discharge_inside_out(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_three_nested_scopes_reject_middle_discharge_before_inner(self):
        expected, proof = self._fixture()
        proof["steps"][10]["discharge"] = "middle"
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("exists_elim", reason)

    def test_three_nested_scopes_reject_inner_witness_in_final_result(self):
        expected, proof = self._fixture()
        leaked = {"exists": {"var": "v", "formula": self.atom("R", "inner_w")}}
        proof["steps"][10]["formula"] = leaked
        proof["steps"][11]["formula"] = leaked
        proof["steps"][12]["formula"] = leaked
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("exists_elim", reason)

    @staticmethod
    def atom(name, term):
        return {"atom": {"predicate": name, "args": [term]}}


class ExistentialScopeNestingResourceBoundaryAuditTests(unittest.TestCase):
    @staticmethod
    def _fixture(depth):
        domain = ["a", "b"]
        premises = []
        steps = []
        for index in range(depth):
            predicate = f"P{index}"
            existential = {"exists": {"var": "x", "formula": {
                "atom": {"predicate": predicate, "args": ["x"]}
            }}}
            premises.append(existential)
            steps.append({
                "id": f"premise-{index}", "formula": existential, "rule": "premise",
                "premise_index": index, "from": [],
            })
        for index in range(depth):
            predicate = f"P{index}"
            steps.append({
                "id": f"open-{index}",
                "formula": {"atom": {"predicate": predicate, "args": [f"w{index}"]}},
                "rule": "exists_assumption", "witness": f"w{index}",
                "scope": f"scope-{index}", "from": [f"premise-{index}"],
            })
        conclusion = {"equals": ["a", "a"]}
        steps.append({
            "id": "independent-conclusion", "formula": conclusion,
            "rule": "equality_intro", "term": "a", "from": [],
        })
        for index in reversed(range(depth)):
            steps.append({
                "id": f"close-{index}", "formula": conclusion,
                "rule": "exists_elim", "discharge": f"scope-{index}",
                "from": [f"premise-{index}", "independent-conclusion" if index == depth - 1 else f"close-{index + 1}"],
            })
        expected = {
            "domain": domain,
            "predicates": {f"P{index}": ["a"] for index in range(depth)},
            "premises": premises,
            "conclusion": conclusion,
        }
        return expected, {"steps": steps}

    def test_eight_nested_existential_scopes_are_within_documented_limit(self):
        expected, proof = self._fixture(8)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_ninth_nested_existential_scope_exceeds_limit(self):
        expected, proof = self._fixture(9)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("exists_assumption", reason)

    def _fixture_at_step_limit(self, filler_count):
        expected, proof = self._fixture(8)
        # Keep all eight scopes active while filling the trace with valid,
        # witness-independent reflexive equality derivations.
        filler = [{
            "id": f"scope-filler-{index}",
            "formula": {"equals": ["a", "a"]},
            "rule": "equality_intro", "term": "a", "from": [],
        } for index in range(filler_count)]
        proof["steps"][16:16] = filler
        return expected, proof

    def test_eight_nested_scopes_close_at_exactly_128_steps(self):
        expected, proof = self._fixture_at_step_limit(103)
        self.assertEqual(len(proof["steps"]), 128)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_eight_nested_scopes_at_129_steps_are_rejected_by_step_limit(self):
        expected, proof = self._fixture_at_step_limit(104)
        self.assertEqual(len(proof["steps"]), 129)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("128-step limit", reason)

    def test_equality_rewrite_inside_all_eight_nested_scopes_then_discharge(self):
        expected, proof = self._fixture(8)
        equality = {"equals": ["a", "b"]}
        expected["premises"].append(equality)
        proof["steps"].insert(8, {
            "id": "equality-premise", "formula": equality,
            "rule": "premise", "premise_index": 8, "from": [],
        })
        # All eight witness scopes are active at this point. Derive a
        # witness-independent equality rewrite before closing them inside-out.
        proof["steps"][17]["id"] = "reflexivity-inside-scopes"
        proof["steps"][17]["formula"] = {"equals": ["a", "a"]}
        proof["steps"][17]["rule"] = "equality_intro"
        proof["steps"][17]["term"] = "a"
        proof["steps"][17]["from"] = []
        proof["steps"].insert(18, {
            "id": "rewrite-inside-eight-scopes",
            # Replacing both occurrences of a in a=a yields b=b. This keeps
            # the rewritten equality valid in the finite interpretation.
            "formula": {"equals": ["b", "b"]},
            "rule": "equality_elim",
            "from": ["equality-premise", "reflexivity-inside-scopes"],
        })
        proof["steps"][19]["from"] = [
            "premise-7", "rewrite-inside-eight-scopes"
        ]
        # Existential elimination's result must be identical at each close.
        for step in proof["steps"][19:]:
            if step["rule"] == "exists_elim":
                step["formula"] = {"equals": ["b", "b"]}
        expected["conclusion"] = {"equals": ["b", "b"]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_closed_eight_level_witnesses_cannot_be_reused_by_equality_rule(self):
        for target_index in range(8):
            with self.subTest(closed_scope=target_index):
                expected, proof = self._fixture(8)
                equality = {"equals": ["a", "b"]}
                expected["premises"].append(equality)
                proof["steps"].insert(8, {
                    "id": "equality-premise", "formula": equality,
                    "rule": "premise", "premise_index": 8, "from": [],
                })
                # Put a domain-valid derivation inside the target scope. The
                # later equality step must fail because its source line is no
                # longer visible after that scope (and its descendants) close.
                scoped_line = {
                    "id": f"scoped-equality-{target_index}",
                    "formula": {"equals": ["a", "a"]},
                    "rule": "equality_intro", "term": "a", "from": [],
                }
                proof["steps"].insert(10 + target_index, scoped_line)
                proof["steps"].append({
                    "id": "reuse-closed-witness",
                    "formula": {"equals": ["b", "a"]},
                    "rule": "equality_elim",
                    "from": ["equality-premise", scoped_line["id"]],
                })
                passed, reason = _verify_predicate_proof(expected, proof)
                self.assertFalse(passed)
                self.assertIn("outside the active assumption scopes", reason)


class ExistentialQuantifierEqualityCompositionAuditTests(unittest.TestCase):
    """Compose witness discharge, universal introduction, and equality rewrite."""

    @staticmethod
    def _fixture():
        atom = lambda name, *terms: {
            "atom": {"predicate": name, "args": list(terms)}
        }
        exists_p = {"exists": {"var": "z", "formula": atom("P", "z")}}
        equality = {"equals": ["a", "b"]}
        universal = {"forall": {"var": "z", "formula": atom("R", "a", "z")}}
        instantiated = atom("R", "a", "c")
        generalized = {"forall": {"var": "x", "formula": atom("R", "a", "x")}}
        rewritten = {"forall": {"var": "x", "formula": atom("R", "b", "x")}}
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {"P": ["a"]},
            "relations": {"R": [
                ["a", "a"], ["a", "b"], ["a", "c"],
                ["b", "a"], ["b", "b"], ["b", "c"],
            ]},
            "relation_arities": {"R": 2},
            "premises": [exists_p, equality, universal],
            "conclusion": rewritten,
        }
        steps = [
            {"id": "exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "eq-ab", "formula": equality, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "all-r-a", "formula": universal, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "open-witness", "formula": atom("P", "scope_w"),
             "rule": "exists_assumption", "witness": "scope_w",
             "scope": "existential-scope", "from": ["exists-p"]},
            {"id": "instantiate-r", "formula": instantiated,
             "rule": "forall_elim", "individual": "c", "from": ["all-r-a"]},
            {"id": "generalize-c", "formula": generalized,
             "rule": "forall_intro", "individual": "c", "variable": "x",
             "from": ["instantiate-r"]},
            {"id": "rewrite-under-forall", "formula": rewritten,
             "rule": "equality_elim", "from": ["eq-ab", "generalize-c"]},
            {"id": "close-existential", "formula": rewritten,
             "rule": "exists_elim", "discharge": "existential-scope",
             "from": ["exists-p", "rewrite-under-forall"]},
        ]
        return expected, steps

    def test_universal_generalization_and_equality_rewrite_inside_witness_scope(self):
        expected, steps = self._fixture()
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_witness_cannot_be_used_as_universal_generalization_individual(self):
        expected, steps = self._fixture()
        steps[5]["individual"] = "scope_w"
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("forall_intro", reason)

    def test_scope_discharge_rejects_a_rewritten_formula_with_wrong_constant(self):
        expected, steps = self._fixture()
        wrong = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "R", "args": ["c", "x"]}
        }}}
        steps[6]["formula"] = wrong
        steps[7]["formula"] = wrong
        expected["conclusion"] = wrong
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("equality_elim", reason)


class ExistentialQuantifierEqualityStepBoundaryAuditTests(unittest.TestCase):
    """Check mixed quantifier/equality/scope traces at the global step boundary."""

    @staticmethod
    def _padded_trace(filler_count):
        expected, steps = ExistentialQuantifierEqualityCompositionAuditTests._fixture()
        fillers = [{
            "id": f"mixed-boundary-{index}",
            "formula": {"equals": ["a", "a"]},
            "rule": "equality_intro", "term": "a", "from": [],
        } for index in range(filler_count)]
        # Keep the existential witness scope active through all filler steps.
        steps[7:7] = fillers
        return expected, steps

    def test_mixed_quantifier_equality_scope_trace_at_128_steps_is_accepted(self):
        expected, steps = self._padded_trace(120)
        self.assertEqual(len(steps), 128)
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_mixed_quantifier_equality_scope_trace_at_129_steps_is_rejected(self):
        expected, steps = self._padded_trace(121)
        self.assertEqual(len(steps), 129)
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("128-step limit", reason)

    def test_invalid_equality_target_is_still_rejected_at_128_steps(self):
        expected, steps = self._padded_trace(120)
        steps[6]["formula"] = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "R", "args": ["c", "x"]}
        }}}
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("equality_elim", reason)


class NestedExistentialQuantifierEqualityUniversalAuditTests(unittest.TestCase):
    """Exercise nested eigenvariable scopes around an independent equality pipeline."""

    @staticmethod
    def _fixture():
        unary = lambda predicate, term: {"atom": {"predicate": predicate, "args": [term]}}
        binary = lambda left, right: {"atom": {"predicate": "R", "args": [left, right]}}
        exists_p = {"exists": {"var": "z", "formula": unary("P", "z")}}
        exists_q = {"exists": {"var": "y", "formula": unary("Q", "y")}}
        equality = {"equals": ["a", "b"]}
        universal = {"forall": {"var": "u", "formula": binary("a", "u")}}
        instantiated = binary("a", "c")
        generalized = {"forall": {"var": "x", "formula": binary("a", "x")}}
        rewritten = {"forall": {"var": "x", "formula": binary("b", "x")}}
        packaged_p = {"exists": {"var": "t", "formula": unary("P", "t")}}
        packaged_q = {"exists": {"var": "s", "formula": unary("Q", "s")}}
        pair = {"and": [packaged_p, packaged_q]}
        result = {"and": [pair, rewritten]}
        relation = [[left, right] for left in ["a", "b", "c"] for right in ["a", "b", "c"]]
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {"P": ["a"], "Q": ["b"]},
            "relations": {"R": relation},
            "relation_arities": {"R": 2},
            "premises": [exists_p, exists_q, equality, universal],
            "conclusion": result,
        }
        steps = [
            {"id": "exists-p", "formula": exists_p, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "exists-q", "formula": exists_q, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "eq-ab", "formula": equality, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "all-r", "formula": universal, "rule": "premise", "premise_index": 3, "from": []},
            {"id": "open-outer", "formula": unary("P", "outer_w"),
             "rule": "exists_assumption", "witness": "outer_w", "scope": "outer-scope", "from": ["exists-p"]},
            {"id": "open-inner", "formula": unary("Q", "inner_w"),
             "rule": "exists_assumption", "witness": "inner_w", "scope": "inner-scope", "from": ["exists-q"]},
            {"id": "instantiate-c", "formula": instantiated,
             "rule": "forall_elim", "individual": "c", "from": ["all-r"]},
            {"id": "generalize-c", "formula": generalized,
             "rule": "forall_intro", "individual": "c", "variable": "x", "from": ["instantiate-c"]},
            {"id": "rewrite-under-scopes", "formula": rewritten,
             "rule": "equality_elim", "from": ["eq-ab", "generalize-c"]},
            {"id": "pack-outer", "formula": packaged_p,
             "rule": "exists_intro", "individual": "outer_w", "from": ["open-outer"]},
            {"id": "pack-inner", "formula": packaged_q,
             "rule": "exists_intro", "individual": "inner_w", "from": ["open-inner"]},
            {"id": "combine-existentials", "formula": pair,
             "rule": "and_intro", "from": ["pack-outer", "pack-inner"]},
            {"id": "combine-equality-result", "formula": result,
             "rule": "and_intro", "from": ["combine-existentials", "rewrite-under-scopes"]},
            {"id": "close-inner", "formula": result, "rule": "exists_elim",
             "discharge": "inner-scope", "from": ["exists-q", "combine-equality-result"]},
            {"id": "close-outer", "formula": result, "rule": "exists_elim",
             "discharge": "outer-scope", "from": ["exists-p", "close-inner"]},
        ]
        return expected, steps

    def test_nested_witnesses_close_inside_out_around_quantifier_equality_pipeline(self):
        expected, steps = self._fixture()
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_inner_scope_cannot_discharge_outer_scope_first(self):
        expected, steps = self._fixture()
        steps[13]["discharge"] = "outer-scope"
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("exists_elim", reason)

    def test_outer_witness_cannot_be_universally_generalized_while_active(self):
        expected, steps = self._fixture()
        reflexive = {"equals": ["outer_w", "outer_w"]}
        generalized_reflexive = {"forall": {"var": "x", "formula": {"equals": ["x", "x"]}}}
        steps[5:5] = [
            {"id": "outer-witness-reflexive", "formula": reflexive,
             "rule": "equality_intro", "term": "outer_w", "from": []},
            {"id": "invalid-outer-generalization", "formula": generalized_reflexive,
             "rule": "forall_intro", "individual": "outer_w", "variable": "x",
             "from": ["outer-witness-reflexive"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("forall_intro", reason)

    def test_closed_inner_witness_line_cannot_be_reused_after_discharge(self):
        expected, steps = self._fixture()
        packaged_q = {"exists": {"var": "s", "formula": {
            "atom": {"predicate": "Q", "args": ["s"]}
        }}}
        steps.append({"id": "reuse-closed-inner", "formula": packaged_q,
                      "rule": "exists_intro", "individual": "inner_w",
                      "from": ["open-inner"]})
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)

    def test_closed_outer_witness_line_cannot_be_reused_after_discharge(self):
        expected, steps = self._fixture()
        packaged_p = {"exists": {"var": "t", "formula": {
            "atom": {"predicate": "P", "args": ["t"]}
        }}}
        steps.append({"id": "reuse-closed-outer", "formula": packaged_p,
                      "rule": "exists_intro", "individual": "outer_w",
                      "from": ["open-outer"]})
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)



class TripleNestedExistentialReductioCompositionAuditTests(unittest.TestCase):
    """Compose three eigenvariable scopes with an inner reductio branch."""

    @staticmethod
    def _fixture():
        expected, proof = TripleNestedExistentialScopeAuditTests._fixture()
        atom = TripleNestedExistentialScopeAuditTests.atom
        reductio_steps = [
            {"id": "assume-not-r", "formula": {"not": atom("R", "outer_w")},
             "rule": "assumption", "scope": "reductio", "from": []},
            {"id": "derive-false", "formula": {"false": True},
             "rule": "contradiction", "from": ["derive-r", "assume-not-r"]},
            {"id": "recover-r", "formula": atom("R", "outer_w"),
             "rule": "proof_by_contradiction", "discharge": "reductio",
             "from": ["derive-false"]},
        ]
        pack_index = next(i for i, step in enumerate(proof["steps"]) if step["id"] == "pack-r")
        proof["steps"][pack_index:pack_index] = reductio_steps
        next(step for step in proof["steps"] if step["id"] == "pack-r")["from"] = ["recover-r"]
        return expected, proof

    def test_three_witness_scopes_accept_inner_reductio_before_discharge(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_reductio_cannot_discharge_outer_witness_while_inner_scopes_are_open(self):
        expected, proof = self._fixture()
        recover = next(step for step in proof["steps"] if step["id"] == "recover-r")
        recover["discharge"] = "outer"
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("proof_by_contradiction", reason)

    def test_closed_reductio_assumption_cannot_be_reused_after_witness_discharge(self):
        expected, proof = self._fixture()
        proof["steps"].append({
            "id": "reuse-closed-reductio-assumption",
            "formula": {"false": True},
            "rule": "contradiction",
            "from": ["derive-r", "assume-not-r"],
        })
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)



class TripleWitnessReductioImplicationDischargeAuditTests(unittest.TestCase):
    """Exercise reductio and implication discharge across three witness scopes."""

    @staticmethod
    def _fixture():
        expected, proof = TripleNestedExistentialReductioCompositionAuditTests._fixture()
        atom = TripleNestedExistentialScopeAuditTests.atom
        antecedent = atom("A", "a")
        result = expected["conclusion"]
        combined = {"and": [antecedent, result]}
        expected["predicates"]["A"] = ["a"]
        expected["conclusion"] = {"implies": [antecedent, combined]}

        open_assumption = {
            "id": "assume-a", "formula": antecedent, "rule": "assumption",
            "scope": "antecedent-scope", "from": [],
        }
        # The antecedent assumption is outermost so the three existential
        # witness scopes and the reductio branch can close before it.
        insert_at = next(i for i, step in enumerate(proof["steps"]) if step["id"] == "open-p")
        proof["steps"].insert(insert_at, open_assumption)

        pack_index = next(i for i, step in enumerate(proof["steps"]) if step["id"] == "pack-r")
        proof["steps"].insert(pack_index + 1, {
            "id": "combine-a-and-exists-r", "formula": combined,
            "rule": "and_intro", "from": ["assume-a", "pack-r"],
        })
        for step_id in ("close-inner", "close-middle", "close-outer"):
            step = next(step for step in proof["steps"] if step["id"] == step_id)
            step["formula"] = combined
        proof["steps"][-1]["from"] = ["s", "combine-a-and-exists-r"] if proof["steps"][-1]["id"] == "close-inner" else proof["steps"][-1]["from"]
        # Rewire the three existential discharges to carry the witness-free conjunction.
        next(step for step in proof["steps"] if step["id"] == "close-inner")["from"] = ["s", "combine-a-and-exists-r"]
        next(step for step in proof["steps"] if step["id"] == "close-middle")["from"] = ["q", "close-inner"]
        next(step for step in proof["steps"] if step["id"] == "close-outer")["from"] = ["p", "close-middle"]
        proof["steps"].append({
            "id": "close-antecedent", "formula": expected["conclusion"],
            "rule": "implication_intro", "discharge": "antecedent-scope",
            "from": ["assume-a", "close-outer"],
        })
        return expected, proof

    def test_reductio_and_implication_discharge_survive_three_witness_closures(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_antecedent_scope_cannot_close_before_existential_witness_scopes(self):
        expected, proof = self._fixture()
        close = proof["steps"].pop()
        # Attempt to discharge the outer antecedent while the innermost
        # existential witness scope is still active. Both references exist,
        # so the rejection must come from implication-scope validation.
        close["from"] = ["assume-a", "combine-a-and-exists-r"]
        close_index = next(i for i, step in enumerate(proof["steps"]) if step["id"] == "close-inner")
        proof["steps"].insert(close_index, close)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("implication_intro", reason)

    def test_conjunction_cannot_export_inner_witness_through_existential_elimination(self):
        expected, proof = self._fixture()
        combined = next(step for step in proof["steps"] if step["id"] == "combine-a-and-exists-r")
        leaked = {"and": [
            combined["formula"],
            {"atom": {"predicate": "S", "args": ["inner_w"]}},
        ]}
        proof["steps"].insert(
            proof["steps"].index(combined) + 1,
            {"id": "leak-inner-through-conjunction", "formula": leaked,
             "rule": "and_intro", "from": ["combine-a-and-exists-r", "open-s"]},
        )
        close_inner = next(step for step in proof["steps"] if step["id"] == "close-inner")
        close_inner["formula"] = leaked
        close_inner["from"] = ["s", "leak-inner-through-conjunction"]
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("exists_elim", reason)


class DisjunctionEqualityRewriteBranchCompositionAuditTests(unittest.TestCase):
    """Compose branch-local biconditional elimination and equality rewriting."""

    @staticmethod
    def _fixture(reuse_left_branch=False):
        atom = lambda name, term: {"atom": {"predicate": name, "args": [term]}}
        p_a, q_a = atom("P", "a"), atom("Q", "a")
        r_a, r_b = atom("R", "a"), atom("R", "b")
        disjunction = {"or": [p_a, q_a]}
        equality = {"equals": ["a", "b"]}
        iff_p, iff_q = {"iff": [p_a, r_a]}, {"iff": [q_a, r_a]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["a"], "R": ["a", "b"]},
            "premises": [disjunction, equality, iff_p, iff_q],
            "conclusion": r_b,
        }
        steps = [
            {"id": "cases", "formula": disjunction, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "eq-ab", "formula": equality, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "iff-p", "formula": iff_p, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "iff-q", "formula": iff_q, "rule": "premise", "premise_index": 3, "from": []},
            {"id": "assume-p", "formula": p_a, "rule": "assumption", "scope": "left-case", "from": []},
            {"id": "derive-r-left", "formula": r_a, "rule": "iff_elim", "from": ["iff-p", "assume-p"]},
            {"id": "rewrite-left", "formula": r_b, "rule": "equality_elim", "from": ["eq-ab", "derive-r-left"]},
            {"id": "close-left", "formula": {"implies": [p_a, r_b]}, "rule": "implication_intro",
             "discharge": "left-case", "from": ["assume-p", "rewrite-left"]},
            {"id": "assume-q", "formula": q_a, "rule": "assumption", "scope": "right-case", "from": []},
            {"id": "derive-r-right", "formula": r_a, "rule": "iff_elim", "from": ["iff-q", "assume-q"]},
        ]
        if reuse_left_branch:
            steps.append({"id": "illegal-cross-branch-reuse", "formula": r_b,
                          "rule": "equality_elim", "from": ["eq-ab", "rewrite-left"]})
            right_result_ref = "illegal-cross-branch-reuse"
        else:
            steps.append({"id": "rewrite-right", "formula": r_b, "rule": "equality_elim",
                          "from": ["eq-ab", "derive-r-right"]})
            right_result_ref = "rewrite-right"
        steps.extend([
            {"id": "close-right", "formula": {"implies": [q_a, r_b]}, "rule": "implication_intro",
             "discharge": "right-case", "from": ["assume-q", right_result_ref]},
            {"id": "combine-cases", "formula": r_b, "rule": "or_elim",
             "from": ["cases", "close-left", "close-right"]},
        ])
        return expected, {"steps": steps}

    def test_biconditional_and_equality_rules_compose_in_each_case_branch(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_sibling_branch_cannot_reuse_closed_branch_equality_result(self):
        expected, proof = self._fixture(reuse_left_branch=True)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)

class ExistentialWitnessDisjunctionEliminationCompositionTests(unittest.TestCase):
    """Exercise case analysis while an existential witness scope is active."""

    @staticmethod
    def _fixture(leak_sibling=False):
        atom = lambda name, term: {"atom": {"predicate": name, "args": [term]}}
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        p_rule = {"forall": {"var": "x", "formula": {"iff": [atom("P", "x"), atom("T", "a")]}}}
        q_rule = {"forall": {"var": "x", "formula": {"iff": [atom("Q", "x"), atom("T", "a")]}}}
        p_w, q_w, target = atom("P", "w"), atom("Q", "w"), atom("T", "a")
        cases = {"or": [p_w, q_w]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["a", "b"], "T": ["a"]},
            "premises": [exists_p, p_rule, q_rule],
            "conclusion": target,
        }
        steps = [
            {"id": "prem-exists", "formula": exists_p, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "prem-p-rule", "formula": p_rule, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "prem-q-rule", "formula": q_rule, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "open-witness", "formula": p_w, "rule": "exists_assumption",
             "witness": "w", "scope": "witness-scope", "from": ["prem-exists"]},
            {"id": "introduce-cases", "formula": cases, "rule": "or_intro", "from": ["open-witness"]},
            {"id": "assume-p-case", "formula": p_w, "rule": "assumption", "scope": "p-case", "from": []},
            {"id": "instantiate-p", "formula": {"iff": [p_w, target]}, "rule": "forall_elim",
             "individual": "w", "from": ["prem-p-rule"]},
            {"id": "derive-p-target", "formula": target, "rule": "iff_elim",
             "from": ["instantiate-p", "assume-p-case"]},
            {"id": "close-p-case", "formula": {"implies": [p_w, target]},
             "rule": "implication_intro", "discharge": "p-case",
             "from": ["assume-p-case", "derive-p-target"]},
            {"id": "assume-q-case", "formula": q_w, "rule": "assumption", "scope": "q-case", "from": []},
            {"id": "instantiate-q", "formula": {"iff": [q_w, target]}, "rule": "forall_elim",
             "individual": "w", "from": ["prem-q-rule"]},
            {"id": "derive-q-target", "formula": target, "rule": "iff_elim",
             "from": ["instantiate-q", "assume-q-case"]},
        ]
        if leak_sibling:
            steps.append({"id": "illegal-reuse", "formula": target, "rule": "iff_elim",
                          "from": ["instantiate-p", "assume-q-case"]})
            q_result = "illegal-reuse"
        else:
            q_result = "derive-q-target"
        steps.extend([
            {"id": "close-q-case", "formula": {"implies": [q_w, target]},
             "rule": "implication_intro", "discharge": "q-case",
             "from": ["assume-q-case", q_result]},
            {"id": "merge-cases", "formula": target, "rule": "or_elim",
             "from": ["introduce-cases", "close-p-case", "close-q-case"]},
            {"id": "close-witness", "formula": target, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["prem-exists", "merge-cases"]},
        ])
        return expected, {"steps": steps}

    def test_disjunction_elimination_completes_inside_existential_witness_scope(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_disjunction_branch_cannot_reuse_sibling_iff_instantiation(self):
        expected, proof = self._fixture(leak_sibling=True)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)

class ExistentialDisjunctionReductioCompositionTests(unittest.TestCase):
    """Check reductio nested in a disjunction branch under an existential witness."""

    @staticmethod
    def _fixture(close_branch_early=False):
        atom = lambda name, term: {"atom": {"predicate": name, "args": [term]}}
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        p_rule = {"forall": {"var": "x", "formula": {"iff": [atom("P", "x"), atom("T", "a")]}}}
        q_rule = {"forall": {"var": "x", "formula": {"iff": [atom("Q", "x"), atom("T", "a")]}}}
        p_w, q_w, target = atom("P", "w"), atom("Q", "w"), atom("T", "a")
        not_target = {"not": target}
        cases = {"or": [p_w, q_w]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a", "b"], "Q": ["a", "b"], "T": ["a", "b"]},
            "premises": [exists_p, p_rule, q_rule],
            "conclusion": target,
        }
        steps = [
            {"id": "prem-exists", "formula": exists_p, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "prem-p-rule", "formula": p_rule, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "prem-q-rule", "formula": q_rule, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "open-witness", "formula": p_w, "rule": "exists_assumption",
             "witness": "w", "scope": "witness-scope", "from": ["prem-exists"]},
            {"id": "introduce-cases", "formula": cases, "rule": "or_intro", "from": ["open-witness"]},
            {"id": "assume-p-case", "formula": p_w, "rule": "assumption", "scope": "p-case", "from": []},
            {"id": "instantiate-p", "formula": {"iff": [p_w, target]}, "rule": "forall_elim",
             "individual": "w", "from": ["prem-p-rule"]},
            {"id": "derive-p-target", "formula": target, "rule": "iff_elim",
             "from": ["instantiate-p", "assume-p-case"]},
            {"id": "assume-not-target", "formula": not_target, "rule": "assumption",
             "scope": "not-target-scope", "from": []},
            {"id": "derive-contradiction", "formula": {"false": True}, "rule": "contradiction",
             "from": ["derive-p-target", "assume-not-target"]},
        ]
        if close_branch_early:
            steps.append({
                "id": "close-p-too-early", "formula": {"implies": [p_w, target]},
                "rule": "implication_intro", "discharge": "p-case",
                "from": ["assume-p-case", "derive-contradiction"],
            })
        else:
            steps.extend([
                {"id": "left-by-contradiction", "formula": target, "rule": "proof_by_contradiction",
                 "discharge": "not-target-scope", "from": ["derive-contradiction"]},
                {"id": "close-p-case", "formula": {"implies": [p_w, target]},
                 "rule": "implication_intro", "discharge": "p-case",
                 "from": ["assume-p-case", "left-by-contradiction"]},
            ])
        steps.extend([
            {"id": "assume-q-case", "formula": q_w, "rule": "assumption", "scope": "q-case", "from": []},
            {"id": "instantiate-q", "formula": {"iff": [q_w, target]}, "rule": "forall_elim",
             "individual": "w", "from": ["prem-q-rule"]},
            {"id": "derive-q-target", "formula": target, "rule": "iff_elim",
             "from": ["instantiate-q", "assume-q-case"]},
            {"id": "close-q-case", "formula": {"implies": [q_w, target]},
             "rule": "implication_intro", "discharge": "q-case",
             "from": ["assume-q-case", "derive-q-target"]},
            {"id": "merge-cases", "formula": target, "rule": "or_elim",
             "from": ["introduce-cases",
                      "close-p-too-early" if close_branch_early else "close-p-case",
                      "close-q-case"]},
            {"id": "close-witness", "formula": target, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["prem-exists", "merge-cases"]},
        ])
        return expected, {"steps": steps}

    def test_reductio_inside_case_branch_closes_before_branch_and_witness(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_case_branch_cannot_close_while_its_reductio_assumption_is_open(self):
        expected, proof = self._fixture(close_branch_early=True)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'implication_intro' derivation", reason)

class ExistentialDisjunctionReductioUniversalIntroductionCompositionTests(unittest.TestCase):
    """Generalize a fresh arbitrary individual after branch-local reductio."""

    @staticmethod
    def _fixture(generalize_witness=False):
        atom = lambda name, term: {"atom": {"predicate": name, "args": [term]}}
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        p_bridge = {"forall": {"var": "x", "formula": {
            "forall": {"var": "z", "formula": {"iff": [atom("P", "x"), atom("U", "z")]}}
        }}}
        q_bridge = {"forall": {"var": "x", "formula": {
            "forall": {"var": "z", "formula": {"iff": [atom("Q", "x"), atom("U", "z")]}}
        }}}
        p_w, q_w = atom("P", "w"), atom("Q", "w")
        arbitrary = "w" if generalize_witness else "c"
        u_c, u_arbitrary = atom("U", "c"), atom("U", arbitrary)
        target = {"forall": {"var": "y", "formula": atom("U", "y")}}
        cases = {"or": [p_w, q_w]}
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {
                "P": ["a", "b", "c"], "Q": ["a", "b", "c"], "U": ["a", "b", "c"]
            },
            "premises": [exists_p, p_bridge, q_bridge],
            "conclusion": target,
        }
        steps = [
            {"id": "prem-exists", "formula": exists_p, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "prem-p-bridge", "formula": p_bridge, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "prem-q-bridge", "formula": q_bridge, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "open-witness", "formula": p_w, "rule": "exists_assumption",
             "witness": "w", "scope": "witness-scope", "from": ["prem-exists"]},
            {"id": "introduce-cases", "formula": cases, "rule": "or_intro", "from": ["open-witness"]},
            {"id": "assume-p-case", "formula": p_w, "rule": "assumption", "scope": "p-case", "from": []},
            {"id": "instantiate-p-x", "formula": {"forall": {"var": "z", "formula": {
                "iff": [p_w, atom("U", "z")]
            }}}, "rule": "forall_elim", "individual": "w", "from": ["prem-p-bridge"]},
            {"id": "instantiate-p-c", "formula": {"iff": [p_w, u_c]},
             "rule": "forall_elim", "individual": "c", "from": ["instantiate-p-x"]},
            {"id": "derive-u-c", "formula": u_c, "rule": "iff_elim",
             "from": ["instantiate-p-c", "assume-p-case"]},
            {"id": "assume-not-u-c", "formula": {"not": u_c}, "rule": "assumption",
             "scope": "not-u-c", "from": []},
            {"id": "contradiction-p", "formula": {"false": True}, "rule": "contradiction",
             "from": ["derive-u-c", "assume-not-u-c"]},
            {"id": "reductio-p", "formula": u_c, "rule": "proof_by_contradiction",
             "discharge": "not-u-c", "from": ["contradiction-p"]},
        ]
        generalized = {"forall": {"var": "y", "formula": atom("U", "y")}}
        steps.append({
            "id": "generalize-p", "formula": generalized, "rule": "forall_intro",
            "individual": arbitrary, "variable": "y", "from": ["reductio-p"],
        })
        steps.extend([
            {"id": "close-p", "formula": {"implies": [p_w, target]},
             "rule": "implication_intro", "discharge": "p-case",
             "from": ["assume-p-case", "generalize-p"]},
            {"id": "assume-q-case", "formula": q_w, "rule": "assumption", "scope": "q-case", "from": []},
            {"id": "instantiate-q-x", "formula": {"forall": {"var": "z", "formula": {
                "iff": [q_w, atom("U", "z")]
            }}}, "rule": "forall_elim", "individual": "w", "from": ["prem-q-bridge"]},
            {"id": "instantiate-q-c", "formula": {"iff": [q_w, u_c]},
             "rule": "forall_elim", "individual": "c", "from": ["instantiate-q-x"]},
            {"id": "derive-q-u-c", "formula": u_c, "rule": "iff_elim",
             "from": ["instantiate-q-c", "assume-q-case"]},
            {"id": "generalize-q", "formula": target, "rule": "forall_intro",
             "individual": "c", "variable": "y", "from": ["derive-q-u-c"]},
            {"id": "close-q", "formula": {"implies": [q_w, target]},
             "rule": "implication_intro", "discharge": "q-case",
             "from": ["assume-q-case", "generalize-q"]},
            {"id": "merge-cases", "formula": target, "rule": "or_elim",
             "from": ["introduce-cases", "close-p", "close-q"]},
            {"id": "close-witness", "formula": target, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["prem-exists", "merge-cases"]},
        ])
        return expected, {"steps": steps}

    def test_branch_reductio_then_fresh_universal_generalization_composes(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_universal_generalization_cannot_export_existential_witness(self):
        expected, proof = self._fixture(generalize_witness=True)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'forall_intro' derivation", reason)




class ScopedNegationIntroductionTests(unittest.TestCase):
    """Negation introduction must discharge exactly the assumption it negates."""

    @staticmethod
    def _fixture(wrong_negated_formula=False):
        atom = lambda name: {"atom": {"predicate": name, "args": ["a"]}}
        p, q = atom("P"), atom("Q")
        not_q = {"not": q}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": [], "Q": []},
            "premises": [{"implies": [p, q]}, not_q],
            "conclusion": {"not": p},
        }
        negated = q if wrong_negated_formula else p
        steps = [
            {"id": "premise-implication", "formula": {"implies": [p, q]},
             "rule": "premise", "premise_index": 0, "from": []},
            {"id": "premise-not-q", "formula": not_q,
             "rule": "premise", "premise_index": 1, "from": []},
            {"id": "assume-p", "formula": p, "rule": "assumption",
             "scope": "assume-p-scope", "from": []},
            {"id": "derive-q", "formula": q, "rule": "modus_ponens",
             "from": ["premise-implication", "assume-p"]},
            {"id": "derive-false", "formula": {"false": True}, "rule": "contradiction",
             "from": ["derive-q", "premise-not-q"]},
            {"id": "introduce-negation", "formula": {"not": negated}, "rule": "not_intro",
             "discharge": "assume-p-scope", "from": ["derive-false"]},
        ]
        return expected, {"steps": steps}

    def test_negation_introduction_discharges_matching_assumption(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_negation_introduction_cannot_discharge_a_different_formula(self):
        expected, proof = self._fixture(wrong_negated_formula=True)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'not_intro' derivation", reason)


class ExistentialWitnessNegationIntroductionCompositionTests(unittest.TestCase):
    """Negation introduction must close an inner assumption before witness elimination."""

    @staticmethod
    def _fixture(negate_wrong_formula=False):
        atom = lambda term: {"atom": {"predicate": "P", "args": [term]}}
        not_atom = lambda term: {"not": atom(term)}
        exists_not_p = {"exists": {"var": "x", "formula": not_atom("x")}}
        universal_p = {"forall": {"var": "y", "formula": atom("y")}}
        conclusion = {"not": universal_p}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": []},
            "premises": [exists_not_p],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "prem-exists-not-p", "formula": exists_not_p,
             "rule": "premise", "premise_index": 0, "from": []},
            {"id": "open-counterexample", "formula": not_atom("w"),
             "rule": "exists_assumption", "witness": "w",
             "scope": "witness-scope", "from": ["prem-exists-not-p"]},
            {"id": "assume-universal-p", "formula": universal_p,
             "rule": "assumption", "scope": "universal-scope", "from": []},
            {"id": "instantiate-universal", "formula": atom("w"),
             "rule": "forall_elim", "individual": "w", "from": ["assume-universal-p"]},
            {"id": "derive-contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["instantiate-universal", "open-counterexample"]},
            {"id": "introduce-negation", "formula": (
                {"not": atom("w")} if negate_wrong_formula else conclusion
            ), "rule": "not_intro", "discharge": "universal-scope",
             "from": ["derive-contradiction"]},
            {"id": "close-existential", "formula": conclusion, "rule": "exists_elim",
             "discharge": "witness-scope",
             "from": ["prem-exists-not-p", "introduce-negation"]},
        ]
        return expected, {"steps": steps}

    def test_negation_introduction_composes_inside_existential_witness_scope(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_negation_introduction_cannot_export_a_witness_dependent_formula(self):
        expected, proof = self._fixture(negate_wrong_formula=True)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'not_intro' derivation", reason)


class PredicateExplosionRuleTests(unittest.TestCase):
    @staticmethod
    def _fixture(use_non_contradiction=False):
        atom=lambda name:{"atom":{"predicate":name,"args":["a"]}}
        p,q=atom("P"),atom("Q")
        not_p={"not":p}
        expected={
            "domain":["a"],
            "predicates":{"P":[],"Q":[]},
            "premises":[p,not_p],
            "conclusion":q,
        }
        steps=[
            {"id":"premise-p","formula":p,"rule":"premise","premise_index":0,"from":[]},
            {"id":"premise-not-p","formula":not_p,"rule":"premise","premise_index":1,"from":[]},
            {"id":"derive-false","formula":{"false":True},"rule":"contradiction","from":["premise-p","premise-not-p"]},
            {"id":"derive-q","formula":q,"rule":"false_elim",
             "from":["premise-p" if use_non_contradiction else "derive-false"]},
        ]
        return expected,{"steps":steps}

    def test_predicate_false_elimination_derives_arbitrary_formula(self):
        expected,proof=self._fixture()
        passed,reason=_verify_predicate_proof(expected,proof)
        self.assertTrue(passed,reason)

    def test_predicate_false_elimination_rejects_non_false_source(self):
        expected,proof=self._fixture(use_non_contradiction=True)
        passed,reason=_verify_predicate_proof(expected,proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'false_elim' derivation",reason)


class EqualityReplacementNestedCaptureAuditTests(unittest.TestCase):
    """Equality rewriting must preserve free terms across repeated shadowing binders."""

    @staticmethod
    def _fixture(captured=False, reverse_refs=False):
        equality = {"equals": ["a", "y"]}
        atom = lambda left, right: {
            "atom": {"predicate": "R", "args": [left, right]}
        }
        source = {"forall": {"var": "y", "formula": {
            "exists": {"var": "y", "formula": atom("a", "y")}
        }}}
        conclusion = {"forall": {"var": "z", "formula": {
            "exists": {"var": "w", "formula": (
                atom("y", "y") if captured else atom("y", "w")
            )}
        }}}
        expected = {
            "domain": ["a", "y", "z"],
            "predicates": {},
            "relations": {"R": [
                [left, right]
                for left in ("a", "y", "z")
                for right in ("a", "y", "z")
            ]},
            "relation_arities": {"R": 2},
            "premises": [equality, source],
            "conclusion": conclusion,
        }
        refs = ["source", "equality"] if reverse_refs else ["equality", "source"]
        proof = {"steps": [
            {"id": "equality", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "source", "formula": source, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "rewrite", "formula": conclusion, "rule": "equality_elim",
             "from": refs},
        ]}
        return expected, proof

    def test_equality_rewrite_alpha_renames_repeated_shadowing_binders(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_equality_rewrite_accepts_reversed_reference_order(self):
        expected, proof = self._fixture(reverse_refs=True)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_equality_rewrite_rejects_free_term_capture_under_nested_binders(self):
        expected, proof = self._fixture(captured=True)
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed, "equality rewriting captured a free individual")


class PredicateSelectiveEqualitySubstitutionTests(unittest.TestCase):
    """Equality elimination may rewrite selected occurrences, not only every occurrence."""

    @staticmethod
    def _proof(target):
        equality = {"equals": ["a", "b"]}
        source = {"atom": {"predicate": "R", "args": ["a", "a"]}}
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {},
            "relations": {"R": [
                [left, right]
                for left in ("a", "b", "c")
                for right in ("a", "b", "c")
            ]},
            "relation_arities": {"R": 2},
            "premises": [equality, source],
            "conclusion": target,
        }
        proof = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "source", "formula": source, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "rewrite", "formula": target, "rule": "equality_elim",
             "from": ["eq", "source"]},
        ]}
        return expected, proof

    def test_equality_elim_can_rewrite_only_one_of_repeated_occurrences(self):
        target = {"atom": {"predicate": "R", "args": ["b", "a"]}}
        expected, proof = self._proof(target)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_equality_elim_rejects_unrelated_change_while_rewriting(self):
        target = {"atom": {"predicate": "R", "args": ["b", "c"]}}
        expected, proof = self._proof(target)
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed, "equality elimination accepted an unrelated term change")

    def test_selective_rewrite_preserves_alpha_renamed_bound_variable(self):
        from examples.evaluate_architect_taskbench import _predicate_equality_rewrite_matches

        source = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "R", "args": ["a", "x"]}
        }}}
        target = {"forall": {"var": "z", "formula": {
            "atom": {"predicate": "R", "args": ["b", "z"]}
        }}}
        self.assertTrue(
            _predicate_equality_rewrite_matches(source, target, "a", "b")
        )


class EqualityRewriteImplicationExistentialChainTests(unittest.TestCase):
    """Exercise equality rewriting inside implication before MP and exists-intro."""

    @staticmethod
    def _fixture(rewrite_consequent=False):
        equality = {"equals": ["a", "b"]}
        atom = lambda name, left, right: {"atom": {"predicate": name, "args": [left, right]}}
        universal = {"forall": {"var": "x", "formula": {
            "implies": [atom("R", "a", "c"), atom("P", "x", "c")]
        }}}
        instantiated = {"implies": [atom("R", "a", "c"), atom("P", "c", "c")]}
        rewritten = {"implies": [
            atom("R", "b", "c"),
            atom("Q" if rewrite_consequent else "P", "c", "c"),
        ]}
        result = {"exists": {"var": "w", "formula": atom("P", "w", "c")}}
        fact = atom("R", "b", "c")
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {},
            "relations": {"R": [["a", "c"], ["b", "c"]], "P": [["c", "c"]], "Q": []},
            "relation_arities": {"R": 2, "P": 2, "Q": 2},
            "premises": [equality, universal, fact],
            "conclusion": result,
        }
        proof = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "all", "formula": universal, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "fact", "formula": fact, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "instantiate", "formula": instantiated, "rule": "forall_elim",
             "individual": "c", "from": ["all"]},
            {"id": "rewrite", "formula": rewritten, "rule": "equality_elim",
             "from": ["eq", "instantiate"]},
            {"id": "derive", "formula": atom("P", "c", "c"), "rule": "modus_ponens",
             "from": ["rewrite", "fact"]},
            {"id": "exist", "formula": result, "rule": "exists_intro",
             "individual": "c", "from": ["derive"]},
        ]}
        return expected, proof

    def test_equality_rewrite_then_modus_ponens_then_existential_intro(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_chain_rejects_unrelated_change_to_implication_consequent(self):
        expected, proof = self._fixture(rewrite_consequent=True)
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed, "equality chain accepted an unrelated consequent change")


class EqualityRewriteShadowedTargetBinderTests(unittest.TestCase):
    def test_rewrite_rejects_target_name_shadowed_at_a_deeper_binder(self):
        from examples.evaluate_architect_taskbench import _predicate_equality_rewrite_matches

        source = {"forall": {"var": "x", "formula": {
            "forall": {"var": "y", "formula": {
                "atom": {"predicate": "R", "args": ["x", "y"]}
            }}
        }}}
        # The inner target binder shadows the outer target binder name.
        target = {"forall": {"var": "z", "formula": {
            "forall": {"var": "z", "formula": {
                "atom": {"predicate": "R", "args": ["z", "z"]}
            }}
        }}}
        self.assertFalse(
            _predicate_equality_rewrite_matches(source, target, "a", "b"),
            "alpha matching confused two target binders at different depths",
        )



class EqualityRewriteConnectiveShapeTests(unittest.TestCase):
    """Equality matching must fail closed on malformed connective shapes."""

    def test_selective_rewrite_descends_through_negation_and_iff(self):
        from examples.evaluate_architect_taskbench import _predicate_equality_rewrite_matches

        atom = lambda term: {"atom": {"predicate": "R", "args": [term]}}
        source = {"not": {"iff": [atom("a"), atom("a")]}}
        target = {"not": {"iff": [atom("b"), atom("a")]}}
        self.assertTrue(
            _predicate_equality_rewrite_matches(source, target, "a", "b")
        )

    def test_selective_rewrite_can_change_both_iff_sides_independently(self):
        from examples.evaluate_architect_taskbench import _predicate_equality_rewrite_matches

        atom = lambda term: {"atom": {"predicate": "R", "args": [term]}}
        source = {"iff": [atom("a"), atom("a")]}
        target = {"iff": [atom("b"), atom("b")]}
        self.assertTrue(
            _predicate_equality_rewrite_matches(source, target, "a", "b")
        )

    def test_selective_rewrite_rejects_ternary_implication(self):
        from examples.evaluate_architect_taskbench import _predicate_equality_rewrite_matches

        atom = lambda term: {"atom": {"predicate": "R", "args": [term]}}
        source = {"implies": [atom("a"), atom("a"), atom("a")]}
        target = {"implies": [atom("b"), atom("a"), atom("a")]}
        self.assertFalse(
            _predicate_equality_rewrite_matches(source, target, "a", "b")
        )

    def test_selective_rewrite_rejects_empty_conjunction(self):
        from examples.evaluate_architect_taskbench import _predicate_equality_rewrite_matches

        self.assertFalse(
            _predicate_equality_rewrite_matches({"and": []}, {"and": []}, "a", "b")
        )


class EqualityReplacementInputShapeTests(unittest.TestCase):
    """The replacement routine must reject malformed syntax, not normalize it."""

    def test_replacement_rejects_malformed_atom_schema(self):
        from examples.evaluate_architect_taskbench import _predicate_replace_term

        with self.assertRaises(ValueError):
            _predicate_replace_term(
                {"atom": {"predicate": "R", "args": ["a"], "extra": True}},
                "a", "b",
            )

    def test_replacement_rejects_empty_boolean_connectives(self):
        from examples.evaluate_architect_taskbench import _predicate_replace_term

        for operator in ("and", "or"):
            with self.subTest(operator=operator):
                with self.assertRaises(ValueError):
                    _predicate_replace_term({operator: []}, "a", "b")

    def test_replacement_rejects_non_binary_implication_and_iff(self):
        from examples.evaluate_architect_taskbench import _predicate_replace_term

        atom = {"atom": {"predicate": "R", "args": ["a"]}}
        for operator in ("implies", "iff"):
            with self.subTest(operator=operator):
                with self.assertRaises(ValueError):
                    _predicate_replace_term({operator: [atom]}, "a", "b")

    def test_replacement_rejects_quantifier_extra_fields(self):
        from examples.evaluate_architect_taskbench import _predicate_replace_term

        formula = {"forall": {
            "var": "x",
            "formula": {"atom": {"predicate": "R", "args": ["a"]}},
            "metadata": "unexpected",
        }}
        with self.assertRaises(ValueError):
            _predicate_replace_term(formula, "a", "b")


class MultiStepEqualityEliminationChainTests(unittest.TestCase):
    """Sequential equality eliminations must compose without widening their scope."""

    @staticmethod
    def _fixture(second_equality=("b", "c"), final_term="c", reverse_refs=False):
        atom = lambda left, right: {
            "atom": {"predicate": "R", "args": [left, right]}
        }
        equality_ab = {"equals": ["a", "b"]}
        equality_next = {"equals": list(second_equality)}
        fact = atom("a", "d")
        after_first = atom("b", "d")
        final = atom(final_term, "d")
        expected = {
            "domain": ["a", "b", "c", "d", "e"],
            "predicates": {},
            "relations": {"R": [
                ["a", "d"], ["b", "d"], ["c", "d"], ["e", "d"]
            ]},
            "relation_arities": {"R": 2},
            "premises": [equality_ab, equality_next, fact],
            "conclusion": final,
        }
        first_refs = ["fact", "eq_ab"] if reverse_refs else ["eq_ab", "fact"]
        second_refs = ["first", "eq_next"] if reverse_refs else ["eq_next", "first"]
        proof = {"steps": [
            {"id": "eq_ab", "formula": equality_ab, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "eq_next", "formula": equality_next, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "fact", "formula": fact, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "first", "formula": after_first, "rule": "equality_elim",
             "from": first_refs},
            {"id": "second", "formula": final, "rule": "equality_elim",
             "from": second_refs},
        ]}
        return expected, proof

    def test_two_sequential_equality_eliminations_compose(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_chain_accepts_reversed_equality_orientation_and_reference_order(self):
        expected, proof = self._fixture(second_equality=("c", "b"), reverse_refs=True)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_chain_rejects_a_second_equality_with_unrelated_endpoints(self):
        expected, proof = self._fixture(second_equality=("d", "e"))
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed, "a disconnected equality was accepted as a rewrite step")

    def test_chain_rejects_skipping_an_intermediate_term(self):
        expected, proof = self._fixture(final_term="e")
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed, "equality chain skipped the required intermediate equality")


class EqualityTransitivityToEliminationTests(unittest.TestCase):
    """A transitive equality must be usable by a later substitution step."""

    @staticmethod
    def _fixture(second_equality=("b", "c"), reverse_refs=False):
        equality_ab = {"equals": ["a", "b"]}
        equality_next = {"equals": list(second_equality)}
        equality_ac = {"equals": ["a", "c"]}
        fact = {"atom": {"predicate": "R", "args": ["a", "d"]}}
        conclusion = {"atom": {"predicate": "R", "args": ["c", "d"]}}
        expected = {
            "domain": ["a", "b", "c", "d", "e"],
            "predicates": {},
            "relations": {"R": [["a", "d"], ["c", "d"]]},
            "relation_arities": {"R": 2},
            "premises": [equality_ab, equality_next, fact],
            "conclusion": conclusion,
        }
        transitivity_refs = ["eq_next", "eq_ab"] if reverse_refs else ["eq_ab", "eq_next"]
        rewrite_refs = ["fact", "eq_ac"] if reverse_refs else ["eq_ac", "fact"]
        proof = {"steps": [
            {"id": "eq_ab", "formula": equality_ab, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "eq_next", "formula": equality_next, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "fact", "formula": fact, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "eq_ac", "formula": equality_ac, "rule": "equality_transitivity",
             "from": transitivity_refs},
            {"id": "rewrite", "formula": conclusion, "rule": "equality_elim",
             "from": rewrite_refs},
        ]}
        return expected, proof

    def test_transitive_equality_can_drive_a_later_rewrite(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_combined_chain_accepts_reversed_reference_order(self):
        expected, proof = self._fixture(reverse_refs=True)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_disconnected_equalities_cannot_create_a_transitive_rewrite(self):
        expected, proof = self._fixture(second_equality=("d", "e"))
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed, "disconnected equality premises produced a usable transitive equality")


class EqualityEliminationQuantifierCaptureIntegrationTests(unittest.TestCase):
    """Free-term rewriting under quantifiers must alpha-rename conflicting binders."""

    @staticmethod
    def _proof(source, target, equality=("a", "x")):
        equality_formula = {"equals": list(equality)}
        expected = {
            "domain": ["a", "x", "y", "z"],
            "predicates": {},
            "relations": {"R": [
                [left, right]
                for left in ("a", "x", "y", "z")
                for right in ("a", "x", "y", "z")
            ]},
            "relation_arities": {"R": 2},
            "premises": [equality_formula, source],
            "conclusion": target,
        }
        proof = {"steps": [
            {"id": "eq", "formula": equality_formula, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "source", "formula": source, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "rewrite", "formula": target, "rule": "equality_elim",
             "from": ["eq", "source"]},
        ]}
        return expected, proof

    @staticmethod
    def _atom(left, right):
        return {"atom": {"predicate": "R", "args": [left, right]}}

    def test_forall_binder_is_alpha_renamed_before_free_term_replacement(self):
        source = {"forall": {"var": "x", "formula": self._atom("a", "x")}}
        target = {"forall": {"var": "z", "formula": self._atom("x", "z")}}
        expected, proof = self._proof(source, target)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_exists_binder_is_alpha_renamed_before_free_term_replacement(self):
        source = {"exists": {"var": "x", "formula": self._atom("a", "x")}}
        target = {"exists": {"var": "z", "formula": self._atom("x", "z")}}
        expected, proof = self._proof(source, target)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_forall_capture_is_rejected_when_target_binder_is_not_renamed(self):
        source = {"forall": {"var": "x", "formula": self._atom("a", "x")}}
        target = {"forall": {"var": "x", "formula": self._atom("x", "x")}}
        expected, proof = self._proof(source, target)
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed, "equality elimination captured a free term under forall")

    def test_exists_capture_is_rejected_when_target_binder_is_not_renamed(self):
        source = {"exists": {"var": "x", "formula": self._atom("a", "x")}}
        target = {"exists": {"var": "x", "formula": self._atom("x", "x")}}
        expected, proof = self._proof(source, target)
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed, "equality elimination captured a free term under exists")


class AlphaRenameInputValidationTests(unittest.TestCase):
    """Internal binder renaming must reject malformed formula nodes fail-closed."""

    def test_alpha_rename_rejects_atom_extra_fields_and_non_string_terms(self):
        from examples.evaluate_architect_taskbench import _predicate_rename_bound_variable

        malformed = [
            {"atom": {"predicate": "R", "args": ["x"], "extra": True}},
            {"atom": {"predicate": "R", "args": ["x", 3]}},
            {"atom": {"predicate": "not-valid!", "args": ["x"]}},
        ]
        for formula in malformed:
            with self.subTest(formula=formula):
                with self.assertRaises(ValueError):
                    _predicate_rename_bound_variable(formula, "x", "z")

    def test_alpha_rename_rejects_empty_and_or(self):
        from examples.evaluate_architect_taskbench import _predicate_rename_bound_variable

        for operator in ("and", "or"):
            with self.subTest(operator=operator):
                with self.assertRaises(ValueError):
                    _predicate_rename_bound_variable({operator: []}, "x", "z")

    def test_alpha_rename_rejects_non_binary_implies_and_iff(self):
        from examples.evaluate_architect_taskbench import _predicate_rename_bound_variable

        atom = {"atom": {"predicate": "R", "args": ["x"]}}
        for operator in ("implies", "iff"):
            with self.subTest(operator=operator):
                with self.assertRaises(ValueError):
                    _predicate_rename_bound_variable({operator: [atom]}, "x", "z")

    def test_alpha_rename_rejects_false_node_with_wrong_payload(self):
        from examples.evaluate_architect_taskbench import _predicate_rename_bound_variable

        with self.assertRaises(ValueError):
            _predicate_rename_bound_variable({"false": False}, "x", "z")

    def test_alpha_rename_rejects_quantifier_extra_fields(self):
        from examples.evaluate_architect_taskbench import _predicate_rename_bound_variable

        formula = {"forall": {
            "var": "x",
            "formula": {"atom": {"predicate": "R", "args": ["x"]}},
            "extra": "unexpected",
        }}
        with self.assertRaises(ValueError):
            _predicate_rename_bound_variable(formula, "x", "z")


class NestedShadowingEqualityRewriteIntegrationTests(unittest.TestCase):
    """Nested quantifiers must preserve binder depth during free-term rewriting."""

    @staticmethod
    def _atom(left, right):
        return {"atom": {"predicate": "R", "args": [left, right]}}

    @staticmethod
    def _proof(source, target):
        equality = {"equals": ["a", "x"]}
        domain = ["a", "x", "y", "z"]
        expected = {
            "domain": domain,
            "predicates": {},
            "relations": {"R": [
                [left, right] for left in domain for right in domain
            ]},
            "relation_arities": {"R": 2},
            "premises": [equality, source],
            "conclusion": target,
        }
        proof = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "source", "formula": source, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "rewrite", "formula": target, "rule": "equality_elim",
             "from": ["source", "eq"]},
        ]}
        return expected, proof

    def test_rewrite_survives_same_named_nested_source_binders(self):
        source = {"forall": {"var": "x", "formula": {
            "exists": {"var": "x", "formula": self._atom("a", "x")}
        }}}
        target = {"forall": {"var": "y", "formula": {
            "exists": {"var": "z", "formula": self._atom("x", "z")}
        }}}
        expected, proof = self._proof(source, target)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_rewrite_rejects_free_term_captured_by_shadowing_inner_binder(self):
        source = {"forall": {"var": "x", "formula": {
            "exists": {"var": "x", "formula": self._atom("a", "x")}
        }}}
        target = {"forall": {"var": "y", "formula": {
            "exists": {"var": "x", "formula": self._atom("x", "x")}
        }}}
        expected, proof = self._proof(source, target)
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed, "replacement was captured by a shadowing inner binder")

    def test_quantified_rewrite_can_select_one_of_repeated_free_occurrences(self):
        source = {"forall": {"var": "x", "formula": self._atom("a", "a")}}
        target = {"forall": {"var": "z", "formula": self._atom("x", "a")}}
        expected, proof = self._proof(source, target)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)


class GeneralizationInputShapeTests(unittest.TestCase):
    """Universal generalization rejects malformed formula structure."""

    def test_generalize_rejects_atom_extra_fields_and_invalid_terms(self):
        from examples.evaluate_architect_taskbench import _predicate_generalize

        malformed = [
            {"atom": {"predicate": "R", "args": ["a"], "extra": True}},
            {"atom": {"predicate": "R", "args": ["a", 2]}},
            {"atom": {"predicate": "not-valid!", "args": ["a"]}},
        ]
        for formula in malformed:
            with self.subTest(formula=formula):
                with self.assertRaises(ValueError):
                    _predicate_generalize(formula, "a", "x")

    def test_generalize_rejects_empty_boolean_connectives(self):
        from examples.evaluate_architect_taskbench import _predicate_generalize

        for operator in ("and", "or"):
            with self.subTest(operator=operator):
                with self.assertRaises(ValueError):
                    _predicate_generalize({operator: []}, "a", "x")

    def test_generalize_rejects_non_binary_implies_and_iff(self):
        from examples.evaluate_architect_taskbench import _predicate_generalize

        atom = {"atom": {"predicate": "R", "args": ["a"]}}
        for operator in ("implies", "iff"):
            with self.subTest(operator=operator):
                with self.assertRaises(ValueError):
                    _predicate_generalize({operator: [atom]}, "a", "x")

    def test_generalize_rejects_invalid_false_payload(self):
        from examples.evaluate_architect_taskbench import _predicate_generalize

        with self.assertRaises(ValueError):
            _predicate_generalize({"false": False}, "a", "x")

    def test_generalize_rejects_quantifier_extra_fields_and_bad_variable(self):
        from examples.evaluate_architect_taskbench import _predicate_generalize

        atom = {"atom": {"predicate": "R", "args": ["a"]}}
        malformed = [
            {"forall": {"var": "x", "formula": atom, "extra": "invalid"}},
            {"exists": {"var": "not-valid!", "formula": atom}},
        ]
        for formula in malformed:
            with self.subTest(formula=formula):
                with self.assertRaises(ValueError):
                    _predicate_generalize(formula, "a", "x")


class QuantifierSubstitutionInputShapeTests(unittest.TestCase):
    """Universal instantiation and existential instantiation reject malformed trees."""

    def test_substitution_rejects_atom_extra_fields_and_invalid_terms(self):
        malformed = [
            {"atom": {"predicate": "R", "args": ["x"], "extra": True}},
            {"atom": {"predicate": "R", "args": ["x", 2]}},
            {"atom": {"predicate": "not-valid!", "args": ["x"]}},
        ]
        for formula in malformed:
            with self.subTest(formula=formula):
                with self.assertRaises(ValueError):
                    _predicate_substitute(formula, "x", "a")

    def test_substitution_rejects_empty_boolean_connectives(self):
        for operator in ("and", "or"):
            with self.subTest(operator=operator):
                with self.assertRaises(ValueError):
                    _predicate_substitute({operator: []}, "x", "a")

    def test_substitution_rejects_invalid_false_payload(self):
        with self.assertRaises(ValueError):
            _predicate_substitute({"false": False}, "x", "a")

    def test_substitution_rejects_quantifier_extra_fields_and_bad_variable(self):
        atom = {"atom": {"predicate": "R", "args": ["x"]}}
        malformed = [
            {"forall": {"var": "y", "formula": atom, "extra": True}},
            {"exists": {"var": "not-valid!", "formula": atom}},
        ]
        for formula in malformed:
            with self.subTest(formula=formula):
                with self.assertRaises(ValueError):
                    _predicate_substitute(formula, "x", "a")

    def test_substitution_rejects_non_binary_iff_and_implies(self):
        atom = {"atom": {"predicate": "R", "args": ["x"]}}
        for operator in ("iff", "implies"):
            with self.subTest(operator=operator):
                with self.assertRaises(ValueError):
                    _predicate_substitute({operator: [atom]}, "x", "a")


class PredicateProofRuleCoverageGapTests(unittest.TestCase):
    """Positive and negative coverage for remaining predicate proof rules."""

    @staticmethod
    def _spec(premises, conclusion, domain=("a", "b")):
        return {
            "domain": list(domain),
            "predicates": {"P": ["a"], "Q": []},
            "relations": {},
            "premises": premises,
            "conclusion": conclusion,
        }

    @staticmethod
    def _atom(predicate="P", term="a"):
        return {"atom": {"predicate": predicate, "args": [term]}}

    def test_equality_symmetry_accepts_reversed_pair(self):
        equality = {"equals": ["a", "b"]}
        reversed_equality = {"equals": ["b", "a"]}
        expected = self._spec([equality], reversed_equality)
        proof = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "reverse", "formula": reversed_equality,
             "rule": "equality_symmetry", "from": ["eq"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_equality_symmetry_rejects_unrelated_endpoint(self):
        equality = {"equals": ["a", "b"]}
        unrelated = {"equals": ["b", "a"]}
        expected = self._spec([equality], unrelated, domain=("a", "b", "c"))
        proof = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "wrong", "formula": {"equals": ["c", "a"]},
             "rule": "equality_symmetry", "from": ["eq"]},
        ]}
        expected["conclusion"] = proof["steps"][-1]["formula"]
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_double_negation_intro_accepts_exact_formula(self):
        proposition = self._atom()
        doubled = {"not": {"not": proposition}}
        expected = self._spec([proposition], doubled)
        proof = {"steps": [
            {"id": "p", "formula": proposition, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "dn", "formula": doubled,
             "rule": "double_negation_intro", "from": ["p"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_double_negation_intro_rejects_a_changed_inner_formula(self):
        proposition = self._atom()
        wrong = {"not": {"not": self._atom("P", "b")}}
        expected = self._spec([proposition], wrong)
        proof = {"steps": [
            {"id": "p", "formula": proposition, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "dn", "formula": wrong,
             "rule": "double_negation_intro", "from": ["p"]},
        ]}
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_double_negation_elim_accepts_exact_formula(self):
        proposition = self._atom()
        doubled = {"not": {"not": proposition}}
        expected = self._spec([doubled], proposition)
        proof = {"steps": [
            {"id": "dn", "formula": doubled, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "p", "formula": proposition,
             "rule": "double_negation_elim", "from": ["dn"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_double_negation_elim_rejects_a_changed_result(self):
        proposition = self._atom()
        doubled = {"not": {"not": proposition}}
        wrong = self._atom("P", "b")
        expected = self._spec([doubled], wrong)
        proof = {"steps": [
            {"id": "dn", "formula": doubled, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "wrong", "formula": wrong,
             "rule": "double_negation_elim", "from": ["dn"]},
        ]}
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_modus_tollens_accepts_both_reference_orders(self):
        p = self._atom("P", "a")
        q = self._atom("Q", "a")
        implication = {"implies": [p, q]}
        not_q = {"not": q}
        not_p = {"not": p}
        for refs in (["imp", "not-q"], ["not-q", "imp"]):
            with self.subTest(refs=refs):
                expected = self._spec([implication, not_q], not_p)
                proof = {"steps": [
                    {"id": "imp", "formula": implication, "rule": "premise",
                     "premise_index": 0, "from": []},
                    {"id": "not-q", "formula": not_q, "rule": "premise",
                     "premise_index": 1, "from": []},
                    {"id": "not-p", "formula": not_p,
                     "rule": "modus_tollens", "from": refs},
                ]}
                passed, reason = _verify_predicate_proof(expected, proof)
                self.assertTrue(passed, reason)

    def test_modus_tollens_rejects_wrong_negated_consequent(self):
        p = self._atom("P", "a")
        q = self._atom("Q", "a")
        implication = {"implies": [p, q]}
        wrong_not_q = {"not": self._atom("Q", "b")}
        not_p = {"not": p}
        expected = self._spec([implication, wrong_not_q], not_p)
        proof = {"steps": [
            {"id": "imp", "formula": implication, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "not-q", "formula": wrong_not_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "not-p", "formula": not_p,
             "rule": "modus_tollens", "from": ["imp", "not-q"]},
        ]}
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)


class PredicateRelationRulePermutationAuditTests(unittest.TestCase):
    """Exercise relation-rule orientation and reference-order permutations."""

    @staticmethod
    def _atom(relation, left, right):
        return {"atom": {"predicate": relation, "args": [left, right]}}

    def test_transitivity_accepts_reverse_reference_order(self):
        ab = self._atom("R", "a", "b")
        bc = self._atom("R", "b", "c")
        ac = self._atom("R", "a", "c")
        spec = {
            "domain": ["a", "b", "c"], "predicates": {},
            "relations": {"R": [["a", "b"], ["b", "c"], ["a", "c"]]},
            "relation_arities": {"R": 2},
            "relation_properties": {"R": ["transitive"]},
            "premises": [ab, bc], "conclusion": ac,
        }
        proof = {"steps": [
            {"id": "ab", "formula": ab, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "bc", "formula": bc, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "ac", "formula": ac, "rule": "relation_transitivity",
             "relation": "R", "from": ["bc", "ab"]},
        ]}
        passed, reason = _verify_predicate_proof(spec, proof)
        self.assertTrue(passed, reason)

    def test_composition_accepts_swapped_reference_order_for_distinct_relations(self):
        ab = self._atom("L", "a", "b")
        bc = self._atom("R", "b", "c")
        ac = self._atom("C", "a", "c")
        spec = {
            "domain": ["a", "b", "c"], "predicates": {},
            "relations": {"L": [["a", "b"]], "R": [["b", "c"]], "C": [["a", "c"]]},
            "relation_arities": {"L": 2, "R": 2, "C": 2},
            "relation_compositions": [{"result": "C", "left": "L", "right": "R"}],
            "premises": [ab, bc], "conclusion": ac,
        }
        proof = {"steps": [
            {"id": "ab", "formula": ab, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "bc", "formula": bc, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "ac", "formula": ac, "rule": "relation_composition",
             "relation": "C", "left_relation": "L", "right_relation": "R",
             "from": ["bc", "ab"]},
        ]}
        passed, reason = _verify_predicate_proof(spec, proof)
        self.assertTrue(passed, reason)

    def test_composition_accepts_same_relation_in_both_roles(self):
        ab = self._atom("R", "a", "b")
        bc = self._atom("R", "b", "c")
        ac = self._atom("C", "a", "c")
        spec = {
            "domain": ["a", "b", "c"], "predicates": {},
            "relations": {"R": [["a", "b"], ["b", "c"]], "C": [["a", "c"]]},
            "relation_arities": {"R": 2, "C": 2},
            "relation_compositions": [{"result": "C", "left": "R", "right": "R"}],
            "premises": [ab, bc], "conclusion": ac,
        }
        proof = {"steps": [
            {"id": "ab", "formula": ab, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "bc", "formula": bc, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "ac", "formula": ac, "rule": "relation_composition",
             "relation": "C", "left_relation": "R", "right_relation": "R",
             "from": ["bc", "ab"]},
        ]}
        passed, reason = _verify_predicate_proof(spec, proof)
        self.assertTrue(passed, reason)

    def test_inverse_rule_rejects_a_candidate_with_wrong_tuple_order(self):
        ab = self._atom("R", "a", "b")
        wrong = self._atom("R_inv", "a", "b")
        spec = {
            "domain": ["a", "b"], "predicates": {},
            "relations": {"R": [["a", "b"]], "R_inv": [["b", "a"]]},
            "relation_arities": {"R": 2, "R_inv": 2},
            "relation_inverses": {"R_inv": "R"},
            "premises": [ab], "conclusion": wrong,
        }
        proof = {"steps": [
            {"id": "ab", "formula": ab, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "wrong", "formula": wrong, "rule": "relation_inverse",
             "relation": "R", "inverse": "R_inv", "from": ["ab"]},
        ]}
        passed, _ = _verify_predicate_proof(spec, proof)
        self.assertFalse(passed)

    def test_reflexivity_rule_rejects_non_diagonal_pair(self):
        aa = self._atom("R", "a", "a")
        ab = self._atom("R", "a", "b")
        spec = {
            "domain": ["a", "b"], "predicates": {},
            "relations": {"R": [["a", "a"], ["b", "b"], ["a", "b"]]},
            "relation_arities": {"R": 2},
            "relation_properties": {"R": ["reflexive"]},
            "premises": [{"equals": ["a", "a"]}], "conclusion": ab,
        }
        proof = {"steps": [
            {"id": "p", "formula": {"equals": ["a", "a"]},
             "rule": "premise", "premise_index": 0, "from": []},
            {"id": "bad", "formula": ab, "rule": "relation_reflexivity",
             "relation": "R", "individual": "a", "from": []},
        ]}
        passed, _ = _verify_predicate_proof(spec, proof)
        self.assertFalse(passed)


class PredicateRelationPipelineIntegrationAuditTests(unittest.TestCase):
    """Compose relation composition, inversion, inclusion, and symmetry in one trace."""

    @staticmethod
    def _atom(name, left, right):
        return {"atom": {"predicate": name, "args": [left, right]}}

    @staticmethod
    def _fixture(corrupt_inverse=False):
        ab = PredicateRelationPipelineIntegrationAuditTests._atom("R", "a", "b")
        bc = PredicateRelationPipelineIntegrationAuditTests._atom("R", "b", "c")
        ac = PredicateRelationPipelineIntegrationAuditTests._atom("C", "a", "c")
        ca = PredicateRelationPipelineIntegrationAuditTests._atom("C_inv", "c", "a")
        da = PredicateRelationPipelineIntegrationAuditTests._atom("D", "c", "a")
        ad = PredicateRelationPipelineIntegrationAuditTests._atom("D", "a", "c")
        premises = [ab, bc]
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {},
            "relations": {
                "R": [["a", "b"], ["b", "c"]],
                "C": [["a", "c"]],
                "C_inv": [["a", "c"] if corrupt_inverse else ["c", "a"]],
                "D": [["c", "a"], ["a", "c"]],
            },
            "relation_arities": {"R": 2, "C": 2, "C_inv": 2, "D": 2},
            "relation_compositions": [{"result": "C", "left": "R", "right": "R"}],
            "relation_inverses": {"C_inv": "C"},
            "relation_inclusions": [{"subrelation": "C_inv", "superrelation": "D"}],
            "relation_properties": {"D": ["symmetric"]},
            "premises": premises,
            "conclusion": ad,
        }
        steps = [
            {"id": "ab", "formula": ab, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "bc", "formula": bc, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "ac", "formula": ac, "rule": "relation_composition",
             "relation": "C", "left_relation": "R", "right_relation": "R",
             "from": ["bc", "ab"]},
            {"id": "ca", "formula": ca, "rule": "relation_inverse",
             "relation": "C", "inverse": "C_inv", "from": ["ac"]},
            {"id": "da", "formula": da, "rule": "relation_inclusion",
             "subrelation": "C_inv", "superrelation": "D", "from": ["ca"]},
            {"id": "ad", "formula": ad, "rule": "relation_symmetry",
             "relation": "D", "from": ["da"]},
        ]
        return expected, steps

    def test_composition_inverse_inclusion_and_symmetry_pipeline(self):
        expected, steps = self._fixture()
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_pipeline_rejects_incorrect_inverse_extension_before_proof(self):
        expected, steps = self._fixture(corrupt_inverse=True)
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("reversed source extension", reason)

    def test_pipeline_rejects_wrong_inverse_formula_even_with_valid_declarations(self):
        expected, steps = self._fixture()
        steps[3]["formula"] = self._atom("C_inv", "a", "c")
        expected["conclusion"] = steps[3]["formula"]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("relation_inverse", reason)


class PredicateEqualityTransitivityOrientationAuditTests(unittest.TestCase):
    """Cover every shared-endpoint orientation accepted by equality transitivity."""

    @staticmethod
    def _proof(first_pair, second_pair, conclusion_pair, reverse_refs=False):
        first = {"equals": list(first_pair)}
        second = {"equals": list(second_pair)}
        conclusion = {"equals": list(conclusion_pair)}
        expected = {
            "domain": ["a", "b", "c", "d"],
            "predicates": {},
            "relations": {},
            "premises": [first, second],
            "conclusion": conclusion,
        }
        refs = ["second", "first"] if reverse_refs else ["first", "second"]
        proof = {"steps": [
            {"id": "first", "formula": first, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "second", "formula": second, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "derived", "formula": conclusion,
             "rule": "equality_transitivity", "from": refs},
        ]}
        return expected, proof

    def test_all_four_shared_endpoint_orientations(self):
        cases = [
            (("a", "b"), ("b", "c"), ("a", "c")),
            (("a", "b"), ("c", "b"), ("a", "c")),
            (("a", "b"), ("a", "c"), ("b", "c")),
            (("a", "b"), ("c", "a"), ("b", "c")),
        ]
        for first, second, conclusion in cases:
            with self.subTest(first=first, second=second, conclusion=conclusion):
                expected, proof = self._proof(first, second, conclusion)
                passed, reason = _verify_predicate_proof(expected, proof)
                self.assertTrue(passed, reason)

    def test_all_four_orientations_allow_reversed_reference_order(self):
        cases = [
            (("a", "b"), ("b", "c"), ("a", "c")),
            (("a", "b"), ("c", "b"), ("a", "c")),
            (("a", "b"), ("a", "c"), ("b", "c")),
            (("a", "b"), ("c", "a"), ("b", "c")),
        ]
        for first, second, conclusion in cases:
            with self.subTest(first=first, second=second):
                expected, proof = self._proof(first, second, conclusion, reverse_refs=True)
                passed, reason = _verify_predicate_proof(expected, proof)
                self.assertTrue(passed, reason)

    def test_disjoint_pairs_cannot_derive_an_arbitrary_equality(self):
        expected, proof = self._proof(("a", "b"), ("c", "d"), ("a", "d"))
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_connected_pairs_reject_a_non_transitive_endpoint_pair(self):
        expected, proof = self._proof(("a", "b"), ("b", "c"), ("a", "b"))
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)


class PredicateImplicationIntroReferenceOrderAuditTests(unittest.TestCase):
    """The discharged assumption, not array position, determines implication roles."""

    @staticmethod
    def _fixture(reverse_refs=False, wrong_discharge=False):
        p = {"atom": {"predicate": "P", "args": ["a"]}}
        q = {"atom": {"predicate": "Q", "args": ["a"]}}
        implication = {"implies": [p, q]}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"]},
            "premises": [implication],
            "conclusion": implication,
        }
        refs = ["derive-q", "assume-p"] if reverse_refs else ["assume-p", "derive-q"]
        proof = {"steps": [
            {"id": "premise", "formula": implication, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "assume-p", "formula": p, "rule": "assumption",
             "scope": "p-scope", "from": []},
            {"id": "derive-q", "formula": q, "rule": "modus_ponens",
             "from": ["premise", "assume-p"]},
            {"id": "close", "formula": implication, "rule": "implication_intro",
             "discharge": "wrong-scope" if wrong_discharge else "p-scope",
             "from": refs},
        ]}
        return expected, proof

    def test_implication_intro_accepts_assumption_first(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_implication_intro_accepts_branch_first(self):
        expected, proof = self._fixture(reverse_refs=True)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_implication_intro_still_requires_the_active_assumption_discharge(self):
        expected, proof = self._fixture(reverse_refs=True, wrong_discharge=True)
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)


class PredicateFreeTermOccurrenceInputValidationTests(unittest.TestCase):
    """Witness side-condition scans must not silently ignore malformed nodes."""

    def test_occurrence_scan_rejects_non_formula_nodes(self):
        for formula in (None, [], {"and": [], "or": []}):
            with self.subTest(formula=formula):
                with self.assertRaises(ValueError):
                    _predicate_term_occurs(formula, "a")

    def test_occurrence_scan_rejects_malformed_atoms(self):
        malformed = [
            {"atom": {"predicate": "R", "args": ["a"], "extra": True}},
            {"atom": {"predicate": "R", "args": ["a", 3]}},
            {"atom": {"predicate": "bad-name!", "args": ["a"]}},
            {"atom": {"predicate": "R", "args": []}},
            {"atom": {"predicate": "R", "args": ["a"] * 5}},
        ]
        for formula in malformed:
            with self.subTest(formula=formula):
                with self.assertRaises(ValueError):
                    _predicate_term_occurs(formula, "a")

    def test_occurrence_scan_rejects_malformed_equality(self):
        for operator in ("equals", "not_equals"):
            with self.subTest(operator=operator):
                with self.assertRaises(ValueError):
                    _predicate_term_occurs({operator: ["a"]}, "a")

    def test_occurrence_scan_rejects_invalid_false_payload(self):
        with self.assertRaises(ValueError):
            _predicate_term_occurs({"false": False}, "a")
        self.assertFalse(_predicate_term_occurs({"false": True}, "a"))

    def test_occurrence_scan_rejects_empty_and_or(self):
        for operator in ("and", "or"):
            with self.subTest(operator=operator):
                with self.assertRaises(ValueError):
                    _predicate_term_occurs({operator: []}, "a")

    def test_occurrence_scan_rejects_non_binary_implies_iff(self):
        atom = {"atom": {"predicate": "R", "args": ["a"]}}
        for operator in ("implies", "iff"):
            with self.subTest(operator=operator):
                with self.assertRaises(ValueError):
                    _predicate_term_occurs({operator: [atom]}, "a")

    def test_occurrence_scan_rejects_invalid_quantifier_schema(self):
        atom = {"atom": {"predicate": "R", "args": ["a"]}}
        malformed = [
            {"forall": {"var": "x", "formula": atom, "extra": True}},
            {"exists": {"var": "bad-name!", "formula": atom}},
            {"forall": {"var": "x"}},
        ]
        for formula in malformed:
            with self.subTest(formula=formula):
                with self.assertRaises(ValueError):
                    _predicate_term_occurs(formula, "a")

    def test_occurrence_scan_rejects_unknown_operators(self):
        with self.assertRaises(ValueError):
            _predicate_term_occurs({"xor": []}, "a")

    def test_occurrence_scan_requires_string_term(self):
        atom = {"atom": {"predicate": "R", "args": ["a"]}}
        with self.assertRaises(ValueError):
            _predicate_term_occurs(atom, 3)

    def test_occurrence_scan_preserves_bound_variable_shadowing(self):
        formula = {"forall": {"var": "a", "formula": {
            "exists": {"var": "b", "formula": {
                "and": [
                    {"atom": {"predicate": "R", "args": ["a", "b"]}},
                    {"atom": {"predicate": "S", "args": ["c"]}},
                ]
            }}
        }}}
        self.assertFalse(_predicate_term_occurs(formula, "a"))
        self.assertFalse(_predicate_term_occurs(formula, "b"))
        self.assertTrue(_predicate_term_occurs(formula, "c"))


class PredicateFormulaNestingLimitTests(unittest.TestCase):
    """Formula evaluation must stop at a safe, deterministic nesting boundary."""

    @staticmethod
    def _nested_not(count):
        formula = {"equals": ["a", "a"]}
        for _ in range(count):
            formula = {"not": formula}
        return formula

    def test_formula_at_64_nodes_is_accepted(self):
        formula = self._nested_not(63)
        self.assertFalse(_predicate_formula_value(
            formula, {}, ["a"], {}, {}, {}
        ))

    def test_formula_at_65_nodes_is_rejected(self):
        formula = self._nested_not(64)
        with self.assertRaisesRegex(ValueError, "64-level nesting limit"):
            _predicate_formula_value(formula, {}, ["a"], {}, {}, {})

    def test_proof_spec_rejects_formula_over_nesting_limit(self):
        formula = self._nested_not(64)
        expected = {
            "domain": ["a"],
            "predicates": {},
            "premises": [formula],
            "conclusion": formula,
        }
        proof = {"steps": [
            {"id": "premise", "formula": formula, "rule": "premise",
             "premise_index": 0, "from": []},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("64-level nesting limit", reason)


class PredicateFormulaEvaluationBudgetTests(unittest.TestCase):
    """Quantifier expansion must be bounded independently of syntax depth."""

    @staticmethod
    def _quantifier_tree(levels):
        formula = {"equals": ["a", "a"]}
        for index in range(levels):
            formula = {"forall": {
                "var": f"x{index}",
                "formula": formula,
            }}
        return formula

    def test_bounded_small_quantifier_tree_evaluates_normally(self):
        formula = self._quantifier_tree(3)
        self.assertTrue(_predicate_formula_value(
            formula, {}, ["a", "b"], {}, {}, {}
        ))

    def test_quantifier_expansion_over_work_budget_is_rejected(self):
        # Five quantifiers over an eight-element domain cause more than
        # 10,000 recursive evaluations despite remaining well below the
        # separate 64-level syntax-depth limit.
        formula = self._quantifier_tree(5)
        with self.assertRaisesRegex(ValueError, "10000-node budget"):
            _predicate_formula_value(
                formula, {}, ["a", "b", "c", "d", "e", "f", "g", "h"], {}, {}, {}
            )

    def test_proof_spec_rejects_excessive_quantifier_expansion(self):
        formula = self._quantifier_tree(5)
        expected = {
            "domain": ["a", "b", "c", "d", "e", "f", "g", "h"],
            "predicates": {},
            "premises": [formula],
            "conclusion": formula,
        }
        proof = {"steps": [
            {"id": "premise", "formula": formula, "rule": "premise",
             "premise_index": 0, "from": []},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("100000-node budget", reason)

    def test_evaluation_budget_is_reset_for_each_top_level_formula(self):
        formula = {"equals": ["a", "a"]}
        for _ in range(3):
            self.assertTrue(_predicate_formula_value(
                formula, {}, ["a"], {}, {}, {}
            ))


class PredicateProofAggregateEvaluationBudgetTests(unittest.TestCase):
    """A proof trace shares one cumulative formula-evaluation work budget."""

    @staticmethod
    def _formula(atom_count):
        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        return {"and": [dict(atom) for _ in range(atom_count)]}

    @staticmethod
    def _proof(formula, repeat_count):
        steps = [{
            "id": "premise",
            "formula": formula,
            "rule": "premise",
            "premise_index": 0,
            "from": [],
        }]
        previous = "premise"
        for index in range(repeat_count):
            step_id = f"copy-{index}"
            steps.append({
                "id": step_id,
                "formula": formula,
                "rule": "reiteration",
                "from": [previous],
            })
            previous = step_id
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [formula],
            "conclusion": formula,
        }
        return expected, {"steps": steps}

    def test_complete_trace_within_aggregate_budget_is_accepted(self):
        formula = self._formula(500)
        expected, proof = self._proof(formula, 80)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_complete_trace_over_aggregate_budget_is_rejected(self):
        formula = self._formula(1000)
        expected, proof = self._proof(formula, 100)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("100000-node budget", reason)


class PredicateAndEliminationIndexTests(unittest.TestCase):
    """An optional conjunction index selects exactly one conjunct."""

    @staticmethod
    def _fixture(index):
        p = {"atom": {"predicate": "P", "args": ["a"]}}
        q = {"atom": {"predicate": "Q", "args": ["a"]}}
        conjunction = {"and": [p, q]}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"]},
            "premises": [conjunction],
            "conclusion": q,
        }
        proof = {"steps": [
            {"id": "conjunction", "formula": conjunction, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "selected", "formula": q, "rule": "and_elim",
             "index": index, "from": ["conjunction"]},
        ]}
        return expected, proof

    def test_and_elim_accepts_the_selected_conjunct(self):
        expected, proof = self._fixture(1)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_and_elim_rejects_a_different_conjunct_index(self):
        expected, proof = self._fixture(0)
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_and_elim_rejects_an_out_of_range_index(self):
        expected, proof = self._fixture(2)
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_and_elim_rejects_boolean_indices(self):
        expected, proof = self._fixture(True)
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)


class PredicateNotElimRuleCoverageTests(unittest.TestCase):
    """The explicit not_elim rule covers formula and equality complements."""

    def test_not_elim_derives_false_from_a_and_not_a_in_reverse_order(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        negated = {"not": atom}
        falsity = {"false": True}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [atom, negated],
            "conclusion": falsity,
        }
        proof = {"steps": [
            {"id": "p", "formula": atom, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "not-p", "formula": negated, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "false", "formula": falsity, "rule": "not_elim",
             "from": ["not-p", "p"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_not_elim_rejects_unrelated_negation(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        p = {"atom": {"predicate": "P", "args": ["a"]}}
        not_q = {"not": {"atom": {"predicate": "Q", "args": ["a"]}}}
        falsity = {"false": True}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"]},
            "premises": [p, not_q],
            "conclusion": falsity,
        }
        proof = {"steps": [
            {"id": "p", "formula": p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "not-q", "formula": not_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "false", "formula": falsity, "rule": "not_elim",
             "from": ["p", "not-q"]},
        ]}
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)

    def test_not_elim_accepts_symmetric_equality_inequality_pair(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        equality = {"equals": ["a", "b"]}
        inequality = {"not_equals": ["b", "a"]}
        falsity = {"false": True}
        expected = {
            "domain": ["a", "b"],
            "predicates": {},
            "premises": [equality, inequality],
            "conclusion": falsity,
        }
        proof = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "neq", "formula": inequality, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "false", "formula": falsity, "rule": "not_elim",
             "from": ["neq", "eq"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_not_elim_rejects_non_complementary_equalities(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        equality = {"equals": ["a", "b"]}
        inequality = {"not_equals": ["a", "a"]}
        falsity = {"false": True}
        expected = {
            "domain": ["a", "b"],
            "predicates": {},
            "premises": [equality, inequality],
            "conclusion": falsity,
        }
        proof = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "neq", "formula": inequality, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "false", "formula": falsity, "rule": "not_elim",
             "from": ["eq", "neq"]},
        ]}
        passed, _ = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
