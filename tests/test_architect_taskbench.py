"""Tests for the Architect taskbench structural validator."""
import json
import tempfile
import unittest
from pathlib import Path

from examples.validate_architect_taskbench import validate_record, validate_taskbench


def make_record(record_id="a", answer="42", method="numeric_tolerance"):
    verification = {"method": method}
    if method == "numeric_tolerance":
        verification.update({"expected": 42, "tolerance": 0.01})
    elif method == "not_machine_verifiable":
        pass
    elif method == "code_tests":
        verification.update({"expected": "ok", "tests": [{"input": "1", "output": "1"}]})
    else:
        verification["expected"] = {"value": 42}
    return {
        "metadata": {
            "id": record_id,
            "topic_id": "math-basics",
            "task_type": "math",
            "review_status": "synthetic_draft_requires_human_review",
            "provenance": {
                "source_type": "synthetic_original",
                "source_reference": "original-draft:math-001",
                "license": "CC0-1.0",
                "created_by": "ORIGIN experimental authoring",
            },
        },
        "messages": [
            {"role": "user", "content": "6×7はいくつですか？"},
            {"role": "assistant", "content": answer},
        ],
        "verification": verification,
    }


class ArchitectTaskbenchTests(unittest.TestCase):
    def _audit(self, rows, threshold=0.25):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "taskbench.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                    for row in rows), encoding="utf-8")
            return validate_taskbench(path, threshold)

    def test_validates_machine_verifiable_metadata(self):
        report = self._audit([make_record()])
        self.assertEqual(report["records"], 1)
        self.assertEqual(report["machine_verifiable_records"], 1)
        self.assertTrue(report["diversity_gate"]["passed"])
        self.assertTrue(report["human_review_required"])
        self.assertFalse(report["automatic_quality_approval"])
        self.assertFalse(report["production_deployment_allowed"])

    def test_exact_answer_reuse_is_detected(self):
        report = self._audit([
            make_record("a", "同じ回答"),
            make_record("b", "同じ回答"),
            make_record("c", "別の回答"),
        ], threshold=0.25)
        self.assertEqual(report["exact_answer_reuse_ratio"], 0.333333)
        self.assertFalse(report["diversity_gate"]["passed"])

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate metadata.id"):
            self._audit([make_record("same"), make_record("same", "別回答")])

    def test_machine_verifiable_requires_expected_value(self):
        row = make_record()
        row["verification"] = {"method": "exact_match"}
        with self.assertRaisesRegex(ValueError, "verification.expected"):
            validate_record(row, 1)

    def test_numeric_tolerance_must_be_nonnegative(self):
        row = make_record()
        row["verification"]["tolerance"] = -1
        with self.assertRaisesRegex(ValueError, "non-negative"):
            validate_record(row, 1)

    def test_unverifiable_task_is_explicit(self):
        report = self._audit([make_record(method="not_machine_verifiable")])
        self.assertEqual(report["non_machine_verifiable_records"], 1)



    def test_numeric_steps_requires_unique_named_finite_steps(self):
        row = make_record(method="numeric_steps")
        row["verification"]["expected"] = {
            "steps": [{"name": "subtotal", "value": 10},
                      {"name": "subtotal", "value": 20}],
            "final": 30,
        }
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_record(row, 1)

    def test_numeric_steps_rejects_non_finite_expected_values(self):
        row = make_record(method="numeric_steps")
        row["verification"]["expected"] = {
            "steps": [{"name": "subtotal", "value": float("nan")}],
            "final": 30,
        }
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_record(row, 1)

    def test_numeric_steps_requires_final_value(self):
        row = make_record(method="numeric_steps")
        row["verification"]["expected"] = {
            "steps": [{"name": "subtotal", "value": 10}],
        }
        with self.assertRaisesRegex(ValueError, "expected.final"):
            validate_record(row, 1)



    def test_logic_proof_requires_bounded_premises_and_conclusion(self):
        row = make_record(method="logic_proof")
        row["verification"]["expected"] = {
            "premises": ["rain", "(not rain) or wet"],
            "conclusion": "wet",
        }
        self.assertTrue(validate_record(row, 1)[2])
        row["verification"]["expected"]["conclusion"] = "__import__('os')"
        with self.assertRaisesRegex(ValueError, "unsupported"):
            validate_record(row, 1)

    def test_logic_entailment_requires_valid_bounded_formula_contract(self):
        row = make_record(method="logic_entailment")
        row["verification"]["expected"] = {
            "premises": ["p and q"], "conclusion": "p"
        }
        self.assertTrue(validate_record(row, 1)[2])
        row["verification"]["expected"]["premises"] = ["__import__('os')"]
        with self.assertRaisesRegex(ValueError, "unsupported"):
            validate_record(row, 1)

    def test_logic_entailment_rejects_more_than_twelve_variables(self):
        row = make_record(method="logic_entailment")
        variables = [f"p{i}" for i in range(13)]
        row["verification"]["expected"] = {
            "premises": [" and ".join(variables)], "conclusion": variables[0]
        }
        with self.assertRaisesRegex(ValueError, "12-variable"):
            validate_record(row, 1)


    def test_predicate_entailment_accepts_bounded_quantifier_contract(self):
        row = make_record(method="predicate_entailment")
        row["metadata"]["task_type"] = "predicate_reasoning"
        row["verification"]["expected"] = {
            "domain": ["A", "B"], "predicates": {"student": ["A"]},
            "premises": [{"exists": {"var": "x", "formula": {
                "atom": {"predicate": "student", "args": ["x"]}
            }}}],
            "conclusion": {"forall": {"var": "x", "formula": {
                "atom": {"predicate": "student", "args": ["x"]}
            }}}
        }
        self.assertTrue(validate_record(row, 1)[2])

    def test_predicate_entailment_rejects_formula_complexity_overflow(self):
        row = make_record(method="predicate_entailment")
        row["metadata"]["task_type"] = "predicate_reasoning"
        formula = {"atom": {"predicate": "P", "args": ["A"]}}
        for _ in range(18):
            formula = {"not": formula}
        row["verification"]["expected"] = {
            "domain": ["A"], "predicates": {}, "premises": [formula],
            "conclusion": {"atom": {"predicate": "P", "args": ["A"]}}
        }
        with self.assertRaisesRegex(ValueError, "complexity"):
            validate_record(row, 1)


    def test_predicate_proof_accepts_bounded_quantifier_proof_contract(self):
        row = make_record(method="predicate_proof")
        row["metadata"]["task_type"] = "predicate_reasoning"
        row["verification"]["expected"] = {
            "domain": ["A", "B"], "predicates": {"student": ["A"]},
            "premises": [{"forall": {"var": "x", "formula": {
                "atom": {"predicate": "student", "args": ["x"]}
            }}}],
            "conclusion": {"atom": {"predicate": "student", "args": ["A"]}}
        }
        self.assertTrue(validate_record(row, 1)[2])


    def test_relation_properties_require_declared_binary_relation_and_valid_extension(self):
        row = make_record(method="predicate_proof")
        row["metadata"]["task_type"] = "predicate_reasoning"
        row["verification"]["expected"] = {
            "domain": ["a", "b"],
            "predicates": {},
            "relations": {"R": [["a", "a"], ["b", "b"], ["a", "b"], ["b", "a"]]},
            "relation_properties": {"R": ["reflexive", "symmetric"]},
            "premises": [{"atom": {"predicate": "R", "args": ["a", "b"]}}],
            "conclusion": {"atom": {"predicate": "R", "args": ["b", "a"]}},
        }
        self.assertTrue(validate_record(row, 1)[2])
        row["verification"]["expected"]["relation_properties"] = {"Missing": ["symmetric"]}
        with self.assertRaisesRegex(ValueError, "relation properties"):
            validate_record(row, 1)
        row["verification"]["expected"]["relation_properties"] = {"R": ["symmetric", "symmetric"]}
        with self.assertRaisesRegex(ValueError, "relation properties"):
            validate_record(row, 1)
        row["verification"]["expected"]["relation_properties"] = {"R": ["reflexive"]}
        row["verification"]["expected"]["relations"] = {"R": [["a", "b"]]}
        with self.assertRaisesRegex(ValueError, "not reflexive"):
            validate_record(row, 1)

    def test_empty_relation_properties_require_explicit_binary_arity(self):
        row = make_record(method="predicate_proof")
        row["metadata"]["task_type"] = "predicate_reasoning"
        row["verification"]["expected"] = {
            "domain": ["a", "b"],
            "predicates": {},
            "relations": {"R": []},
            "relation_arities": {"R": 2},
            "relation_properties": {"R": ["symmetric", "transitive"]},
            "premises": [{"atom": {"predicate": "R", "args": ["a", "b"]}}],
            "conclusion": {"atom": {"predicate": "R", "args": ["b", "a"]}},
        }
        self.assertTrue(validate_record(row, 1)[2])
        row["verification"]["expected"].pop("relation_arities")
        with self.assertRaisesRegex(ValueError, "declared or inferred arity"):
            validate_record(row, 1)
        row["verification"]["expected"]["relation_arities"] = {"R": 3}
        with self.assertRaisesRegex(ValueError, "binary relations"):
            validate_record(row, 1)

    def test_relation_inverse_composition_and_inclusion_metadata_are_checked(self):
        row = make_record(method="predicate_proof")
        row["metadata"]["task_type"] = "predicate_reasoning"
        row["verification"]["expected"] = {
            "domain": ["a", "b", "c"],
            "predicates": {},
            "relations": {
                "R": [["a", "b"], ["b", "c"]],
                "R_inv": [["b", "a"], ["c", "b"]],
                "T": [["a", "c"]],
                "U": [["a", "c"], ["b", "a"]],
            },
            "relation_arities": {"R": 2, "R_inv": 2, "T": 2, "U": 2},
            "relation_inverses": {"R_inv": "R"},
            "relation_compositions": [{"result": "T", "left": "R", "right": "R"}],
            "relation_inclusions": [{"subrelation": "T", "superrelation": "U"}],
            "premises": [{"atom": {"predicate": "R", "args": ["a", "b"]}}],
            "conclusion": {"atom": {"predicate": "R_inv", "args": ["b", "a"]}},
        }
        self.assertTrue(validate_record(row, 1)[2])

        spec = row["verification"]["expected"]
        spec["relations"]["R_inv"] = [["a", "b"]]
        with self.assertRaisesRegex(ValueError, "inverse relation"):
            validate_record(row, 1)
        spec["relations"]["R_inv"] = [["b", "a"], ["c", "b"]]
        spec["relations"]["T"] = [["a", "b"]]
        with self.assertRaisesRegex(ValueError, "composition"):
            validate_record(row, 1)
        spec["relations"]["T"] = [["a", "c"]]
        spec["relations"]["U"] = [["b", "a"]]
        with self.assertRaisesRegex(ValueError, "subrelation"):
            validate_record(row, 1)
        spec["relations"]["U"] = [["a", "c"], ["b", "a"]]
        spec["relation_compositions"] = [{"result": "Missing", "left": "R", "right": "R"}]
        with self.assertRaisesRegex(ValueError, "undeclared relation"):
            validate_record(row, 1)

    def test_nary_inverse_and_multistage_composition_metadata(self):
        row = make_record(method="predicate_proof")
        row["metadata"]["task_type"] = "predicate_reasoning"
        row["verification"]["expected"] = {
            "domain": ["a", "b", "c", "d"],
            "predicates": {},
            "relations": {
                "R3": [["a", "b", "c"]], "R3_inv": [["c", "b", "a"]],
                "R4": [["a", "b", "c", "d"]], "R4_inv": [["d", "c", "b", "a"]],
                "Sym": [["a", "b"], ["b", "a"]],
                "R": [["a", "b"]], "S": [["b", "c"]], "T": [["a", "c"]],
                "U": [["c", "d"]], "V": [["a", "d"]],
            },
            "relation_arities": {
                "R3": 3, "R3_inv": 3, "R4": 4, "R4_inv": 4, "Sym": 2,
                "R": 2, "S": 2, "T": 2, "U": 2, "V": 2,
            },
            "relation_inverses": {"R3_inv": "R3", "R4_inv": "R4", "Sym": "Sym"},
            "relation_compositions": [
                {"result": "T", "left": "R", "right": "S"},
                {"result": "V", "left": "T", "right": "U"},
            ],
            "premises": [{"atom": {"predicate": "R3", "args": ["a", "b", "c"]}}],
            "conclusion": {"atom": {"predicate": "R3_inv", "args": ["c", "b", "a"]}},
        }
        self.assertTrue(validate_record(row, 1)[2])

        spec = row["verification"]["expected"]
        spec["relations"]["R4_inv"] = [["a", "b", "c", "d"]]
        with self.assertRaisesRegex(ValueError, "inverse relation"):
            validate_record(row, 1)


    def test_relation_atom_arity_requires_declared_type_for_empty_extensions(self):
        row = make_record(method="predicate_entailment")
        row["metadata"]["task_type"] = "predicate_reasoning"
        row["verification"]["expected"] = {
            "domain": ["a", "b"],
            "predicates": {},
            "relations": {"R": []},
            "relation_arities": {"R": 3},
            "premises": [{"atom": {"predicate": "R", "args": ["a", "b", "a"]}}],
            "conclusion": {"atom": {"predicate": "R", "args": ["a", "b", "a"]}},
        }
        self.assertTrue(validate_record(row, 1)[2])
        row["verification"]["expected"]["premises"] = [
            {"atom": {"predicate": "R", "args": ["a", "b"]}}
        ]
        with self.assertRaisesRegex(ValueError, "declared or inferred arity"):
            validate_record(row, 1)
        row["verification"]["expected"]["relation_arities"]["R"] = 2
        row["verification"]["expected"]["conclusion"] = {
            "atom": {"predicate": "R", "args": ["a", "b"]}
        }
        self.assertTrue(validate_record(row, 1)[2])
        row["verification"]["expected"]["premises"] = [
            {"atom": {"predicate": "Missing", "args": ["a", "b"]}}
        ]
        with self.assertRaisesRegex(ValueError, "declared relation"):
            validate_record(row, 1)

if __name__ == "__main__":
    unittest.main()


class PredicateBiconditionalSchemaTests(unittest.TestCase):
    def test_predicate_schema_accepts_well_formed_iff_and_rejects_wrong_arity(self):
        row = make_record(method="predicate_proof")
        row["metadata"]["task_type"] = "predicate_reasoning"
        atom_p = {"atom": {"predicate": "P", "args": ["a"]}}
        atom_q = {"atom": {"predicate": "Q", "args": ["a"]}}
        row["verification"]["expected"] = {
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"]},
            "premises": [{"iff": [atom_p, atom_q]}],
            "conclusion": atom_p,
        }
        self.assertTrue(validate_record(row, 1)[2])

        row["verification"]["expected"]["premises"] = [{"iff": [atom_p]}]
        with self.assertRaisesRegex(ValueError, "iff requires two formulas"):
            validate_record(row, 1)
