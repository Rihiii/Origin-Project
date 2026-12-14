"""Tests for deterministic Architect Taskbench evaluation."""
import json
import tempfile
import unittest
from pathlib import Path

from examples.evaluate_architect_taskbench import (evaluate, _compare, _predicate_entails, _verify_predicate_proof, _verify_logic_proof, _predicate_formula_value, _predicate_rename_bound_variable, _predicate_formula_key)


def record(task_id, method, expected, answer):
    return {
        "metadata": {"id": task_id, "task_type": "math"},
        "messages": [{"role": "user", "content": "question"},
                     {"role": "assistant", "content": answer}],
        "verification": {"method": method, "expected": expected,
                         **({"tolerance": 0.01} if method == "numeric_tolerance" else {})},
    }


class ArchitectTaskbenchEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.tasks = self.root / "tasks.jsonl"
        self.tasks.write_text("\n".join([
            json.dumps(record("n", "numeric_tolerance", 3.14, "3.141")),
            json.dumps(record("j", "json_value", {"ok": True}, '{"ok":true}')),
            json.dumps(record("x", "exact_match", "yes", "yes")),
            json.dumps(record("c", "code_tests", "unused", "print(1)")),
        ]) + "\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_alpha_renaming_preserves_finite_formula_semantics(self):
        domain = ["a", "b"]
        arities = {"R": 2}
        formula = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "atom": {"predicate": "R", "args": ["x", "y"]}
            }}
        }}}
        renamed = {"forall": {"var": "_origin_alpha_0", "formula":
            _predicate_rename_bound_variable(formula["forall"]["formula"], "x", "_origin_alpha_0")
        }}

        # Exhaust all 16 binary relation extensions over a two-element domain.
        # Alpha-renaming must preserve truth in every finite interpretation.
        pairs = [("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")]
        for mask in range(1 << len(pairs)):
            relations = {"R": {
                pair for index, pair in enumerate(pairs) if mask & (1 << index)
            }}
            self.assertEqual(
                _predicate_formula_value(formula, {}, domain, {}, relations, arities),
                _predicate_formula_value(renamed, {}, domain, {}, relations, arities),
                msg=f"alpha-renaming changed truth for relation mask {mask}",
            )

        # Renaming an outer binder must stop at an inner same-name binder:
        # the inner occurrences remain bound by the inner quantifier.
        shadowed = {"forall": {"var": "x", "formula": {
            "exists": {"var": "x", "formula": {
                "atom": {"predicate": "R", "args": ["x", "x"]}
            }}
        }}}
        shadowed_renamed = {"forall": {"var": "_origin_alpha_0", "formula":
            _predicate_rename_bound_variable(shadowed["forall"]["formula"], "x", "_origin_alpha_0")
        }}
        self.assertEqual(
            shadowed_renamed["forall"]["formula"]["exists"]["var"],
            "x",
        )
        for mask in range(1 << len(pairs)):
            relations = {"R": {
                pair for index, pair in enumerate(pairs) if mask & (1 << index)
            }}
            self.assertEqual(
                _predicate_formula_value(shadowed, {}, domain, {}, relations, arities),
                _predicate_formula_value(shadowed_renamed, {}, domain, {}, relations, arities),
                msg=f"shadowed alpha-renaming changed truth for relation mask {mask}",
            )

    def test_reference_answer_sanity_check(self):
        report = evaluate(self.tasks, use_reference_answers=True)
        self.assertEqual(report["scored_tasks"], 3)
        self.assertEqual(report["passed"], 3)
        self.assertEqual(report["skipped"], 1)
        self.assertEqual(report["mode"], "reference_answer_sanity_check")
        self.assertFalse(report["automatic_quality_approval"])
        self.assertFalse(report["production_deployment_allowed"])

    def test_candidate_predictions_are_matched_by_id(self):
        predictions = self.root / "predictions.jsonl"
        predictions.write_text("\n".join([
            json.dumps({"id": "n", "output": "3.14"}),
            json.dumps({"id": "j", "output": '{"ok":false}'}),
            json.dumps({"id": "x", "output": "yes"}),
            json.dumps({"id": "c", "output": "anything"}),
        ]) + "\n", encoding="utf-8")
        report = evaluate(self.tasks, predictions_path=predictions)
        self.assertEqual(report["passed"], 2)
        self.assertEqual(report["failed"], 1)
        self.assertEqual(report["skipped"], 1)

    def test_duplicate_json_object_keys_are_rejected_in_taskbench(self):
        duplicate_tasks = self.root / "duplicate-json-keys.jsonl"
        duplicate_tasks.write_text(
            '{"metadata":{"id":"first","id":"second"},"messages":[],"verification":{}}\\n',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, r"duplicate-json-keys.jsonl:1: invalid JSON.*duplicate JSON object key"):
            evaluate(duplicate_tasks)

    def test_duplicate_json_object_keys_are_rejected_in_predictions(self):
        predictions = self.root / "duplicate-json-keys-predictions.jsonl"
        predictions.write_text(
            '{"id":"n","id":"j","output":"3.14"}\\n',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, r"duplicate-json-keys-predictions.jsonl:1: invalid JSON.*duplicate JSON object key"):
            evaluate(self.tasks, predictions_path=predictions)

    def test_duplicate_prediction_ids_are_rejected(self):
        predictions = self.root / "predictions.jsonl"
        predictions.write_text('{"id":"n","output":"3.14"}\n{"id":"n","output":"3.14"}\n',
                               encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate prediction"):
            evaluate(self.tasks, predictions_path=predictions)

    def test_missing_prediction_ids_are_rejected(self):
        predictions = self.root / "predictions.jsonl"
        predictions.write_text('{"id":"n","output":"3.14"}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing task IDs"):
            evaluate(self.tasks, predictions_path=predictions)

    def test_unknown_prediction_ids_are_rejected(self):
        predictions = self.root / "predictions.jsonl"
        predictions.write_text("\n".join([
            json.dumps({"id": task_id, "output": "unused"})
            for task_id in ("n", "j", "x", "c")
        ] + [json.dumps({"id": "not-a-task", "output": "extra"})]) + "\n",
            encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unknown task IDs"):
            evaluate(self.tasks, predictions_path=predictions)

    def test_duplicate_task_ids_are_rejected(self):
        duplicate_tasks = self.root / "duplicate-tasks.jsonl"
        duplicate_tasks.write_text("\n".join([
            json.dumps(record("same", "exact_match", "yes", "yes")),
            json.dumps(record("same", "exact_match", "yes", "yes")),
        ]) + "\n", encoding="utf-8")
        predictions = self.root / "predictions.jsonl"
        predictions.write_text('{"id":"same","output":"yes"}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate task id"):
            evaluate(duplicate_tasks, predictions_path=predictions)

    def test_non_finite_numeric_candidate_fails(self):
        predictions = self.root / "predictions.jsonl"
        predictions.write_text("\n".join([
            json.dumps({"id": "n", "output": "NaN"}),
            json.dumps({"id": "j", "output": '{"ok":true}'}),
            json.dumps({"id": "x", "output": "yes"}),
            json.dumps({"id": "c", "output": "anything"}),
        ]) + "\n", encoding="utf-8")
        report = evaluate(self.tasks, predictions_path=predictions)
        self.assertEqual(report["failed"], 1)

    def test_python_ast_task_checks_required_function_and_names(self):
        task_path = self.root / "python-task.jsonl"
        task = {
            "metadata": {"id": "py", "task_type": "programming"},
            "messages": [{"role": "user", "content": "write"},
                         {"role": "assistant", "content": "def total_values(values):\n    return sum(values)"}],
            "verification": {"method": "python_ast", "expected": {
                "required_function_names": ["total_values"],
                "required_names": ["sum", "values"],
                "forbidden_imports": ["os"]}},
        }
        task_path.write_text(json.dumps(task) + "\n", encoding="utf-8")
        predictions = self.root / "python-predictions.jsonl"
        predictions.write_text(json.dumps({"id": "py", "output": "def total_values(values):\n    return sum(values)"}) + "\n", encoding="utf-8")
        report = evaluate(task_path, predictions_path=predictions)
        self.assertEqual(report["passed"], 1)

    def test_python_ast_rejects_missing_contract_and_forbidden_import(self):
        task_path = self.root / "python-task.jsonl"
        task = {
            "metadata": {"id": "py", "task_type": "programming"},
            "messages": [{"role": "user", "content": "write"},
                         {"role": "assistant", "content": "def expected(values):\n    return values"}],
            "verification": {"method": "python_ast", "expected": {
                "required_function_names": ["total_values"],
                "required_names": ["values"],
                "forbidden_imports": ["os"]}},
        }
        task_path.write_text(json.dumps(task) + "\n", encoding="utf-8")
        predictions = self.root / "python-predictions.jsonl"
        predictions.write_text(json.dumps({"id": "py", "output": "import os\ndef other():\n    return os.getcwd()"}) + "\n", encoding="utf-8")
        report = evaluate(task_path, predictions_path=predictions)
        self.assertEqual(report["failed"], 1)

    def test_python_ast_rejects_invalid_syntax(self):
        task_path = self.root / "python-task.jsonl"
        task = {
            "metadata": {"id": "py", "task_type": "programming"},
            "messages": [{"role": "user", "content": "write"},
                         {"role": "assistant", "content": "def f(: pass"}],
            "verification": {"method": "python_ast", "expected": {}},
        }
        task_path.write_text(json.dumps(task) + "\n", encoding="utf-8")
        predictions = self.root / "python-predictions.jsonl"
        predictions.write_text(json.dumps({"id": "py", "output": "def f(: pass"}) + "\n", encoding="utf-8")
        report = evaluate(task_path, predictions_path=predictions)
        self.assertEqual(report["failed"], 1)

    def test_no_predictions_are_not_misreported_as_zero_score(self):
        report = evaluate(self.tasks)
        self.assertIsNone(report["accuracy_on_scored_tasks"])
        self.assertEqual(report["scored_tasks"], 0)



    def test_numeric_steps_checks_all_intermediate_values_and_final(self):
        task = {"metadata":{"id":"steps","task_type":"math"},
                "messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"}],
                "verification":{"method":"numeric_steps","expected":{
                    "steps":[{"name":"a","value":20},{"name":"b","value":80}],"final":90}}}
        task_path = self.root / "steps.jsonl"
        task_path.write_text(json.dumps(task) + "\n", encoding="utf-8")
        predictions = self.root / "steps-predictions.jsonl"
        output = {"steps":{"a":20,"b":80},"final":90}
        predictions.write_text(json.dumps({"id":"steps","output":json.dumps(output)}) + "\n", encoding="utf-8")
        self.assertEqual(evaluate(task_path, predictions_path=predictions)["passed"], 1)

    def test_numeric_steps_rejects_wrong_intermediate_even_when_final_is_correct(self):
        task = {"metadata":{"id":"steps","task_type":"math"},
                "messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"}],
                "verification":{"method":"numeric_steps","expected":{
                    "steps":[{"name":"a","value":20},{"name":"b","value":80}],"final":90}}}
        task_path = self.root / "steps.jsonl"
        task_path.write_text(json.dumps(task) + "\n", encoding="utf-8")
        predictions = self.root / "steps-predictions.jsonl"
        output = {"steps":{"a":25,"b":80},"final":90}
        predictions.write_text(json.dumps({"id":"steps","output":json.dumps(output)}) + "\n", encoding="utf-8")
        result = evaluate(task_path, predictions_path=predictions)
        self.assertEqual(result["failed"], 1)
        self.assertIn("incorrect step: a", result["results"][0]["detail"])

    def test_numeric_steps_rejects_non_finite_values(self):
        task = {"metadata":{"id":"steps","task_type":"math"},
                "messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"}],
                "verification":{"method":"numeric_steps","expected":{
                    "steps":[{"name":"a","value":1}],"final":2}}}
        task_path = self.root / "steps.jsonl"
        task_path.write_text(json.dumps(task) + "\n", encoding="utf-8")
        predictions = self.root / "steps-predictions.jsonl"
        output = {"steps":{"a":"NaN"},"final":2}
        predictions.write_text(json.dumps({"id":"steps","output":json.dumps(output)}) + "\n", encoding="utf-8")
        self.assertEqual(evaluate(task_path, predictions_path=predictions)["failed"], 1)


    def test_logic_entailment_accepts_modus_ponens_and_rejects_invalid_inference(self):
        tasks = self.root / "logic.jsonl"
        tasks.write_text("\n".join([
            json.dumps(record("mp", "logic_entailment",
                              {"premises":["rain","(not rain) or wet"],"conclusion":"wet"},
                              '{"entailed":true,"counterexample":null}')),
            json.dumps(record("affirm", "logic_entailment",
                              {"premises":["(not rain) or wet","wet"],"conclusion":"rain"},
                              '{"entailed":false,"counterexample":{"rain":false,"wet":true}}')),
        ]) + "\n", encoding="utf-8")
        predictions = self.root / "logic-predictions.jsonl"
        predictions.write_text("\n".join([
            json.dumps({"id":"mp","output":'{"entailed":true,"counterexample":null}'}),
            json.dumps({"id":"affirm","output":'{"entailed":false,"counterexample":{"rain":false,"wet":true}}'}),
        ]) + "\n", encoding="utf-8")
        result = evaluate(tasks, predictions_path=predictions)
        self.assertEqual(result["passed"], 2)
        self.assertEqual(result["failed"], 0)

    def test_logic_entailment_rejects_wrong_claim_and_unsafe_syntax(self):
        tasks = self.root / "logic.jsonl"
        tasks.write_text(json.dumps(record(
            "logic", "logic_entailment",
            {"premises":["(not rain) or wet","wet"],"conclusion":"rain"},
            '{"entailed":false,"counterexample":{"domain":["A","B"],"predicates":{"student":["A"]}}}')) + "\n", encoding="utf-8")
        predictions = self.root / "logic-predictions.jsonl"
        predictions.write_text(json.dumps({"id":"logic","output":'{"entailed":true,"counterexample":null}'}) + "\n",
                               encoding="utf-8")
        self.assertEqual(evaluate(tasks, predictions_path=predictions)["failed"], 1)
        unsafe = self.root / "unsafe.jsonl"
        unsafe.write_text(json.dumps(record(
            "unsafe", "logic_entailment",
            {"premises":["__import__('os').system('true')"],"conclusion":"p"},
            '{"entailed":false,"counterexample":{"domain":["A","B"],"predicates":{"student":["A"]}}}')) + "\n", encoding="utf-8")
        unsafe_predictions = self.root / "unsafe-predictions.jsonl"
        unsafe_predictions.write_text(json.dumps({"id":"unsafe","output":'{"entailed":false,"counterexample":{"domain":["A","B"],"predicates":{"student":["A"]}}}'}) + "\n",
                                      encoding="utf-8")
        self.assertEqual(evaluate(unsafe, predictions_path=unsafe_predictions)["failed"], 1)



    def test_logic_proof_verifies_premises_and_modus_ponens_trace(self):
        expected = {"premises":["rain","(not rain) or wet"],"conclusion":"wet"}
        proof = {"steps":[
            {"id":"p1","formula":"rain","rule":"premise","premise_index":0,"from":[]},
            {"id":"p2","formula":"(not rain) or wet","rule":"premise","premise_index":1,"from":[]},
            {"id":"s3","formula":"wet","rule":"modus_ponens","from":["p1","p2"]}
        ]}
        task = record("proof", "logic_proof", expected, json.dumps(proof))
        path = self.root / "proof.jsonl"
        path.write_text(json.dumps(task) + "\n", encoding="utf-8")
        predictions = self.root / "proof-predictions.jsonl"
        predictions.write_text(json.dumps({"id":"proof","output":json.dumps(proof)}) + "\n", encoding="utf-8")
        result = evaluate(path, predictions_path=predictions)
        self.assertEqual(result["passed"], 1)
        self.assertEqual(result["failed"], 0)


    def test_logic_proof_supports_and_rules_and_modus_tollens(self):
        expected = {
            "premises":["p","q","(not rain) or wet","not wet"],
            "conclusion":"not rain",
        }
        proof = {"steps":[
            {"id":"p1","formula":"p","rule":"premise","premise_index":0,"from":[]},
            {"id":"p2","formula":"q","rule":"premise","premise_index":1,"from":[]},
            {"id":"and","formula":"p and q","rule":"and_intro","from":["p1","p2"]},
            {"id":"extract","formula":"p","rule":"and_elim","from":["and"]},
            {"id":"imp","formula":"(not rain) or wet","rule":"premise","premise_index":2,"from":[]},
            {"id":"not_wet","formula":"not wet","rule":"premise","premise_index":3,"from":[]},
            {"id":"mt","formula":"not rain","rule":"modus_tollens","from":["imp","not_wet"]}
        ]}
        task = record("proof-rules", "logic_proof", expected, json.dumps(proof))
        path = self.root / "proof-rules.jsonl"
        path.write_text(json.dumps(task) + "\n", encoding="utf-8")
        predictions = self.root / "proof-rules-predictions.jsonl"
        predictions.write_text(json.dumps({"id":"proof-rules","output":json.dumps(proof)}) + "\n", encoding="utf-8")
        result = evaluate(path, predictions_path=predictions)
        self.assertEqual(result["passed"], 1)
        self.assertEqual(result["failed"], 0)

    def test_logic_proof_rejects_invalid_rule_and_forward_reference(self):
        expected = {"premises":["rain","(not rain) or wet"],"conclusion":"wet"}
        invalid = {"steps":[
            {"id":"p1","formula":"rain","rule":"premise","premise_index":0,"from":[]},
            {"id":"bad","formula":"wet","rule":"modus_ponens","from":["p1","missing"]}
        ]}
        task = record("proof", "logic_proof", expected, json.dumps(invalid))
        path = self.root / "proof-invalid.jsonl"
        path.write_text(json.dumps(task) + "\n", encoding="utf-8")
        predictions = self.root / "proof-invalid-predictions.jsonl"
        predictions.write_text(json.dumps({"id":"proof","output":json.dumps(invalid)}) + "\n", encoding="utf-8")
        self.assertEqual(evaluate(path, predictions_path=predictions)["failed"], 1)

    def test_logic_proof_requires_final_conclusion(self):
        expected = {"premises":["rain"],"conclusion":"wet"}
        proof = {"steps":[{"id":"p1","formula":"rain","rule":"premise","premise_index":0,"from":[]}]}
        task = record("proof", "logic_proof", expected, json.dumps(proof))
        path = self.root / "proof-final.jsonl"
        path.write_text(json.dumps(task) + "\n", encoding="utf-8")
        predictions = self.root / "proof-final-predictions.jsonl"
        predictions.write_text(json.dumps({"id":"proof","output":json.dumps(proof)}) + "\n", encoding="utf-8")
        self.assertEqual(evaluate(path, predictions_path=predictions)["failed"], 1)

    def test_predicate_entailment_handles_universal_and_existential_quantifiers(self):
        atom = lambda predicate, term: {"atom":{"predicate":predicate,"args":[term]}}
        universal = {"forall":{"var":"x","formula":{"implies":[atom("human","x"),atom("mortal","x")]}}}
        existential = {"exists":{"var":"x","formula":atom("student","x")}}
        tasks = self.root / "predicate.jsonl"
        tasks.write_text("\n".join([
            json.dumps(record("forall", "predicate_entailment", {
                "domain":["Socrates","Plato"],
                "predicates":{"human":["Socrates"],"mortal":["Socrates","Plato"]},
                "premises":[universal,atom("human","Socrates")],
                "conclusion":atom("mortal","Socrates")}, '{"entailed":true,"counterexample":null}')),
            json.dumps(record("exists", "predicate_entailment", {
                "domain":["A","B"],"predicates":{"student":["A"]},
                "premises":[existential],
                "conclusion":{"forall":{"var":"x","formula":atom("student","x")}}
            }, '{"entailed":false,"counterexample":{"domain":["A","B"],"predicates":{"student":["A"]}}}')),
        ]) + "\n", encoding="utf-8")
        predictions = self.root / "predicate-predictions.jsonl"
        predictions.write_text("\n".join([
            json.dumps({"id":"forall","output":'{"entailed":true,"counterexample":null}'}),
            json.dumps({"id":"exists","output":'{"entailed":false,"counterexample":{"domain":["A","B"],"predicates":{"student":["A"]}}}'}),
        ]) + "\n", encoding="utf-8")
        result = evaluate(tasks, predictions_path=predictions)
        self.assertEqual(result["passed"], 2)
        self.assertEqual(result["failed"], 0)

    def test_predicate_entailment_supports_binary_relations_and_quantifiers(self):
        atom = lambda *terms: {"atom": {"predicate": "Likes", "args": list(terms)}}
        universal = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": atom("x", "y")}
        }}}
        expected = {
            "domain": ["A", "B"],
            "predicates": {},
            "relations": {"Likes": [["A", "B"], ["B", "A"]]},
            "premises": [universal],
            "conclusion": {"exists": {"var": "y", "formula": atom("A", "y")}},
        }
        tasks = self.root / "binary-relations.jsonl"
        tasks.write_text(json.dumps(record(
            "binary-entails", "predicate_entailment", expected,
            '{"entailed":true,"counterexample":null}'
        )) + "\n", encoding="utf-8")
        predictions = self.root / "binary-relations-predictions.jsonl"
        predictions.write_text(json.dumps({
            "id": "binary-entails",
            "output": '{"entailed":true,"counterexample":null}'
        }) + "\n", encoding="utf-8")
        result = evaluate(tasks, predictions_path=predictions)
        self.assertEqual(result["passed"], 1)
        self.assertEqual(result["failed"], 0)

    def test_predicate_entailment_rejects_malformed_relation_tuples(self):
        from examples.evaluate_architect_taskbench import _predicate_entails
        malformed = (
            {"Likes": [["A"]]},
            {"Likes": [["A", "UNKNOWN"]]},
            {"Likes": [["A", "B", "A", "B", "A"]]},
            {"Likes": [["A", "B"], ["A", "B"]]},
            {"Likes": [["A", "B"], ["A", "B", "A"]]},
        )
        for relations in malformed:
            with self.subTest(relations=relations):
                spec = {
                    "domain": ["A", "B"], "predicates": {}, "relations": relations,
                    "premises": [{"atom": {"predicate": "Likes", "args": ["A", "B"]}}],
                    "conclusion": {"atom": {"predicate": "Likes", "args": ["A", "B"]}},
                }
                with self.assertRaises(ValueError):
                    _predicate_entails(spec)

        wrong_arity = {
            "domain": ["A", "B", "C"], "predicates": {},
            "relations": {"Between": [["A", "B", "C"]]},
            "premises": [{"atom": {"predicate": "Between", "args": ["A", "B"]}}],
            "conclusion": {"atom": {"predicate": "Between", "args": ["A", "B"]}},
        }
        with self.assertRaises(ValueError):
            _predicate_entails(wrong_arity)

    def test_predicate_proof_supports_binary_and_ternary_relation_atoms(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof
        binary = {"atom": {"predicate": "Likes", "args": ["A", "B"]}}
        ternary = {"atom": {"predicate": "Between", "args": ["A", "B", "C"]}}
        existential = {"exists": {"var": "z", "formula": {
            "atom": {"predicate": "Between", "args": ["A", "B", "z"]}
        }}}
        expected = {
            "domain": ["A", "B", "C"], "predicates": {},
            "relations": {"Likes": [["A", "B"]], "Between": [["A", "B", "C"]]},
            "premises": [binary, ternary], "conclusion": existential,
        }
        proof = {"steps": [
            {"id": "p1", "formula": binary, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "p2", "formula": ternary, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "e", "formula": existential, "rule": "exists_intro",
             "individual": "C", "from": ["p2"]},
        ]}
        self.assertTrue(_verify_predicate_proof(expected, proof)[0])

    def test_predicate_proof_quantifier_scopes_support_binary_relations(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof
        atom = lambda left, right: {
            "atom": {"predicate": "Knows", "args": [left, right]}
        }
        universal_x = {"forall": {"var": "x", "formula": atom("x", "B")}}
        universal_y = {"forall": {"var": "y", "formula": atom("y", "B")}}
        existential_x = {"exists": {"var": "x", "formula": atom("x", "B")}}
        witness_atom = atom("fresh_witness", "B")
        interpretation = {
            "domain": ["A", "B"], "predicates": {},
            "relations": {"Knows": [["A", "B"], ["B", "B"]]},
        }
        universal_expected = {
            **interpretation, "premises": [universal_x], "conclusion": universal_y,
        }
        universal_proof = {"steps": [
            {"id": "u", "formula": universal_x, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "i", "formula": atom("A", "B"), "rule": "forall_elim",
             "individual": "A", "from": ["u"]},
            {"id": "g", "formula": universal_y, "rule": "forall_intro",
             "individual": "A", "variable": "y", "from": ["i"]},
        ]}
        self.assertTrue(_verify_predicate_proof(universal_expected, universal_proof)[0])

        existential_expected = {
            **interpretation, "premises": [existential_x], "conclusion": existential_x,
        }
        existential_proof = {"steps": [
            {"id": "e", "formula": existential_x, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "w", "formula": witness_atom, "rule": "exists_assumption",
             "witness": "fresh_witness", "scope": "witness-scope", "from": ["e"]},
            {"id": "branch", "formula": existential_x, "rule": "exists_intro",
             "individual": "fresh_witness", "from": ["w"]},
            {"id": "out", "formula": existential_x, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["e", "branch"]},
        ]}
        self.assertTrue(_verify_predicate_proof(existential_expected, existential_proof)[0])

    def test_predicate_equality_and_inequality_semantics(self):
        from examples.evaluate_architect_taskbench import _predicate_entails
        equality = {"equals": ["x", "A"]}
        inequality = {"not_equals": ["A", "B"]}
        spec = {
            "domain": ["A", "B"], "predicates": {},
            "relations": {"Knows": [["A", "B"]]},
            "premises": [
                {"forall": {"var": "x", "formula": {
                    "implies": [equality, {"atom": {"predicate": "Knows", "args": ["x", "B"]}}]
                }}},
                inequality,
            ],
            "conclusion": {"atom": {"predicate": "Knows", "args": ["A", "B"]}},
        }
        self.assertTrue(_predicate_entails(spec))
        spec["conclusion"] = {"equals": ["A", "B"]}
        self.assertFalse(_predicate_entails(spec))

    def test_predicate_proof_supports_reflexive_equality_and_substitution(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof
        equality = {"equals": ["A", "B"]}
        source = {"atom": {"predicate": "Likes", "args": ["A", "C"]}}
        conclusion = {"atom": {"predicate": "Likes", "args": ["B", "C"]}}
        expected = {
            "domain": ["A", "B", "C"], "predicates": {},
            "relations": {"Likes": [["A", "C"], ["B", "C"]]},
            "premises": [equality, source], "conclusion": conclusion,
        }
        proof = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "like", "formula": source, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "sub", "formula": conclusion, "rule": "equality_elim", "from": ["eq", "like"]},
        ]}
        self.assertTrue(_verify_predicate_proof(expected, proof)[0])
        reversed_proof = {"steps": [dict(step) for step in proof["steps"]]}
        reversed_proof["steps"][-1]["from"] = ["like", "eq"]
        passed, reason = _verify_predicate_proof(expected, reversed_proof)
        self.assertTrue(passed, f"reversed equality/source references: {reason}")
        reflexive = {
            "domain": ["A"], "predicates": {}, "relations": {},
            "premises": [{"equals": ["A", "A"]}], "conclusion": {"equals": ["A", "A"]},
        }
        reflexive_proof = {"steps": [
            {"id": "refl", "formula": {"equals": ["A", "A"]},
             "rule": "equality_intro", "term": "A", "from": []},
        ]}
        self.assertTrue(_verify_predicate_proof(reflexive, reflexive_proof)[0])

    def test_predicate_equality_substitution_rejects_capture_and_bad_terms(self):
        from examples.evaluate_architect_taskbench import _predicate_replace_term, _predicate_entails
        quantified = {"forall": {"var": "y", "formula": {
            "atom": {"predicate": "Human", "args": ["A"]}
        }}}
        self.assertEqual(
            _predicate_replace_term(quantified, "A", "y"),
            {"forall": {"var": "_origin_alpha_0", "formula": {
                "atom": {"predicate": "Human", "args": ["y"]}
            }}},
        )

        # Alpha-renaming must also work several quantifier levels below the
        # replaced free occurrence, without changing the inner binder's scope.
        nested_capture = {"forall": {"var": "z", "formula": {
            "exists": {"var": "y", "formula": {
                "atom": {"predicate": "R", "args": ["A", "y"]}
            }}
        }}}
        self.assertEqual(
            _predicate_replace_term(nested_capture, "A", "y"),
            {"forall": {"var": "z", "formula": {
                "exists": {"var": "_origin_alpha_0", "formula": {
                    "atom": {"predicate": "R", "args": ["y", "_origin_alpha_0"]}
                }}
            }}},
        )

        # Nested shadowing binders are renamed independently; generated names
        # must not collide with an already-renamed enclosing binder.
        shadowed_binders = {"forall": {"var": "y", "formula": {
            "exists": {"var": "y", "formula": {
                "atom": {"predicate": "R", "args": ["A", "y"]}
            }}
        }}}
        self.assertEqual(
            _predicate_replace_term(shadowed_binders, "A", "y"),
            {"forall": {"var": "_origin_alpha_0", "formula": {
                "exists": {"var": "_origin_alpha_1", "formula": {
                    "atom": {"predicate": "R", "args": ["y", "_origin_alpha_1"]}
                }}
            }}},
        )

        # A binder for the source term shadows that term: do not replace it,
        # and do not descend into its scope.
        shadowed_source = {"forall": {"var": "A", "formula": {
            "exists": {"var": "z", "formula": {
                "atom": {"predicate": "R", "args": ["A", "z"]}
            }}
        }}}
        self.assertEqual(
            _predicate_replace_term(shadowed_source, "A", "B"),
            shadowed_source,
        )

        # Replacing a free term remains valid through unrelated nested binders.
        nested_safe = {"forall": {"var": "z", "formula": {
            "exists": {"var": "w", "formula": {
                "atom": {"predicate": "R", "args": ["A", "z", "w"]}
            }}
        }}}
        self.assertEqual(
            _predicate_replace_term(nested_safe, "A", "B"),
            {"forall": {"var": "z", "formula": {
                "exists": {"var": "w", "formula": {                    "atom": {"predicate": "R", "args": ["B", "z", "w"]}
                }}
            }}},
        )
        malformed = {
            "domain": ["A", "B"], "predicates": {}, "relations": {},
            "premises": [{"equals": ["A", "UNKNOWN"]}],
            "conclusion": {"equals": ["A", "A"]},
        }
        with self.assertRaises(ValueError):
            _predicate_entails(malformed)

    def test_predicate_equality_rules_cover_quantifiers_and_relational_chains(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_substitute, _predicate_generalize, _verify_predicate_proof,
        )
        equality = {"equals": ["x", "x"]}
        self.assertEqual(_predicate_substitute(equality, "x", "A"), {"equals": ["A", "A"]})

        quantified_substitution = {"forall": {"var": "z", "formula": {
            "exists": {"var": "A", "formula": {
                "atom": {"predicate": "R", "args": ["x", "z", "A"]}
            }}
        }}}
        self.assertEqual(
            _predicate_substitute(quantified_substitution, "x", "A"),
            {"forall": {"var": "z", "formula": {
                "exists": {"var": "_origin_alpha_0", "formula": {
                    "atom": {"predicate": "R", "args": ["A", "z", "_origin_alpha_0"]}
                }}
            }}},
        )
        self.assertEqual(_predicate_generalize({"not_equals": ["A", "B"]}, "A", "x"),
                         {"not_equals": ["x", "B"]})

        # Generalization must not capture an existing nested binder.
        nested_binder_collision = {"forall": {"var": "z", "formula": {
            "exists": {"var": "x", "formula": {
                "atom": {"predicate": "R", "args": ["A", "z", "x"]}
            }}
        }}}
        self.assertEqual(
            _predicate_generalize(nested_binder_collision, "A", "x"),
            {"forall": {"var": "z", "formula": {
                "exists": {"var": "_origin_alpha_0", "formula": {
                    "atom": {"predicate": "R", "args": ["x", "z", "_origin_alpha_0"]}
                }}
            }}},
        )

        nested_generalization_shadowing = {"forall": {"var": "x", "formula": {
            "exists": {"var": "x", "formula": {
                "atom": {"predicate": "R", "args": ["A", "x"]}
            }}
        }}}
        self.assertEqual(
            _predicate_generalize(nested_generalization_shadowing, "A", "x"),
            {"forall": {"var": "_origin_alpha_0", "formula": {
                "exists": {"var": "_origin_alpha_1", "formula": {
                    "atom": {"predicate": "R", "args": ["x", "_origin_alpha_1"]}
                }}
            }}},
        )

        # A binder named like the eigen-individual is alpha-renamed; its
        # bound occurrences stay bound and are not generalized.
        shadowed_eigen = {"forall": {"var": "A", "formula": {
            "atom": {"predicate": "R", "args": ["A"]}
        }}}
        self.assertEqual(
            _predicate_generalize(shadowed_eigen, "A", "x"),
            {"forall": {"var": "_origin_alpha_0", "formula": {
                "atom": {"predicate": "R", "args": ["_origin_alpha_0"]}
            }}},
        )

        parent = {"atom": {"predicate": "Parent", "args": ["A", "B"]}}
        ancestor = {"atom": {"predicate": "Ancestor", "args": ["A", "B"]}}
        parent_to_ancestor = {"implies": [parent, ancestor]}
        expected = {
            "domain": ["A", "B"], "predicates": {},
            "relations": {"Parent": [["A", "B"]], "Ancestor": [["A", "B"]]},
            "premises": [parent_to_ancestor, parent], "conclusion": ancestor,
        }
        proof = {"steps": [
            {"id": "rule", "formula": parent_to_ancestor, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "fact", "formula": parent, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "result", "formula": ancestor, "rule": "modus_ponens",
             "from": ["rule", "fact"]},
        ]}
        self.assertTrue(_verify_predicate_proof(expected, proof)[0])

    def test_predicate_modus_ponens_and_tollens_accept_reversed_source_order(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        p = {"atom": {"predicate": "P", "args": ["A"]}}
        q = {"atom": {"predicate": "Q", "args": ["A"]}}
        implication = {"implies": [p, q]}
        cases = [
            ("modus_ponens", [implication, p], q, "not-used"),
            ("modus_tollens", [implication, {"not": q}], {"not": p}, "not-used"),
        ]
        for rule, premises, conclusion, _ in cases:
            expected = {
                "domain": ["A"], "predicates": {"P": ["A"], "Q": []},
                "premises": premises, "conclusion": conclusion,
            }
            for refs in (["first", "second"], ["second", "first"]):
                proof = {"steps": [
                    {"id": "first", "formula": premises[0], "rule": "premise",
                     "premise_index": 0, "from": []},
                    {"id": "second", "formula": premises[1], "rule": "premise",
                     "premise_index": 1, "from": []},
                    {"id": "result", "formula": conclusion, "rule": rule, "from": refs},
                ]}
                passed, reason = _verify_predicate_proof(expected, proof)
                self.assertTrue(passed, f"{rule} with refs {refs}: {reason}")


    def test_predicate_proof_detects_equality_inequality_contradiction(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof
        equal = {"equals": ["A", "B"]}
        unequal = {"not_equals": ["B", "A"]}
        expected = {
            "domain": ["A", "B"], "predicates": {}, "relations": {},
            "premises": [equal, unequal], "conclusion": {"false": True},
        }
        proof = {"steps": [
            {"id": "eq", "formula": equal, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "neq", "formula": unequal, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "false", "formula": {"false": True}, "rule": "contradiction",
             "from": ["eq", "neq"]},
        ]}
        self.assertTrue(_verify_predicate_proof(expected, proof)[0])

    def test_predicate_entailment_rejects_unbounded_domain_and_bad_formula(self):
        tasks = self.root / "predicate.jsonl"
        tasks.write_text(json.dumps(record("bad", "predicate_entailment", {
            "domain":["A"],"predicates":{},
            "premises":[{"call":"unsafe"}],"conclusion":{"atom":{"predicate":"P","args":["A"]}}
        }, '{"entailed":false,"counterexample":{"domain":["A","B"],"predicates":{"student":["A"]}}}')) + "\n", encoding="utf-8")
        predictions = self.root / "predicate-predictions.jsonl"
        predictions.write_text(json.dumps({"id":"bad","output":'{"entailed":false,"counterexample":{"domain":["A","B"],"predicates":{"student":["A"]}}}'}) + "\n",
                               encoding="utf-8")
        self.assertEqual(evaluate(tasks, predictions_path=predictions)["failed"], 1)



    def test_predicate_countermodel_must_satisfy_premises_and_falsify_conclusion(self):
        atom = lambda predicate, term: {"atom":{"predicate":predicate,"args":[term]}}
        task = record("countermodel", "predicate_entailment", {
            "domain":["A","B"], "predicates":{"student":["A"]},
            "premises":[{"exists":{"var":"x","formula":atom("student","x")}}],
            "conclusion":{"forall":{"var":"x","formula":atom("student","x")}}
        }, '{"entailed":false,"counterexample":{"domain":["A","B"],"predicates":{"student":["A"]}}}')
        path = self.root / "predicate-countermodel.jsonl"
        path.write_text(json.dumps(task) + "\n", encoding="utf-8")
        predictions = self.root / "predicate-countermodel-predictions.jsonl"
        predictions.write_text(json.dumps({"id":"countermodel","output":
            '{"entailed":false,"counterexample":{"domain":["A","B"],"predicates":{"student":["A"]}}}'}) + "\n",
            encoding="utf-8")
        self.assertEqual(evaluate(path, predictions_path=predictions)["passed"], 1)
        predictions.write_text(json.dumps({"id":"countermodel","output":
            '{"entailed":false,"counterexample":{"domain":["A","B"],"predicates":{"student":["A","B"]}}}'}) + "\n",
            encoding="utf-8")
        self.assertEqual(evaluate(path, predictions_path=predictions)["failed"], 1)

    def test_logic_counterexample_must_satisfy_premises_and_falsify_conclusion(self):
        task = record("ce", "logic_entailment",
                      {"premises":["(not rain) or wet","wet"],"conclusion":"rain"},
                      '{"entailed":false,"counterexample":{"rain":false,"wet":true}}')
        path = self.root / "counterexample.jsonl"
        path.write_text(json.dumps(task) + "\n", encoding="utf-8")
        predictions = self.root / "counterexample-predictions.jsonl"
        predictions.write_text(json.dumps({"id":"ce","output":
            '{"entailed":false,"counterexample":{"rain":false,"wet":true}}'}) + "\n",
            encoding="utf-8")
        self.assertEqual(evaluate(path, predictions_path=predictions)["passed"], 1)
        predictions.write_text(json.dumps({"id":"ce","output":
            '{"entailed":false,"counterexample":{"rain":true,"wet":true}}'}) + "\n",
            encoding="utf-8")
        self.assertEqual(evaluate(path, predictions_path=predictions)["failed"], 1)

    def test_logic_entailment_requires_null_counterexample_when_valid(self):
        task = record("valid", "logic_entailment",
                      {"premises":["rain","(not rain) or wet"],"conclusion":"wet"},
                      '{"entailed":true,"counterexample":null}')
        path = self.root / "valid-logic.jsonl"
        path.write_text(json.dumps(task) + "\n", encoding="utf-8")
        predictions = self.root / "valid-logic-predictions.jsonl"
        predictions.write_text(json.dumps({"id":"valid","output":
            '{"entailed":true,"counterexample":{"rain":true,"wet":true}}'}) + "\n",
            encoding="utf-8")
        self.assertEqual(evaluate(path, predictions_path=predictions)["failed"], 1)


    def test_logic_proof_supports_assumption_scope_and_implication_introduction(self):
        expected = {"premises":["rain"],"conclusion":"(not wet) or rain"}
        proof = {"steps":[
            {"id":"p1","formula":"rain","rule":"premise","premise_index":0,"from":[]},
            {"id":"a1","formula":"wet","rule":"assumption","scope":"s1","from":[]},
            {"id":"i1","formula":"(not wet) or rain","rule":"implication_intro","discharge":"a1","from":["p1"]},
        ]}
        task = record("scoped-proof","logic_proof",expected,json.dumps(proof))
        path = self.root / "scoped-proof.jsonl"
        path.write_text(json.dumps(task) + "\n",encoding="utf-8")
        predictions = self.root / "scoped-proof-predictions.jsonl"
        predictions.write_text(json.dumps({"id":"scoped-proof","output":json.dumps(proof)}) + "\n",encoding="utf-8")
        result = evaluate(path,predictions_path=predictions)
        self.assertEqual(result["passed"],1)
        self.assertEqual(result["failed"],0)

    def test_logic_proof_rejects_undischarged_or_wrong_assumption_scope(self):
        expected = {"premises":["rain"],"conclusion":"(not wet) or rain"}
        open_scope = {"steps":[
            {"id":"p1","formula":"rain","rule":"premise","premise_index":0,"from":[]},
            {"id":"a1","formula":"wet","rule":"assumption","scope":"s1","from":[]},
            {"id":"i1","formula":"(not wet) or rain","rule":"implication_intro","discharge":"other","from":["p1"]},
        ]}
        wrong_consequent = {"steps":[
            {"id":"p1","formula":"rain","rule":"premise","premise_index":0,"from":[]},
            {"id":"a1","formula":"wet","rule":"assumption","scope":"s1","from":[]},
            {"id":"i1","formula":"(not rain) or wet","rule":"implication_intro","discharge":"a1","from":["p1"]},
        ]}
        for index, proof in enumerate((open_scope,wrong_consequent)):
            task=record(f"bad-scope-{index}","logic_proof",expected,json.dumps(proof))
            path=self.root/f"bad-scope-{index}.jsonl"
            path.write_text(json.dumps(task)+"\n",encoding="utf-8")
            predictions=self.root/f"bad-scope-predictions-{index}.jsonl"
            predictions.write_text(json.dumps({"id":f"bad-scope-{index}","output":json.dumps(proof)})+"\n",encoding="utf-8")
            self.assertEqual(evaluate(path,predictions_path=predictions)["failed"],1)

    def test_logic_proof_cannot_reference_lines_from_closed_assumption_scopes(self):
        expected={"premises":["rain"],"conclusion":"(not wet) or rain"}
        proof={"steps":[
            {"id":"p1","formula":"rain","rule":"premise","premise_index":0,"from":[]},
            {"id":"a1","formula":"wet","rule":"assumption","scope":"s1","from":[]},
            {"id":"i1","formula":"(not wet) or rain","rule":"implication_intro","discharge":"a1","from":["p1"]},
            {"id":"leak","formula":"wet","rule":"and_elim","from":["a1"]},
        ]}
        task=record("scope-leak","logic_proof",expected,json.dumps(proof))
        path=self.root/"scope-leak.jsonl"
        path.write_text(json.dumps(task)+"\n",encoding="utf-8")
        predictions=self.root/"scope-leak-predictions.jsonl"
        predictions.write_text(json.dumps({"id":"scope-leak","output":json.dumps(proof)})+"\n",encoding="utf-8")
        self.assertEqual(evaluate(path,predictions_path=predictions)["failed"],1)


    def test_logic_proof_supports_nested_assumption_scopes(self):
        expected={"premises":["r"],"conclusion":"(not p) or ((not q) or r)"}
        proof={"steps":[
            {"id":"p1","formula":"r","rule":"premise","premise_index":0,"from":[]},
            {"id":"a1","formula":"p","rule":"assumption","scope":"outer","from":[]},
            {"id":"a2","formula":"q","rule":"assumption","scope":"inner","from":[]},
            {"id":"i1","formula":"(not q) or r","rule":"implication_intro","discharge":"a2","from":["p1"]},
            {"id":"i2","formula":"(not p) or ((not q) or r)","rule":"implication_intro","discharge":"a1","from":["i1"]},
        ]}
        task=record("nested-proof","logic_proof",expected,json.dumps(proof))
        path=self.root/"nested-proof.jsonl"
        path.write_text(json.dumps(task)+"\n",encoding="utf-8")
        predictions=self.root/"nested-proof-predictions.jsonl"
        predictions.write_text(json.dumps({"id":"nested-proof","output":json.dumps(proof)})+"\n",encoding="utf-8")
        result=evaluate(path,predictions_path=predictions)
        self.assertEqual(result["passed"],1)
        self.assertEqual(result["failed"],0)

    def test_logic_proof_enforces_scope_depth_limit(self):
        expected={"premises":["p"],"conclusion":"p"}
        steps=[{"id":"p1","formula":"p","rule":"premise","premise_index":0,"from":[]}]
        for index in range(9):
            steps.append({"id":f"a{index}","formula":f"p{index}","rule":"assumption","scope":f"s{index}","from":[]})
        proof={"steps":steps}
        task=record("deep-scope","logic_proof",expected,json.dumps(proof))
        path=self.root/"deep-scope.jsonl"
        path.write_text(json.dumps(task)+"\n",encoding="utf-8")
        predictions=self.root/"deep-scope-predictions.jsonl"
        predictions.write_text(json.dumps({"id":"deep-scope","output":json.dumps(proof)})+"\n",encoding="utf-8")
        self.assertEqual(evaluate(path,predictions_path=predictions)["failed"],1)

    def test_logic_proof_supports_proof_by_contradiction(self):
        expected={"premises":["p"],"conclusion":"p"}
        proof={"steps":[{"id":"p1","formula":"p","rule":"premise","premise_index":0,"from":[]},{"id":"a1","formula":"not p","rule":"assumption","scope":"s1","from":[]},{"id":"c1","formula":"False","rule":"contradiction","from":["p1","a1"]},{"id":"r1","formula":"p","rule":"proof_by_contradiction","discharge":"a1","from":["c1"]}]}
        task=record("pbc","logic_proof",expected,json.dumps(proof))
        path=self.root/"pbc.jsonl"; path.write_text(json.dumps(task)+"\n",encoding="utf-8")
        pred=self.root/"pbc-pred.jsonl"; pred.write_text(json.dumps({"id":"pbc","output":json.dumps(proof)})+"\n",encoding="utf-8")
        result=evaluate(path,predictions_path=pred)
        self.assertEqual(result["passed"],1); self.assertEqual(result["failed"],0)

    def test_logic_proof_rejects_non_complementary_contradiction_sources(self):
        expected={"premises":["p","q"],"conclusion":"p"}
        proof={"steps":[{"id":"p1","formula":"p","rule":"premise","premise_index":0,"from":[]},{"id":"p2","formula":"q","rule":"premise","premise_index":1,"from":[]},{"id":"a1","formula":"not p","rule":"assumption","scope":"s1","from":[]},{"id":"c1","formula":"False","rule":"contradiction","from":["p2","a1"]},{"id":"r1","formula":"p","rule":"proof_by_contradiction","discharge":"a1","from":["c1"]}]}
        task=record("bad-pair","logic_proof",expected,json.dumps(proof))
        path=self.root/"bad-pair.jsonl"; path.write_text(json.dumps(task)+"\n",encoding="utf-8")
        pred=self.root/"bad-pair-pred.jsonl"; pred.write_text(json.dumps({"id":"bad-pair","output":json.dumps(proof)})+"\n",encoding="utf-8")
        self.assertEqual(evaluate(path,predictions_path=pred)["failed"],1)

    def test_logic_proof_rejects_wrong_assumption_for_contradiction_discharge(self):
        expected={"premises":["p"],"conclusion":"p"}
        proof={"steps":[{"id":"p1","formula":"p","rule":"premise","premise_index":0,"from":[]},{"id":"a1","formula":"q","rule":"assumption","scope":"s1","from":[]},{"id":"c1","formula":"False","rule":"contradiction","from":["p1","a1"]},{"id":"r1","formula":"p","rule":"proof_by_contradiction","discharge":"a1","from":["c1"]}]}
        task=record("bad-discharge","logic_proof",expected,json.dumps(proof))
        path=self.root/"bad-discharge.jsonl"; path.write_text(json.dumps(task)+"\n",encoding="utf-8")
        pred=self.root/"bad-discharge-pred.jsonl"; pred.write_text(json.dumps({"id":"bad-discharge","output":json.dumps(proof)})+"\n",encoding="utf-8")
        self.assertEqual(evaluate(path,predictions_path=pred)["failed"],1)

    def test_logic_proof_cannot_reuse_contradiction_from_closed_scope(self):
        expected={"premises":["p"],"conclusion":"p"}
        proof={"steps":[{"id":"p1","formula":"p","rule":"premise","premise_index":0,"from":[]},{"id":"a1","formula":"not p","rule":"assumption","scope":"s1","from":[]},{"id":"c1","formula":"False","rule":"contradiction","from":["p1","a1"]},{"id":"r1","formula":"p","rule":"proof_by_contradiction","discharge":"a1","from":["c1"]},{"id":"leak","formula":"False","rule":"and_elim","from":["c1"]}]}
        task=record("pbc-leak","logic_proof",expected,json.dumps(proof))
        path=self.root/"pbc-leak.jsonl"; path.write_text(json.dumps(task)+"\n",encoding="utf-8")
        pred=self.root/"pbc-leak-pred.jsonl"; pred.write_text(json.dumps({"id":"pbc-leak","output":json.dumps(proof)})+"\n",encoding="utf-8")
        self.assertEqual(evaluate(path,predictions_path=pred)["failed"],1)

    def test_logic_proof_rejects_unscoped_disjunction_elimination(self):
        expected = {"premises":["p or q","(not p) or r","(not q) or r"],"conclusion":"r"}
        proof = {"steps":[
            {"id":"d","formula":"p or q","rule":"premise","premise_index":0,"from":[]},
            {"id":"pc","formula":"(not p) or r","rule":"premise","premise_index":1,"from":[]},
            {"id":"qc","formula":"(not q) or r","rule":"premise","premise_index":2,"from":[]},
            {"id":"result","formula":"r","rule":"or_elim","from":["d","pc","qc"]},
        ]}
        task = record("or-elim-unscoped", "logic_proof", expected, json.dumps(proof))
        path = self.root / "or-elim-unscoped.jsonl"
        path.write_text(json.dumps(task) + "\n", encoding="utf-8")
        predictions = self.root / "or-elim-unscoped-predictions.jsonl"
        predictions.write_text(json.dumps({"id":"or-elim-unscoped","output":json.dumps(proof)}) + "\n",
                               encoding="utf-8")
        result = evaluate(path, predictions_path=predictions)
        self.assertEqual(result["passed"], 0)
        self.assertEqual(result["failed"], 1)


    def test_logic_proof_supports_scoped_disjunction_elimination(self):
        expected={"premises":["p or q","(not p) or r","(not q) or r"],"conclusion":"r"}
        proof={"steps":[
            {"id":"d","formula":"p or q","rule":"premise","premise_index":0,"from":[]},
            {"id":"pc","formula":"(not p) or r","rule":"premise","premise_index":1,"from":[]},
            {"id":"qc","formula":"(not q) or r","rule":"premise","premise_index":2,"from":[]},
            {"id":"ap","formula":"p","rule":"assumption","scope":"case-p","from":[]},
            {"id":"rp","formula":"r","rule":"modus_ponens","from":["ap","pc"]},
            {"id":"ip","formula":"(not p) or r","rule":"implication_intro","discharge":"ap","from":["rp"]},
            {"id":"aq","formula":"q","rule":"assumption","scope":"case-q","from":[]},
            {"id":"rq","formula":"r","rule":"modus_ponens","from":["aq","qc"]},
            {"id":"iq","formula":"(not q) or r","rule":"implication_intro","discharge":"aq","from":["rq"]},
            {"id":"result","formula":"r","rule":"or_elim","from":["d","ip","iq"]},
        ]}
        task=record("scoped-or-elim","logic_proof",expected,json.dumps(proof))
        path=self.root/"scoped-or-elim.jsonl"
        path.write_text(json.dumps(task)+"\n",encoding="utf-8")
        pred=self.root/"scoped-or-elim-pred.jsonl"
        pred.write_text(json.dumps({"id":"scoped-or-elim","output":json.dumps(proof)})+"\n",encoding="utf-8")
        result=evaluate(path,predictions_path=pred)
        self.assertEqual(result["passed"],1)
        self.assertEqual(result["failed"],0)


    def test_logic_proof_rejects_case_discharge_for_wrong_disjunct(self):
        expected={"premises":["p or q","(not p) or r","(not q) or r"],"conclusion":"r"}
        proof={"steps":[
            {"id":"d","formula":"p or q","rule":"premise","premise_index":0,"from":[]},
            {"id":"pc","formula":"(not p) or r","rule":"premise","premise_index":1,"from":[]},
            {"id":"qc","formula":"(not q) or r","rule":"premise","premise_index":2,"from":[]},
            {"id":"ap","formula":"p","rule":"assumption","scope":"case-p","from":[]},
            {"id":"rp","formula":"r","rule":"modus_ponens","from":["ap","pc"]},
            {"id":"ip","formula":"(not q) or r","rule":"implication_intro","discharge":"ap","from":["rp"]},
            {"id":"aq","formula":"q","rule":"assumption","scope":"case-q","from":[]},
            {"id":"rq","formula":"r","rule":"modus_ponens","from":["aq","qc"]},
            {"id":"iq","formula":"(not q) or r","rule":"implication_intro","discharge":"aq","from":["rq"]},
            {"id":"result","formula":"r","rule":"or_elim","from":["d","ip","iq"]},
        ]}
        task=record("bad-scoped-or-elim","logic_proof",expected,json.dumps(proof))
        path=self.root/"bad-scoped-or-elim.jsonl"
        path.write_text(json.dumps(task)+"\n",encoding="utf-8")
        pred=self.root/"bad-scoped-or-elim-pred.jsonl"
        pred.write_text(json.dumps({"id":"bad-scoped-or-elim","output":json.dumps(proof)})+"\n",encoding="utf-8")
        result=evaluate(path,predictions_path=pred)
        self.assertEqual(result["passed"],0)
        self.assertEqual(result["failed"],1)


    def test_logic_proof_supports_double_negation_rules_and_rejects_mismatch(self):
        cases = [
            ("dn-elim", {"premises":["not not p"],"conclusion":"p"},
             {"steps":[
                 {"id":"p1","formula":"not not p","rule":"premise","premise_index":0,"from":[]},
                 {"id":"d1","formula":"p","rule":"double_negation_elim","from":["p1"]},
             ]}, 1),
            ("dn-intro", {"premises":["p"],"conclusion":"not not p"},
             {"steps":[
                 {"id":"p1","formula":"p","rule":"premise","premise_index":0,"from":[]},
                 {"id":"d1","formula":"not not p","rule":"double_negation_intro","from":["p1"]},
             ]}, 1),
            ("dn-bad", {"premises":["not not p"],"conclusion":"q"},
             {"steps":[
                 {"id":"p1","formula":"not not p","rule":"premise","premise_index":0,"from":[]},
                 {"id":"d1","formula":"q","rule":"double_negation_elim","from":["p1"]},
             ]}, 0),
        ]
        for task_id, expected, proof, should_pass in cases:
            task=record(task_id,"logic_proof",expected,json.dumps(proof))
            path=self.root/f"{task_id}.jsonl"
            path.write_text(json.dumps(task)+"\n",encoding="utf-8")
            pred=self.root/f"{task_id}-pred.jsonl"
            pred.write_text(json.dumps({"id":task_id,"output":json.dumps(proof)})+"\n",encoding="utf-8")
            result=evaluate(path,predictions_path=pred)
            self.assertEqual(result["passed"],should_pass)
            self.assertEqual(result["failed"],1-should_pass)


    def test_predicate_proof_supports_quantifier_rules_and_rejects_mismatch(self):
        atom_a = {"atom": {"predicate": "Human", "args": ["a"]}}
        atom_b = {"atom": {"predicate": "Human", "args": ["b"]}}
        universal = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "Human", "args": ["x"]}
        }}}
        existential = {"exists": {"var": "x", "formula": {
            "atom": {"predicate": "Human", "args": ["x"]}
        }}}
        nested_universal = {"forall": {"var": "x", "formula": {
            "forall": {"var": "y", "formula": {
                "atom": {"predicate": "Human", "args": ["x"]}
            }}
        }}}
        captured_formula = {"forall": {"var": "y", "formula": {
            "atom": {"predicate": "Human", "args": ["y"]}
        }}}
        cases = [
            ("forall-elim",
             {"domain": ["a", "b"], "predicates": {"Human": ["a"]},
              "premises": [universal], "conclusion": atom_a},
             {"steps": [
                 {"id": "u", "formula": universal, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "i", "formula": atom_a, "rule": "forall_elim", "individual": "a", "from": ["u"]},
             ]}, 1),
            ("exists-intro",
             {"domain": ["a", "b"], "predicates": {"Human": ["a"]},
              "premises": [atom_a], "conclusion": existential},
             {"steps": [
                 {"id": "a", "formula": atom_a, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "e", "formula": existential, "rule": "exists_intro", "individual": "a", "from": ["a"]},
             ]}, 1),
            ("forall-wrong",
             {"domain": ["a", "b"], "predicates": {"Human": ["a"]},
              "premises": [universal], "conclusion": atom_b},
             {"steps": [
                 {"id": "u", "formula": universal, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "i", "formula": atom_b, "rule": "forall_elim", "individual": "a", "from": ["u"]},
             ]}, 0),
            ("capture",
             {"domain": ["y", "b"], "predicates": {"Human": ["y", "b"]},
              "premises": [nested_universal], "conclusion": captured_formula},
             {"steps": [
                 {"id": "u", "formula": nested_universal, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "i", "formula": captured_formula, "rule": "forall_elim", "individual": "y", "from": ["u"]},
             ]}, 0),
        ]
        for task_id, expected, proof, should_pass in cases:
            task = record(task_id, "predicate_proof", expected, json.dumps(proof))
            path = self.root / f"{task_id}.jsonl"
            path.write_text(json.dumps(task) + "\n", encoding="utf-8")
            pred = self.root / f"{task_id}-pred.jsonl"
            pred.write_text(json.dumps({"id": task_id, "output": json.dumps(proof)}) + "\n", encoding="utf-8")
            result = evaluate(path, predictions_path=pred)
            self.assertEqual(result["passed"], should_pass)
            self.assertEqual(result["failed"], 1 - should_pass)


    def test_predicate_proof_supports_bounded_connective_rules(self):
        atom_a = {"atom": {"predicate": "Human", "args": ["a"]}}
        atom_b = {"atom": {"predicate": "Human", "args": ["b"]}}
        conjunction = {"and": [atom_a, atom_b]}
        disjunction = {"or": [atom_a, atom_b]}
        cases = [
            ("predicate-and-intro",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [atom_a, atom_b], "conclusion": conjunction},
             {"steps": [
                 {"id": "a", "formula": atom_a, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "b", "formula": atom_b, "rule": "premise", "premise_index": 1, "from": []},
                 {"id": "ab", "formula": conjunction, "rule": "and_intro", "from": ["a", "b"]},
             ]}, 1),
            ("predicate-and-elim",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [conjunction], "conclusion": atom_b},
             {"steps": [
                 {"id": "ab", "formula": conjunction, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "b", "formula": atom_b, "rule": "and_elim", "from": ["ab"]},
             ]}, 1),
            ("predicate-or-intro",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [atom_a], "conclusion": disjunction},
             {"steps": [
                 {"id": "a", "formula": atom_a, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "or", "formula": disjunction, "rule": "or_intro", "from": ["a"]},
             ]}, 1),
            ("predicate-and-intro-wrong",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [atom_a, atom_b], "conclusion": {"and": [atom_a, atom_a]}},
             {"steps": [
                 {"id": "a", "formula": atom_a, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "b", "formula": atom_b, "rule": "premise", "premise_index": 1, "from": []},
                 {"id": "bad", "formula": {"and": [atom_a, atom_a]}, "rule": "and_intro", "from": ["a", "b"]},
             ]}, 0),
            ("predicate-or-intro-wrong",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [atom_a], "conclusion": disjunction},
             {"steps": [
                 {"id": "a", "formula": atom_a, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "bad", "formula": {"or": [atom_b]}, "rule": "or_intro", "from": ["a"]},
             ]}, 0),
        ]
        for task_id, expected, proof, should_pass in cases:
            task = record(task_id, "predicate_proof", expected, json.dumps(proof))
            path = self.root / f"{task_id}.jsonl"
            path.write_text(json.dumps(task) + "\n", encoding="utf-8")
            pred = self.root / f"{task_id}-pred.jsonl"
            pred.write_text(json.dumps({"id": task_id, "output": json.dumps(proof)}) + "\n", encoding="utf-8")
            result = evaluate(path, predictions_path=pred)
            self.assertEqual(result["passed"], should_pass)
            self.assertEqual(result["failed"], 1 - should_pass)


    def test_predicate_proof_supports_scoped_implication_and_or_elimination(self):
        atom_a = {"atom": {"predicate": "Human", "args": ["a"]}}
        atom_b = {"atom": {"predicate": "Human", "args": ["b"]}}
        atom_c = {"atom": {"predicate": "Human", "args": ["c"]}}
        disjunction = {"or": [atom_a, atom_b]}
        a_to_c = {"implies": [atom_a, atom_c]}
        b_to_c = {"implies": [atom_b, atom_c]}
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {"Human": ["a", "b", "c"]},
            "premises": [disjunction, a_to_c, b_to_c],
            "conclusion": atom_c,
        }
        valid = {"steps": [
            {"id": "d", "formula": disjunction, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "ac", "formula": a_to_c, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "bc", "formula": b_to_c, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "assume-a", "formula": atom_a, "rule": "assumption", "scope": "case-a", "from": []},
            {"id": "derive-c-a", "formula": atom_c, "rule": "modus_ponens", "from": ["ac", "assume-a"]},
            {"id": "a-implies-c", "formula": a_to_c, "rule": "implication_intro",
             "discharge": "case-a", "from": ["assume-a", "derive-c-a"]},
            {"id": "assume-b", "formula": atom_b, "rule": "assumption", "scope": "case-b", "from": []},
            {"id": "derive-c-b", "formula": atom_c, "rule": "modus_ponens", "from": ["bc", "assume-b"]},
            {"id": "b-implies-c", "formula": b_to_c, "rule": "implication_intro",
             "discharge": "case-b", "from": ["assume-b", "derive-c-b"]},
            {"id": "result", "formula": atom_c, "rule": "or_elim", "from": ["d", "a-implies-c", "b-implies-c"]},
        ]}
        forged = json.loads(json.dumps(valid))
        forged["steps"][5] = {
            "id": "a-implies-c", "formula": a_to_c, "rule": "premise",
            "premise_index": 1, "from": [],
        }
        cases = [
            ("predicate-scoped-or-elim-valid", valid, 1),
            ("predicate-scoped-or-elim-forged-branch", forged, 0),
        ]
        for task_id, proof, should_pass in cases:
            task = record(task_id, "predicate_proof", expected, json.dumps(proof))
            path = self.root / f"{task_id}.jsonl"
            path.write_text(json.dumps(task) + "\n", encoding="utf-8")
            pred = self.root / f"{task_id}-pred.jsonl"
            pred.write_text(json.dumps({"id": task_id, "output": json.dumps(proof)}) + "\n", encoding="utf-8")
            result = evaluate(path, predictions_path=pred)
            self.assertEqual(result["passed"], should_pass)
            self.assertEqual(result["failed"], 1 - should_pass)


    def test_predicate_or_elimination_accepts_reverse_branch_reference_order(self):
        atom_a = {"atom": {"predicate": "Human", "args": ["a"]}}
        atom_b = {"atom": {"predicate": "Human", "args": ["b"]}}
        atom_c = {"atom": {"predicate": "Human", "args": ["c"]}}
        disjunction = {"or": [atom_a, atom_b]}
        a_to_c = {"implies": [atom_a, atom_c]}
        b_to_c = {"implies": [atom_b, atom_c]}
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {"Human": ["a", "b", "c"]},
            "premises": [disjunction, a_to_c, b_to_c],
            "conclusion": atom_c,
        }
        proof = {"steps": [
            {"id": "d", "formula": disjunction, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "ac", "formula": a_to_c, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "bc", "formula": b_to_c, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "assume-a", "formula": atom_a, "rule": "assumption",
             "scope": "case-a", "from": []},
            {"id": "derive-c-a", "formula": atom_c, "rule": "modus_ponens",
             "from": ["ac", "assume-a"]},
            {"id": "a-implies-c", "formula": a_to_c, "rule": "implication_intro",
             "discharge": "case-a", "from": ["assume-a", "derive-c-a"]},
            {"id": "assume-b", "formula": atom_b, "rule": "assumption",
             "scope": "case-b", "from": []},
            {"id": "derive-c-b", "formula": atom_c, "rule": "modus_ponens",
             "from": ["bc", "assume-b"]},
            {"id": "b-implies-c", "formula": b_to_c, "rule": "implication_intro",
             "discharge": "case-b", "from": ["assume-b", "derive-c-b"]},
            {"id": "result", "formula": atom_c, "rule": "or_elim",
             "from": ["d", "b-implies-c", "a-implies-c"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)


    def test_predicate_nary_or_elimination_accepts_reversed_branch_order(self):
        atoms = [
            {"atom": {"predicate": "Member", "args": [name]}}
            for name in ("a", "b", "c")
        ]
        result = {"atom": {"predicate": "Ready", "args": ["d"]}}
        disjunction = {"or": atoms}
        implications = [{"implies": [atom, result]} for atom in atoms]
        expected = {
            "domain": ["a", "b", "c", "d"],
            "predicates": {"Member": ["a", "b", "c"], "Ready": ["d"]},
            "premises": [disjunction, *implications],
            "conclusion": result,
        }
        steps = [
            {"id": "cases", "formula": disjunction, "rule": "premise",
             "premise_index": 0, "from": []},
        ]
        for index, implication in enumerate(implications):
            steps.append({
                "id": f"premise-{index}", "formula": implication, "rule": "premise",
                "premise_index": index + 1, "from": [],
            })
        closed_branches = []
        for index, atom in enumerate(atoms):
            prefix = f"branch-{index}"
            steps.extend([
                {"id": f"assume-{prefix}", "formula": atom, "rule": "assumption",
                 "scope": prefix, "from": []},
                {"id": f"derive-{prefix}", "formula": result, "rule": "modus_ponens",
                 "from": [f"premise-{index}", f"assume-{prefix}"]},
                {"id": f"close-{prefix}", "formula": implications[index],
                 "rule": "implication_intro", "discharge": prefix,
                 "from": [f"assume-{prefix}", f"derive-{prefix}"]},
            ])
            closed_branches.append(f"close-{prefix}")
        steps.append({
            "id": "merge-three-cases", "formula": result, "rule": "or_elim",
            "from": ["cases", *reversed(closed_branches)],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_predicate_four_way_or_elimination_accepts_permuted_branch_order(self):
        atoms = [
            {"atom": {"predicate": "Choice", "args": [name]}}
            for name in ("a", "b", "c", "d")
        ]
        result = {"atom": {"predicate": "Accepted", "args": ["z"]}}
        disjunction = {"or": atoms}
        implications = [{"implies": [atom, result]} for atom in atoms]
        expected = {
            "domain": ["a", "b", "c", "d", "z"],
            "predicates": {"Choice": ["a", "b", "c", "d"], "Accepted": ["z"]},
            "premises": [disjunction, *implications],
            "conclusion": result,
        }
        steps = [
            {"id": "four-cases", "formula": disjunction, "rule": "premise",
             "premise_index": 0, "from": []},
        ]
        for index, implication in enumerate(implications):
            steps.append({
                "id": f"four-premise-{index}", "formula": implication,
                "rule": "premise", "premise_index": index + 1, "from": [],
            })
        branch_ids = []
        for index, atom in enumerate(atoms):
            scope = f"four-branch-{index}"
            assumption_id = f"four-assume-{index}"
            result_id = f"four-derive-{index}"
            close_id = f"four-close-{index}"
            steps.extend([
                {"id": assumption_id, "formula": atom, "rule": "assumption",
                 "scope": scope, "from": []},
                {"id": result_id, "formula": result, "rule": "modus_ponens",
                 "from": [f"four-premise-{index}", assumption_id]},
                {"id": close_id, "formula": implications[index],
                 "rule": "implication_intro", "discharge": scope,
                 "from": [assumption_id, result_id]},
            ])
            branch_ids.append(close_id)
        permutation = [branch_ids[2], branch_ids[0], branch_ids[3], branch_ids[1]]
        steps.append({
            "id": "merge-four-cases", "formula": result, "rule": "or_elim",
            "from": ["four-cases", *permutation],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_predicate_or_elimination_accepts_branches_with_nested_scopes(self):
        atoms = [
            {"atom": {"predicate": "Option", "args": [name]}}
            for name in ("a", "b")
        ]
        target_atom = {"atom": {"predicate": "Valid", "args": ["z"]}}
        not_target = {"not": target_atom}
        result = not_target
        disjunction = {"or": atoms}
        expected = {
            "domain": ["a", "b", "z"],
            "predicates": {"Option": ["a", "b"], "Valid": ["z"]},
            "premises": [disjunction, not_target],
            "conclusion": result,
        }
        steps = [
            {"id": "nested-cases", "formula": disjunction, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "not-valid", "formula": not_target, "rule": "premise",
             "premise_index": 1, "from": []},
        ]
        branch_ids = []
        for index, atom in enumerate(atoms):
            outer_scope = f"outer-{index}"
            inner_scope = f"inner-{index}"
            outer_assumption = f"assume-option-{index}"
            inner_assumption = f"assume-valid-{index}"
            contradiction = f"contradiction-{index}"
            inner_close = f"close-inner-{index}"
            outer_close = f"close-outer-{index}"
            steps.extend([
                {"id": outer_assumption, "formula": atom, "rule": "assumption",
                 "scope": outer_scope, "from": []},
                {"id": inner_assumption, "formula": target_atom, "rule": "assumption",
                 "scope": inner_scope, "from": []},
                {"id": contradiction, "formula": {"false": True}, "rule": "contradiction",
                 "from": ["not-valid", inner_assumption]},
                {"id": inner_close, "formula": result, "rule": "not_intro",
                 "discharge": inner_scope, "from": [contradiction]},
                {"id": outer_close, "formula": {"implies": [atom, result]},
                 "rule": "implication_intro", "discharge": outer_scope,
                 "from": [outer_assumption, inner_close]},
            ])
            branch_ids.append(outer_close)
        steps.append({
            "id": "merge-nested-cases", "formula": result, "rule": "or_elim",
            "from": ["nested-cases", *reversed(branch_ids)],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_predicate_nary_or_elimination_accepts_nested_scopes_and_permuted_branches(self):
        atoms = [
            {"atom": {"predicate": "Option", "args": [name]}}
            for name in ("a", "b", "c")
        ]
        target = {"atom": {"predicate": "Valid", "args": ["z"]}}
        not_target = {"not": target}
        disjunction = {"or": atoms}
        expected = {
            "domain": ["a", "b", "c", "z"],
            "predicates": {"Option": ["a", "b", "c"], "Valid": ["z"]},
            "premises": [disjunction, not_target],
            "conclusion": not_target,
        }
        steps = [
            {"id": "nested-three-cases", "formula": disjunction, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "nested-three-not-valid", "formula": not_target, "rule": "premise",
             "premise_index": 1, "from": []},
        ]
        branch_ids = []
        for index, atom in enumerate(atoms):
            outer_scope = f"three-outer-{index}"
            inner_scope = f"three-inner-{index}"
            outer_assumption = f"three-assume-option-{index}"
            inner_assumption = f"three-assume-valid-{index}"
            contradiction = f"three-contradiction-{index}"
            inner_close = f"three-close-inner-{index}"
            outer_close = f"three-close-outer-{index}"
            steps.extend([
                {"id": outer_assumption, "formula": atom, "rule": "assumption",
                 "scope": outer_scope, "from": []},
                {"id": inner_assumption, "formula": target, "rule": "assumption",
                 "scope": inner_scope, "from": []},
                {"id": contradiction, "formula": {"false": True}, "rule": "contradiction",
                 "from": ["nested-three-not-valid", inner_assumption]},
                {"id": inner_close, "formula": not_target, "rule": "not_intro",
                 "discharge": inner_scope, "from": [contradiction]},
                {"id": outer_close, "formula": {"implies": [atom, not_target]},
                 "rule": "implication_intro", "discharge": outer_scope,
                 "from": [outer_assumption, inner_close]},
            ])
            branch_ids.append(outer_close)
        steps.append({
            "id": "merge-three-nested-cases", "formula": not_target, "rule": "or_elim",
            "from": ["nested-three-cases", branch_ids[2], branch_ids[0], branch_ids[1]],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_predicate_nary_or_elimination_rejects_incomplete_or_invalid_branches(self):
        atoms = [
            {"atom": {"predicate": "Member", "args": [name]}}
            for name in ("a", "b", "c")
        ]
        result = {"atom": {"predicate": "Ready", "args": ["d"]}}
        disjunction = {"or": atoms}
        implications = [{"implies": [atom, result]} for atom in atoms]
        expected = {
            "domain": ["a", "b", "c", "d"],
            "predicates": {"Member": ["a", "b", "c"], "Ready": ["d"]},
            "premises": [disjunction, *implications],
            "conclusion": result,
        }
        steps = [
            {"id": "cases", "formula": disjunction, "rule": "premise",
             "premise_index": 0, "from": []},
        ]
        for index, implication in enumerate(implications):
            steps.append({
                "id": f"premise-{index}", "formula": implication, "rule": "premise",
                "premise_index": index + 1, "from": [],
            })
        closed_branches = []
        for index, atom in enumerate(atoms):
            prefix = f"branch-{index}"
            steps.extend([
                {"id": f"assume-{prefix}", "formula": atom, "rule": "assumption",
                 "scope": prefix, "from": []},
                {"id": f"derive-{prefix}", "formula": result, "rule": "modus_ponens",
                 "from": [f"premise-{index}", f"assume-{prefix}"]},
                {"id": f"close-{prefix}", "formula": implications[index],
                 "rule": "implication_intro", "discharge": prefix,
                 "from": [f"assume-{prefix}", f"derive-{prefix}"]},
            ])
            closed_branches.append(f"close-{prefix}")

        invalid_proofs = []
        duplicate_branch = json.loads(json.dumps(steps))
        duplicate_branch.append({
            "id": "merge-duplicate", "formula": result, "rule": "or_elim",
            "from": ["cases", closed_branches[0], closed_branches[0], closed_branches[2]],
        })
        invalid_proofs.append(duplicate_branch)

        missing_branch = json.loads(json.dumps(steps))
        missing_branch.append({
            "id": "merge-missing", "formula": result, "rule": "or_elim",
            "from": ["cases", closed_branches[0], closed_branches[1]],
        })
        invalid_proofs.append(missing_branch)

        wrong_consequent = json.loads(json.dumps(steps))
        wrong_result = {"atom": {"predicate": "Ready", "args": ["c"]}}
        wrong_consequent[-1]["formula"] = {
            "implies": [atoms[2], wrong_result]
        }
        wrong_consequent.append({
            "id": "merge-wrong-consequent", "formula": result, "rule": "or_elim",
            "from": ["cases", *reversed(closed_branches)],
        })
        invalid_proofs.append(wrong_consequent)

        cross_branch_leak = json.loads(json.dumps(steps))
        leaked_step = next(
            item for item in cross_branch_leak if item["id"] == "derive-branch-1"
        )
        leaked_step["from"] = ["premise-1", "assume-branch-0"]
        cross_branch_leak.append({
            "id": "merge-cross-branch-leak", "formula": result, "rule": "or_elim",
            "from": ["cases", *reversed(closed_branches)],
        })
        invalid_proofs.append(cross_branch_leak)

        for proof in invalid_proofs:
            passed, reason = _verify_predicate_proof(expected, {"steps": proof})
            self.assertFalse(passed, reason)

    def test_predicate_proof_supports_negation_and_contradiction_rules(self):
        atom_a = {"atom": {"predicate": "Human", "args": ["a"]}}
        atom_b = {"atom": {"predicate": "Human", "args": ["b"]}}
        not_a = {"not": atom_a}
        not_not_a = {"not": not_a}
        implication = {"implies": [atom_a, atom_b]}
        not_b = {"not": atom_b}
        cases = [
            ("predicate-double-negation-intro",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [atom_a], "conclusion": not_not_a},
             {"steps": [
                 {"id": "p", "formula": atom_a, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "nn", "formula": not_not_a, "rule": "double_negation_intro", "from": ["p"]},
             ]}, 1),
            ("predicate-double-negation-elim",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [not_not_a], "conclusion": atom_a},
             {"steps": [
                 {"id": "nn", "formula": not_not_a, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "p", "formula": atom_a, "rule": "double_negation_elim", "from": ["nn"]},
             ]}, 1),
            ("predicate-modus-tollens",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [implication, not_b], "conclusion": not_a},
             {"steps": [
                 {"id": "i", "formula": implication, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "nb", "formula": not_b, "rule": "premise", "premise_index": 1, "from": []},
                 {"id": "na", "formula": not_a, "rule": "modus_tollens", "from": ["i", "nb"]},
             ]}, 1),
            ("predicate-proof-by-contradiction",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [atom_a], "conclusion": atom_a},
             {"steps": [
                 {"id": "p", "formula": atom_a, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "assume-not-a", "formula": not_a, "rule": "assumption", "scope": "not-a", "from": []},
                 {"id": "false", "formula": {"false": True}, "rule": "contradiction", "from": ["p", "assume-not-a"]},
                 {"id": "result", "formula": atom_a, "rule": "proof_by_contradiction",
                  "discharge": "not-a", "from": ["false"]},
             ]}, 1),
            ("predicate-contradiction-wrong-pair",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [atom_a, atom_b], "conclusion": {"false": True}},
             {"steps": [
                 {"id": "a", "formula": atom_a, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "b", "formula": atom_b, "rule": "premise", "premise_index": 1, "from": []},
                 {"id": "false", "formula": {"false": True}, "rule": "contradiction", "from": ["a", "b"]},
             ]}, 0),
        ]
        for task_id, expected, proof, should_pass in cases:
            task = record(task_id, "predicate_proof", expected, json.dumps(proof))
            path = self.root / f"{task_id}.jsonl"
            path.write_text(json.dumps(task) + "\n", encoding="utf-8")
            pred = self.root / f"{task_id}-pred.jsonl"
            pred.write_text(json.dumps({"id": task_id, "output": json.dumps(proof)}) + "\n", encoding="utf-8")
            result = evaluate(path, predictions_path=pred)
            self.assertEqual(result["passed"], should_pass)
            self.assertEqual(result["failed"], 1 - should_pass)


    def test_predicate_proof_rejects_unsound_negation_and_scope_shortcuts(self):
        atom_a = {"atom": {"predicate": "Human", "args": ["a"]}}
        atom_b = {"atom": {"predicate": "Human", "args": ["b"]}}
        not_a = {"not": atom_a}
        not_b = {"not": atom_b}
        not_not_a = {"not": not_a}
        implication = {"implies": [atom_a, atom_b]}
        cases = [
            ("predicate-pbc-positive-assumption",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [atom_a], "conclusion": atom_a},
             {"steps": [
                 {"id": "assume-a", "formula": atom_a, "rule": "assumption", "scope": "a", "from": []},
                 {"id": "false", "formula": {"false": True}, "rule": "contradiction", "from": ["assume-a", "assume-a"]},
                 {"id": "result", "formula": atom_a, "rule": "proof_by_contradiction",
                  "discharge": "a", "from": ["false"]},
             ]}, 0),
            ("predicate-modus-tollens-wrong-negation",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [implication, not_a], "conclusion": not_b},
             {"steps": [
                 {"id": "i", "formula": implication, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "na", "formula": not_a, "rule": "premise", "premise_index": 1, "from": []},
                 {"id": "nb", "formula": not_b, "rule": "modus_tollens", "from": ["i", "na"]},
             ]}, 0),
            ("predicate-double-negation-mismatch",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [not_not_a], "conclusion": atom_b},
             {"steps": [
                 {"id": "nn", "formula": not_not_a, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "b", "formula": atom_b, "rule": "double_negation_elim", "from": ["nn"]},
             ]}, 0),
            ("predicate-false-constant-malformed",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [atom_a], "conclusion": {"false": False}},
             {"steps": [
                 {"id": "f", "formula": {"false": False}, "rule": "premise", "premise_index": 0, "from": []},
             ]}, 0),
        ]
        for task_id, expected, proof, should_pass in cases:
            task = record(task_id, "predicate_proof", expected, json.dumps(proof))
            path = self.root / f"{task_id}.jsonl"
            path.write_text(json.dumps(task) + "\n", encoding="utf-8")
            pred = self.root / f"{task_id}-pred.jsonl"
            pred.write_text(json.dumps({"id": task_id, "output": json.dumps(proof)}) + "\n", encoding="utf-8")
            result = evaluate(path, predictions_path=pred)
            self.assertEqual(result["passed"], should_pass)
            self.assertEqual(result["failed"], 1 - should_pass)


    def test_predicate_proof_supports_universal_intro_with_eigenvariable_checks(self):
        human_a = {"atom": {"predicate": "Human", "args": ["a"]}}
        human_b = {"atom": {"predicate": "Human", "args": ["b"]}}
        human_x = {"atom": {"predicate": "Human", "args": ["x"]}}
        human_y = {"atom": {"predicate": "Human", "args": ["y"]}}
        universal_x = {"forall": {"var": "x", "formula": human_x}}
        universal_y = {"forall": {"var": "y", "formula": human_y}}
        nested_universal = {"forall": {"var": "x", "formula": {
            "forall": {"var": "y", "formula": {
                "atom": {"predicate": "Human", "args": ["x"]}
            }}
        }}}
        nested_target = {"forall": {"var": "y", "formula": {
            "forall": {"var": "y", "formula": human_y}
        }}}
        cases = [
            ("forall-intro-valid",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [universal_x], "conclusion": universal_y},
             {"steps": [
                 {"id": "u", "formula": universal_x, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "i", "formula": human_a, "rule": "forall_elim", "individual": "a", "from": ["u"]},
                 {"id": "g", "formula": universal_y, "rule": "forall_intro",
                  "individual": "a", "variable": "y", "from": ["i"]},
             ]}, 1),
            ("forall-intro-eigen-used",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [human_a], "conclusion": universal_y},
             {"steps": [
                 {"id": "p", "formula": human_a, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "g", "formula": universal_y, "rule": "forall_intro",
                  "individual": "a", "variable": "y", "from": ["p"]},
             ]}, 0),
            ("forall-intro-eigen-in-open-assumption",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [], "conclusion": universal_y},
             {"steps": [
                 {"id": "assume", "formula": human_a, "rule": "assumption",
                  "scope": "open-branch", "from": []},
                 {"id": "g", "formula": universal_y, "rule": "forall_intro",
                  "individual": "a", "variable": "y", "from": ["assume"]},
             ]}, 0),
            ("forall-intro-eigen-in-unrelated-open-assumption",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [universal_x],
              "conclusion": {"forall": {"var": "y", "formula": human_b}}},
             {"steps": [
                 {"id": "u", "formula": universal_x, "rule": "premise",
                  "premise_index": 0, "from": []},
                 {"id": "assume", "formula": human_a, "rule": "assumption",
                  "scope": "open-branch", "from": []},
                 {"id": "inst", "formula": human_b, "rule": "forall_elim",
                  "individual": "b", "from": ["u"]},
                 {"id": "g", "formula": {"forall": {"var": "y", "formula": human_b}},
                  "rule": "forall_intro", "individual": "a", "variable": "y",
                  "from": ["inst"]},
             ]}, 0),
            ("forall-intro-capture",
             {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
              "premises": [nested_universal], "conclusion": nested_target},
             {"steps": [
                 {"id": "u", "formula": nested_universal, "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "i", "formula": {"forall": {"var": "y", "formula": human_a}},
                  "rule": "forall_elim", "individual": "a", "from": ["u"]},
                 {"id": "g", "formula": nested_target, "rule": "forall_intro",
                  "individual": "a", "variable": "y", "from": ["i"]},
             ]}, 0),
            ("forall-intro-free-variable-capture",
             {"domain": ["a", "b", "y"],
              "predicates": {"Q": ["y"]},
              "relations": {"R": [["a", "y"]]},
              "premises": [
                  {"atom": {"predicate": "Q", "args": ["y"]}},
                  {"forall": {"var": "x", "formula": {"implies": [
                      {"atom": {"predicate": "Q", "args": ["y"]}},
                      {"atom": {"predicate": "R", "args": ["x", "y"]}},
                  ]}}},
              ],
              "conclusion": {"forall": {"var": "y", "formula": {
                  "atom": {"predicate": "R", "args": ["y", "y"]}
              }}}},
             {"steps": [
                 {"id": "q", "formula": {"atom": {"predicate": "Q", "args": ["y"]}},
                  "rule": "premise", "premise_index": 0, "from": []},
                 {"id": "all", "formula": {"forall": {"var": "x", "formula": {"implies": [
                     {"atom": {"predicate": "Q", "args": ["y"]}},
                     {"atom": {"predicate": "R", "args": ["x", "y"]}},
                 ]}}}, "rule": "premise", "premise_index": 1, "from": []},
                 {"id": "inst", "formula": {"implies": [
                     {"atom": {"predicate": "Q", "args": ["y"]}},
                     {"atom": {"predicate": "R", "args": ["a", "y"]}},
                 ]}, "rule": "forall_elim", "individual": "a", "from": ["all"]},
                 {"id": "derived", "formula": {"atom": {"predicate": "R", "args": ["a", "y"]}},
                  "rule": "modus_ponens", "from": ["inst", "q"]},
                 {"id": "bad-generalization", "formula": {"forall": {"var": "y", "formula": {
                     "atom": {"predicate": "R", "args": ["y", "y"]}
                 }}}, "rule": "forall_intro", "individual": "a", "variable": "y",
                  "from": ["derived"]},
             ]}, 0),
        ]
        for task_id, expected, proof, should_pass in cases:
            task = record(task_id, "predicate_proof", expected, json.dumps(proof))
            path = self.root / f"{task_id}.jsonl"
            path.write_text(json.dumps(task) + "\n", encoding="utf-8")
            pred = self.root / f"{task_id}-pred.jsonl"
            pred.write_text(json.dumps({"id": task_id, "output": json.dumps(proof)}) + "\n", encoding="utf-8")
            result = evaluate(path, predictions_path=pred)
            self.assertEqual(result["passed"], should_pass)
            self.assertEqual(result["failed"], 1 - should_pass)


    def test_predicate_exists_elimination_accepts_reversed_reference_order(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        existential = {"exists": {"var": "x", "formula": {
            "atom": {"predicate": "Human", "args": ["x"]}
        }}}
        witness_atom = {"atom": {"predicate": "Human", "args": ["witness"]}}
        # The witness must be fresh: it is intentionally not in the domain
        # or any premise, matching the verifier's eigenconstant condition.
        expected = {
            "domain": ["a"], "predicates": {"Human": ["a"]},
            "premises": [existential], "conclusion": existential,
        }
        proof = {"steps": [
            {"id": "e", "formula": existential, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "wa", "formula": witness_atom, "rule": "exists_assumption",
             "witness": "witness", "scope": "witness-scope", "from": ["e"]},
            {"id": "branch", "formula": existential, "rule": "exists_intro",
             "individual": "witness", "from": ["wa"]},
            {"id": "out", "formula": existential, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["branch", "e"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, f"reversed existential/branch references: {reason}")


    def test_predicate_proof_supports_scoped_existential_elimination(self):
        existential = {"exists": {"var": "x", "formula": {
            "atom": {"predicate": "Human", "args": ["x"]}
        }}}
        witness_atom = {"atom": {"predicate": "Human", "args": ["witness"]}}
        valid_proof = {"steps": [
            {"id": "e", "formula": existential, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "wa", "formula": witness_atom, "rule": "exists_assumption",
             "witness": "witness", "scope": "witness-scope", "from": ["e"]},
            {"id": "branch", "formula": existential, "rule": "exists_intro",
             "individual": "witness", "from": ["wa"]},
            {"id": "out", "formula": existential, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["e", "branch"]},
        ]}
        nested_proof = {"steps": [
            {"id": "e", "formula": existential, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "outer-wa", "formula": {"atom": {"predicate": "Human", "args": ["outer_witness"]}},
             "rule": "exists_assumption", "witness": "outer_witness", "scope": "outer", "from": ["e"]},
            {"id": "inner-wa", "formula": {"atom": {"predicate": "Human", "args": ["inner_witness"]}},
             "rule": "exists_assumption", "witness": "inner_witness", "scope": "inner", "from": ["e"]},
            {"id": "inner-branch", "formula": existential, "rule": "exists_intro",
             "individual": "inner_witness", "from": ["inner-wa"]},
            {"id": "inner-out", "formula": existential, "rule": "exists_elim",
             "discharge": "inner", "from": ["e", "inner-branch"]},
            {"id": "outer-out", "formula": existential, "rule": "exists_elim",
             "discharge": "outer", "from": ["e", "inner-out"]},
        ]}
        generalize_witness = {"steps": [
            {"id": "e", "formula": existential, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "wa", "formula": witness_atom, "rule": "exists_assumption",
             "witness": "witness", "scope": "witness-scope", "from": ["e"]},
            {"id": "g", "formula": {"forall": {"var": "y", "formula": {
                "atom": {"predicate": "Human", "args": ["y"]}
            }}}, "rule": "forall_intro", "individual": "witness", "variable": "y", "from": ["wa"]},
        ]}
        invalid_discharge = json.loads(json.dumps(valid_proof))
        invalid_discharge["steps"][-1]["discharge"] = "wrong-scope"
        leaked_witness = json.loads(json.dumps(valid_proof))
        leaked_witness["steps"].append({
            "id": "leak", "formula": witness_atom, "rule": "exists_intro",
            "individual": "witness", "from": ["wa"],
        })
        outer_premise = {"domain": ["a", "b"], "predicates": {"Human": ["a", "b"]},
                         "premises": [existential], "conclusion": existential}
        cases = [
            ("exists-elim-valid", outer_premise, valid_proof, 1),
            ("exists-elim-nested", outer_premise, nested_proof, 1),
            ("exists-elim-forall-witness", outer_premise, generalize_witness, 0),
            ("exists-elim-wrong-discharge", outer_premise, invalid_discharge, 0),
            ("exists-elim-witness-leak", outer_premise, leaked_witness, 0),
        ]
        for task_id, expected, proof, should_pass in cases:
            task = record(task_id, "predicate_proof", expected, json.dumps(proof))
            path = self.root / f"{task_id}.jsonl"
            path.write_text(json.dumps(task) + "\n", encoding="utf-8")
            pred = self.root / f"{task_id}-pred.jsonl"
            pred.write_text(json.dumps({"id": task_id, "output": json.dumps(proof)}) + "\n", encoding="utf-8")
            result = evaluate(path, predictions_path=pred)
            self.assertEqual(result["passed"], should_pass)
            self.assertEqual(result["failed"], 1 - should_pass)


    def test_predicate_proof_supports_only_declared_relation_laws(self):
        def atom(left, right):
            return {"atom": {"predicate": "R", "args": [left, right]}}

        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {},
            "relations": {"R": [[left, right] for left in ["a", "b", "c"]
                                  for right in ["a", "b", "c"]]},
            "relation_properties": {"R": ["reflexive", "symmetric", "transitive"]},
            "premises": [atom("a", "b"), atom("b", "c")],
            "conclusion": atom("a", "c"),
        }
        valid = {"steps": [
            {"id": "ab", "formula": atom("a", "b"), "rule": "premise", "premise_index": 0, "from": []},
            {"id": "bc", "formula": atom("b", "c"), "rule": "premise", "premise_index": 1, "from": []},
            {"id": "aa", "formula": atom("a", "a"), "rule": "relation_reflexivity",
             "relation": "R", "individual": "a", "from": []},
            {"id": "ba", "formula": atom("b", "a"), "rule": "relation_symmetry",
             "relation": "R", "from": ["ab"]},
            {"id": "ac", "formula": atom("a", "c"), "rule": "relation_transitivity",
             "relation": "R", "from": ["ab", "bc"]},
        ]}
        reversed_premise_order = json.loads(json.dumps(valid))
        reversed_premise_order["steps"][-1]["from"] = ["bc", "ab"]
        disconnected_expected = {
            **expected,
            "domain": ["a", "b", "c", "d"],
            "relations": {"R": [[left, right] for left in ["a", "b", "c", "d"]
                                  for right in ["a", "b", "c", "d"]]},
            "premises": [atom("a", "b"), atom("c", "d")],
            "conclusion": atom("a", "d"),
        }
        disconnected_proof = {"steps": [
            {"id": "ab", "formula": atom("a", "b"), "rule": "premise", "premise_index": 0, "from": []},
            {"id": "cd", "formula": atom("c", "d"), "rule": "premise", "premise_index": 1, "from": []},
            {"id": "ad", "formula": atom("a", "d"), "rule": "relation_transitivity",
             "relation": "R", "from": ["cd", "ab"]},
        ]}
        cases = [
            ("relation-laws-valid", expected, valid, 1),
            ("relation-laws-reversed-premises", expected, reversed_premise_order, 1),
            ("relation-laws-disconnected-premises", disconnected_expected, disconnected_proof, 0),
            ("relation-laws-undeclared", {**expected, "relation_properties": {}}, valid, 0),
            ("relation-laws-invalid-extension",
             {**expected, "relations": {"R": [["a", "b"], ["b", "c"]]}}, valid, 0),
        ]
        for task_id, spec, proof, should_pass in cases:
            task = record(task_id, "predicate_proof", spec, json.dumps(proof))
            path = self.root / f"{task_id}.jsonl"
            path.write_text(json.dumps(task) + "\n", encoding="utf-8")
            pred = self.root / f"{task_id}-pred.jsonl"
            pred.write_text(json.dumps({"id": task_id, "output": json.dumps(proof)}) + "\n", encoding="utf-8")
            result = evaluate(path, predictions_path=pred)
            self.assertEqual(result["passed"], should_pass)
            self.assertEqual(result["failed"], 1 - should_pass)

    def test_empty_relation_uses_explicit_arity_for_properties_and_atoms(self):
        def atom(*terms):
            return {"atom": {"predicate": "R", "args": list(terms)}}

        expected = {
            "domain": ["a", "b"],
            "predicates": {},
            "relations": {"R": []},
            "relation_arities": {"R": 2},
            "relation_properties": {"R": ["symmetric", "transitive"]},
            "premises": [atom("a", "b")],
            "conclusion": atom("b", "a"),
        }
        valid = {"steps": [
            {"id": "p", "formula": atom("a", "b"), "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "s", "formula": atom("b", "a"), "rule": "relation_symmetry",
             "relation": "R", "from": ["p"]},
        ]}
        semantic_spec = {
            **expected,
            "premises": [{"equals": ["a", "a"]}],
            "conclusion": atom("a", "b"),
        }
        self.assertFalse(_predicate_entails(semantic_spec))
        bad_arity_spec = {
            **semantic_spec,
            "conclusion": atom("a", "b", "a"),
        }
        with self.assertRaisesRegex(ValueError, "arity"):
            _predicate_entails(bad_arity_spec)

        passed, reason = _verify_predicate_proof(expected, valid)
        self.assertTrue(passed, reason)

        invalid = json.loads(json.dumps(valid))
        invalid["steps"][0]["formula"] = atom("a", "b", "a")
        passed, _ = _verify_predicate_proof(expected, invalid)
        self.assertFalse(passed)


    def test_explicit_relation_inverse_composition_and_inclusion_rules(self):
        def atom(name, *terms):
            return {"atom": {"predicate": name, "args": list(terms)}}

        expected = {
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
            "premises": [atom("R", "a", "b"), atom("R", "b", "c")],
            "conclusion": atom("T", "a", "c"),
        }
        self.assertTrue(_predicate_entails(expected))

        inverse_proof = {"steps": [
            {"id": "p", "formula": atom("R", "a", "b"), "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "i", "formula": atom("R_inv", "b", "a"), "rule": "relation_inverse",
             "relation": "R", "inverse": "R_inv", "from": ["p"]},
        ]}
        inverse_expected = {**expected, "conclusion": atom("R_inv", "b", "a")}
        passed, reason = _verify_predicate_proof(inverse_expected, inverse_proof)
        self.assertTrue(passed, reason)

        composition_proof = {"steps": [
            {"id": "p1", "formula": atom("R", "a", "b"), "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "p2", "formula": atom("R", "b", "c"), "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "c", "formula": atom("T", "a", "c"), "rule": "relation_composition",
             "relation": "T", "left_relation": "R", "right_relation": "R",
             "from": ["p1", "p2"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, composition_proof)
        self.assertTrue(passed, reason)

        reversed_composition = json.loads(json.dumps(composition_proof))
        reversed_composition["steps"][-1]["from"] = ["p2", "p1"]
        passed, reason = _verify_predicate_proof(expected, reversed_composition)
        self.assertTrue(passed, reason)

        # Reject a composition that names the right rule but derives the
        # wrong endpoints, result relation, or disconnected chain.
        wrong_endpoints = json.loads(json.dumps(composition_proof))
        wrong_endpoints["steps"][-1]["formula"] = atom("T", "a", "b")
        passed, _ = _verify_predicate_proof(expected, wrong_endpoints)
        self.assertFalse(passed)

        wrong_result = json.loads(json.dumps(composition_proof))
        wrong_result["steps"][-1]["relation"] = "U"
        wrong_result["steps"][-1]["formula"] = atom("U", "a", "c")
        passed, _ = _verify_predicate_proof(expected, wrong_result)
        self.assertFalse(passed)

        disconnected = json.loads(json.dumps(composition_proof))
        disconnected["steps"][-1]["from"] = ["p1", "p1"]
        passed, _ = _verify_predicate_proof(expected, disconnected)
        self.assertFalse(passed)

        # A declaration with distinct relation roles must still reject a
        # reference pair that does not match those roles.
        distinct_expected = {
            **expected,
            "relations": {
                "R": [["a", "b"]], "R_inv": [["b", "a"]],
                "T": [["a", "c"]], "U": [["a", "c"], ["b", "a"]],
                "S": [["b", "c"]],
            },
            "relation_arities": {"R": 2, "R_inv": 2, "T": 2, "U": 2, "S": 2},
            "relation_compositions": [{"result": "T", "left": "R", "right": "S"}],
            "premises": [atom("R", "a", "b"), atom("S", "b", "c")],
        }
        wrong_roles = {"steps": [
            {"id": "p1", "formula": atom("S", "b", "c"), "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "p2", "formula": atom("R", "a", "b"), "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "bad", "formula": atom("T", "a", "c"), "rule": "relation_composition",
             "relation": "T", "left_relation": "S", "right_relation": "R",
             "from": ["p1", "p2"]},
        ]}
        passed, reason = _verify_predicate_proof(distinct_expected, wrong_roles)
        self.assertFalse(passed)

        inclusion_proof = {"steps": [
            {"id": "p", "formula": atom("T", "a", "c"), "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "s", "formula": atom("U", "a", "c"), "rule": "relation_inclusion",
             "subrelation": "T", "superrelation": "U", "from": ["p"]},
        ]}
        inclusion_expected = {**expected, "premises": [atom("T", "a", "c")],
                              "conclusion": atom("U", "a", "c")}
        passed, reason = _verify_predicate_proof(inclusion_expected, inclusion_proof)
        self.assertTrue(passed, reason)

        bad_inverse = {**expected, "relations": {**expected["relations"],
                       "R_inv": [["a", "b"]]}}
        with self.assertRaisesRegex(ValueError, "inverse relation"):
            _predicate_entails(bad_inverse)
        bad_composition = {**expected, "relations": {**expected["relations"],
                           "T": [["a", "b"]]}}
        with self.assertRaisesRegex(ValueError, "composition"):
            _predicate_entails(bad_composition)
        bad_inclusion = {**expected, "relations": {**expected["relations"],
                         "U": [["b", "a"]]}}
        with self.assertRaisesRegex(ValueError, "subrelation"):
            _predicate_entails(bad_inclusion)
        bad_reference = {**expected, "relation_inverses": {"Missing": "R"}}
        with self.assertRaisesRegex(ValueError, "relation_inverses"):
            _predicate_entails(bad_reference)

        undeclared = {**inverse_expected, "relation_inverses": {}}
        passed, _ = _verify_predicate_proof(undeclared, inverse_proof)
        self.assertFalse(passed)

    def test_countermodel_preserves_declared_relation_operations(self):
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": []},
            "relations": {"R": [["a", "b"]], "R_inv": [["b", "a"]]},
            "relation_arities": {"R": 2, "R_inv": 2},
            "relation_inverses": {"R_inv": "R"},
            "premises": [{"equals": ["a", "a"]}],
            "conclusion": {"atom": {"predicate": "P", "args": ["a"]}},
        }
        candidate = {
            "entailed": False,
            "counterexample": {
                "domain": ["a", "b"],
                "predicates": {"P": []},
                "relations": {"R": [["a", "b"]], "R_inv": [["b", "a"]]},
            },
        }
        passed, reason = _compare("predicate_entailment", expected,
                                  json.dumps(candidate), 0.0)
        self.assertTrue(passed, reason)

        candidate["counterexample"]["relations"]["R_inv"] = [["a", "b"]]
        passed, reason = _compare("predicate_entailment", expected,
                                  json.dumps(candidate), 0.0)
        self.assertFalse(passed)
        self.assertIn("countermodel", reason)

    def test_nary_inverse_and_multistage_relation_composition(self):
        def atom(name, *terms):
            return {"atom": {"predicate": name, "args": list(terms)}}

        # Inverse relations reverse every argument, including ternary and 4-ary tuples.
        expected = {
            "domain": ["a", "b", "c", "d"],
            "predicates": {},
            "relations": {
                "R3": [["a", "b", "c"]],
                "R3_inv": [["c", "b", "a"]],
                "R4": [["a", "b", "c", "d"]],
                "R4_inv": [["d", "c", "b", "a"]],
                "Sym": [["a", "b"], ["b", "a"]],
            },
            "relation_arities": {"R3": 3, "R3_inv": 3, "R4": 4, "R4_inv": 4, "Sym": 2},
            "relation_inverses": {"R3_inv": "R3", "R4_inv": "R4", "Sym": "Sym"},
            "premises": [atom("R3", "a", "b", "c")],
            "conclusion": atom("R3_inv", "c", "b", "a"),
        }
        inverse_proof = {"steps": [
            {"id": "p3", "formula": atom("R3", "a", "b", "c"), "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "i3", "formula": atom("R3_inv", "c", "b", "a"), "rule": "relation_inverse",
             "relation": "R3", "inverse": "R3_inv", "from": ["p3"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, inverse_proof)
        self.assertTrue(passed, reason)

        four_expected = {**expected, "premises": [atom("R4", "a", "b", "c", "d")],
                         "conclusion": atom("R4_inv", "d", "c", "b", "a")}
        inverse4_proof = {"steps": [
            {"id": "p4", "formula": atom("R4", "a", "b", "c", "d"), "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "i4", "formula": atom("R4_inv", "d", "c", "b", "a"), "rule": "relation_inverse",
             "relation": "R4", "inverse": "R4_inv", "from": ["p4"]},
        ]}
        passed, reason = _verify_predicate_proof(four_expected, inverse4_proof)
        self.assertTrue(passed, reason)

        # Two explicitly declared compositions can be chained without implicit assumptions.
        chain = {
            "domain": ["a", "b", "c", "d"],
            "predicates": {},
            "relations": {
                "R": [["a", "b"]], "S": [["b", "c"]], "T": [["a", "c"]],
                "U": [["c", "d"]], "V": [["a", "d"]],
            },
            "relation_arities": {"R": 2, "S": 2, "T": 2, "U": 2, "V": 2},
            "relation_compositions": [
                {"result": "T", "left": "R", "right": "S"},
                {"result": "V", "left": "T", "right": "U"},
            ],
            "premises": [atom("R", "a", "b"), atom("S", "b", "c"), atom("U", "c", "d")],
            "conclusion": atom("V", "a", "d"),
        }
        chain_proof = {"steps": [
            {"id": "r", "formula": atom("R", "a", "b"), "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "s", "formula": atom("S", "b", "c"), "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "u", "formula": atom("U", "c", "d"), "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "t", "formula": atom("T", "a", "c"), "rule": "relation_composition",
             "relation": "T", "left_relation": "R", "right_relation": "S", "from": ["r", "s"]},
            {"id": "v", "formula": atom("V", "a", "d"), "rule": "relation_composition",
             "relation": "V", "left_relation": "T", "right_relation": "U", "from": ["t", "u"]},
        ]}
        passed, reason = _verify_predicate_proof(chain, chain_proof)
        self.assertTrue(passed, reason)
        self.assertTrue(_predicate_entails(chain))

        bad_chain = {**chain, "relation_compositions": chain["relation_compositions"][:1]}
        passed, _ = _verify_predicate_proof(bad_chain, chain_proof)
        self.assertFalse(passed)


    def test_quantified_inverse_relation_proof(self):
        def atom(name, *terms):
            return {"atom": {"predicate": name, "args": list(terms)}}

        universal = {"forall": {"var": "x", "formula": atom("R", "x", "a")}}
        existential = {"exists": {"var": "y", "formula": atom("R_inv", "a", "y")}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {},
            "relations": {
                "R": [["a", "a"], ["b", "a"]],
                "R_inv": [["a", "a"], ["a", "b"]],
            },
            "relation_arities": {"R": 2, "R_inv": 2},
            "relation_inverses": {"R_inv": "R"},
            "premises": [universal],
            "conclusion": existential,
        }
        proof = {"steps": [
            {"id": "all-r", "formula": universal, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "r-ba", "formula": atom("R", "b", "a"), "rule": "forall_elim",
             "individual": "b", "from": ["all-r"]},
            {"id": "inv-ab", "formula": atom("R_inv", "a", "b"), "rule": "relation_inverse",
             "relation": "R", "inverse": "R_inv", "from": ["r-ba"]},
            {"id": "exists-inv", "formula": existential, "rule": "exists_intro",
             "individual": "b", "from": ["inv-ab"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

        unsound = {**proof, "steps": [*proof["steps"]]}
        unsound["steps"][2] = {
            **unsound["steps"][2], "formula": atom("R_inv", "b", "a")
        }
        passed, _ = _verify_predicate_proof(expected, unsound)
        self.assertFalse(passed)

    def test_relation_inclusion_then_scoped_equality_substitution(self):
        def atom(name, *terms):
            return {"atom": {"predicate": name, "args": list(terms)}}

        equality = {"equals": ["b", "c"]}
        target = atom("S", "a", "c")
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {},
            "relations": {"R": [["a", "b"]], "S": [["a", "b"], ["a", "c"]]},
            "relation_arities": {"R": 2, "S": 2},
            "relation_inclusions": [{"subrelation": "R", "superrelation": "S"}],
            "premises": [atom("R", "a", "b")],
            "conclusion": {"implies": [equality, target]},
        }
        proof = {"steps": [
            {"id": "r", "formula": atom("R", "a", "b"), "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "eq-assumption", "formula": equality, "rule": "assumption",
             "scope": "eq-scope", "from": []},
            {"id": "included", "formula": atom("S", "a", "b"), "rule": "relation_inclusion",
             "subrelation": "R", "superrelation": "S", "from": ["r"]},
            {"id": "substituted", "formula": target, "rule": "equality_elim",
             "from": ["eq-assumption", "included"]},
            {"id": "conditional", "formula": {"implies": [equality, target]},
             "rule": "implication_intro", "discharge": "eq-scope",
             "from": ["eq-assumption", "substituted"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

        undeclared = {**expected, "relation_inclusions": []}
        passed, _ = _verify_predicate_proof(undeclared, proof)
        self.assertFalse(passed)

    def test_nested_assumption_scopes_discharge_without_leaking_inner_lines(self):
        def atom(name):
            return {"atom": {"predicate": name, "args": ["a"]}}

        p, q = atom("P"), atom("Q")
        conjunction = {"and": [p, q]}
        inner_implication = {"implies": [q, conjunction]}
        conclusion = {"implies": [p, inner_implication]}
        expected = {
            "domain": ["a"], "predicates": {"P": ["a"], "Q": ["a"]},
            "premises": [p], "conclusion": conclusion,
        }
        proof = {"steps": [
            {"id": "premise-p", "formula": p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "assume-p", "formula": p, "rule": "assumption",
             "scope": "outer", "from": []},
            {"id": "assume-q", "formula": q, "rule": "assumption",
             "scope": "inner", "from": []},
            {"id": "both", "formula": conjunction, "rule": "and_intro",
             "from": ["assume-p", "assume-q"]},
            {"id": "close-inner", "formula": inner_implication,
             "rule": "implication_intro", "discharge": "inner",
             "from": ["assume-q", "both"]},
            {"id": "close-outer", "formula": conclusion,
             "rule": "implication_intro", "discharge": "outer",
             "from": ["assume-p", "close-inner"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

        leaked = {**proof, "steps": [*proof["steps"], {
            "id": "leaked-inner-line",
            "formula": {"not": {"not": q}},
            "rule": "double_negation_intro",
            "from": ["assume-q"],
        }]}
        passed, reason = _verify_predicate_proof(expected, leaked)
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)


    def test_existential_witness_scope_composes_relations_and_nests_assumptions(self):
        def atom(name, *terms):
            return {"atom": {"predicate": name, "args": list(terms)}}

        q = atom("Q", "a")
        existential = {"exists": {"var": "x", "formula": {"and": [
            atom("R", "a", "x"), atom("S", "x", "c")
        ]}}}
        target = {"implies": [q, {"and": [q, atom("T", "a", "c")]}]}
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {"Q": ["a"]},
            "relations": {
                "R": [["a", "b"]], "S": [["b", "c"]], "T": [["a", "c"]]
            },
            "relation_arities": {"R": 2, "S": 2, "T": 2},
            "relation_compositions": [{"result": "T", "left": "R", "right": "S"}],
            "premises": [existential],
            "conclusion": target,
        }
        witness_conjunction = {"and": [atom("R", "a", "w"), atom("S", "w", "c")]}
        combined = {"and": [q, atom("T", "a", "c")]}
        proof = {"steps": [
            {"id": "exists-premise", "formula": existential, "rule": "premise",             "premise_index": 0, "from": []},
            {"id": "witness-branch", "formula": witness_conjunction,
             "rule": "exists_assumption", "scope": "witness-scope",
             "witness": "w", "from": ["exists-premise"]},
            {"id": "r-w", "formula": atom("R", "a", "w"), "rule": "and_elim",
             "from": ["witness-branch"]},
            {"id": "s-w", "formula": atom("S", "w", "c"), "rule": "and_elim",
             "from": ["witness-branch"]},
            {"id": "t-ac", "formula": atom("T", "a", "c"),
             "rule": "relation_composition", "relation": "T",
             "left_relation": "R", "right_relation": "S", "from": ["r-w", "s-w"]},
            {"id": "assume-q", "formula": q, "rule": "assumption",
             "scope": "inner-q", "from": []},
            {"id": "q-and-t", "formula": combined, "rule": "and_intro",
             "from": ["assume-q", "t-ac"]},
            {"id": "conditional", "formula": target, "rule": "implication_intro",
             "discharge": "inner-q", "from": ["assume-q", "q-and-t"]},
            {"id": "close-exists", "formula": target, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["exists-premise", "conditional"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

        reversed_refs = json.loads(json.dumps(proof))
        reversed_refs["steps"][4]["from"] = ["s-w", "r-w"]
        passed, reason = _verify_predicate_proof(expected, reversed_refs)
        self.assertTrue(passed, reason)

        leaked = {**proof, "steps": [*proof["steps"][:-1], {
            "id": "leaked-result", "formula": atom("T", "a", "w"),
            "rule": "exists_elim", "discharge": "witness-scope",
            "from": ["exists-premise", "t-ac"],
        }]}
        passed, reason = _verify_predicate_proof(expected, leaked)
        self.assertFalse(passed)
        self.assertIn("invalid 'exists_elim'", reason)

    def test_existential_witness_cannot_be_reused_after_scope_closes(self):
        def atom(name, *terms):
            return {"atom": {"predicate": name, "args": list(terms)}}

        existential = {"exists": {"var": "x", "formula": atom("R", "a", "x")}}
        expected = {
            "domain": ["a", "b"], "predicates": {},
            "relations": {"R": [["a", "b"]]},
            "relation_arities": {"R": 2},
            "premises": [existential], "conclusion": existential,
        }
        proof = {"steps": [
            {"id": "exists-premise", "formula": existential, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "witness", "formula": atom("R", "a", "w"),
             "rule": "exists_assumption", "scope": "first",
             "witness": "w", "from": ["exists-premise"]},
            {"id": "repack", "formula": existential, "rule": "exists_intro",
             "individual": "w", "from": ["witness"]},
            {"id": "close", "formula": existential, "rule": "exists_elim",
             "discharge": "first", "from": ["exists-premise", "repack"]},
            {"id": "reuse", "formula": atom("R", "a", "w"),
             "rule": "exists_assumption", "scope": "second",
             "witness": "w", "from": ["exists-premise"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'exists_assumption'", reason)


    def test_existential_witness_name_may_match_a_shadowed_bound_variable(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        existential = {"exists": {"var": "x", "formula": {
            "atom": {"predicate": "Human", "args": ["x"]}
        }}}
        universally_bound_w = {"forall": {"var": "w", "formula": {
            "atom": {"predicate": "Human", "args": ["w"]}
        }}}
        witness_formula = {"atom": {"predicate": "Human", "args": ["w"]}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"Human": ["a", "b"]},
            "premises": [existential, universally_bound_w],
            "conclusion": universally_bound_w,
        }
        proof = {"steps": [
            {"id": "exists-premise", "formula": existential, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "universal-premise", "formula": universally_bound_w, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "witness", "formula": witness_formula, "rule": "exists_assumption",
             "witness": "w", "scope": "witness-scope", "from": ["exists-premise"]},
            {"id": "branch-premise", "formula": universally_bound_w, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "close", "formula": universally_bound_w, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["exists-premise", "branch-premise"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)


    def test_nested_existential_witnesses_support_equality_substitution_and_ordered_discharge(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        p = lambda term: {"atom": {"predicate": "P", "args": [term]}}
        q = lambda term: {"atom": {"predicate": "Q", "args": [term]}}
        exists_p = {"exists": {"var": "x", "formula": p("x")}}
        exists_q = {"exists": {"var": "y", "formula": q("y")}}
        universal_equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        expected = {
            "domain": ["a", "b"], "predicates": {"P": ["a", "b"], "Q": ["a", "b"]},
            "premises": [exists_p, exists_q, universal_equality],
            "conclusion": exists_p,
        }
        proof = {"steps": [
            {"id": "exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "exists-q", "formula": exists_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "all-equal", "formula": universal_equality, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "w1", "formula": p("w1"), "rule": "exists_assumption",
             "witness": "w1", "scope": "outer", "from": ["exists-p"]},
            {"id": "w2", "formula": q("w2"), "rule": "exists_assumption",
             "witness": "w2", "scope": "inner", "from": ["exists-q"]},
            {"id": "eq1", "formula": {"forall": {"var": "v", "formula": {
                "equals": ["w1", "v"]
            }}}, "rule": "forall_elim", "individual": "w1", "from": ["all-equal"]},
            {"id": "eq12", "formula": {"equals": ["w1", "w2"]},
             "rule": "forall_elim", "individual": "w2", "from": ["eq1"]},
            {"id": "substitute", "formula": p("w2"), "rule": "equality_elim",
             "from": ["eq12", "w1"]},
            {"id": "repack", "formula": exists_p, "rule": "exists_intro",
             "individual": "w2", "from": ["substitute"]},
            {"id": "close-inner", "formula": exists_p, "rule": "exists_elim",
             "discharge": "inner", "from": ["exists-q", "repack"]},
            {"id": "close-outer", "formula": exists_p, "rule": "exists_elim",
             "discharge": "outer", "from": ["exists-p", "close-inner"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

        wrong_order = {"steps": [*proof["steps"][:9], {
            "id": "close-outer-first", "formula": exists_p, "rule": "exists_elim",
            "discharge": "outer", "from": ["exists-p", "repack"],
        }]}
        passed, reason = _verify_predicate_proof(expected, wrong_order)
        self.assertFalse(passed)
        self.assertIn("invalid 'exists_elim'", reason)


    def test_forall_elim_alpha_renames_binder_colliding_with_existential_witness(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda predicate, *args: {"atom": {"predicate": predicate, "args": list(args)}}
        existential_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        universal_r = {"forall": {"var": "x", "formula": {
            "exists": {"var": "a", "formula": atom("R", "x", "a")}
        }}}
        witness_p = atom("P", "a")
        instantiated = {"exists": {"var": "_origin_alpha_0",
            "formula": atom("R", "a", "_origin_alpha_0")}}
        witness_independent = {"exists": {"var": "z", "formula": {
            "exists": {"var": "_origin_alpha_0", "formula": atom("R", "z", "_origin_alpha_0")}
        }}}
        expected = {
            "domain": ["A", "B"], "predicates": {"P": ["A"]},
            "relations": {"R": [["A", "A"], ["B", "B"]]},
            "premises": [existential_p, universal_r],
            "conclusion": witness_independent,
        }
        proof = {"steps": [
            {"id": "e", "formula": existential_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "u", "formula": universal_r, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "w", "formula": witness_p, "rule": "exists_assumption",
             "witness": "a", "scope": "witness-scope", "from": ["e"]},
            {"id": "i", "formula": instantiated, "rule": "forall_elim",
             "individual": "a", "from": ["u"]},
            {"id": "repack", "formula": witness_independent, "rule": "exists_intro",
             "individual": "a", "from": ["i"]},
            {"id": "out", "formula": witness_independent, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["e", "repack"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

        captured = {"exists": {"var": "a", "formula": atom("R", "a", "a")}}
        invalid = {"steps": [
            *proof["steps"][:3],
            {"id": "i", "formula": captured, "rule": "forall_elim",
             "individual": "a", "from": ["u"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, invalid)
        self.assertFalse(passed)
        self.assertIn("invalid 'forall_elim'", reason)


    def test_equality_substitution_preserves_finite_semantics_under_nested_shadowing(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_value, _predicate_replace_term,
        )

        cases = (
            {"forall": {"var": "z", "formula": {
                "exists": {"var": "y", "formula": {
                    "atom": {"predicate": "R", "args": ["A", "y"]}
                }}
            }}},
            {"forall": {"var": "y", "formula": {
                "exists": {"var": "y", "formula": {
                    "atom": {"predicate": "R", "args": ["A", "y"]}
                }}
            }}},
        )
        from examples.evaluate_architect_taskbench import _predicate_fresh_variable
        self.assertEqual(
            _predicate_fresh_variable({"atom": {"predicate": "R", "args": ["_origin_alpha_0"]}}),
            "_origin_alpha_1",
        )
        domain = ["A", "B"]
        for formula_index, formula in enumerate(cases):
            with self.subTest(formula=formula_index):
                substituted = _predicate_replace_term(formula, "A", "y")
                # The equality premise A=y is represented by evaluating both
                # formulas with free y assigned A. Enumerate every binary
                # relation extension over the two-element domain.
                for mask in range(16):
                    extension = [
                        [left, right]
                        for bit, (left, right) in enumerate(
                            (("A", "A"), ("A", "B"), ("B", "A"), ("B", "B"))
                        )
                        if mask & (1 << bit)
                    ]
                    relations = {"R": extension}
                    before = _predicate_formula_value(
                        formula, {}, domain, {"y": "A"}, relations, {"R": 2}
                    )
                    after = _predicate_formula_value(
                        substituted, {}, domain, {"y": "A"}, relations, {"R": 2}
                    )
                    self.assertEqual(
                        before, after,
                        f"substitution changed truth for formula {formula_index}, relation mask {mask}",
                    )


    def test_chained_equality_substitutions_preserve_semantics_in_both_orders(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_value, _predicate_replace_term,
        )

        # Both target names collide with nested binders. Each substitution
        # must alpha-rename its binder while leaving the other free term intact.
        formula = {"forall": {"var": "y", "formula": {
            "exists": {"var": "z", "formula": {
                "atom": {"predicate": "R", "args": ["A", "B"]}
            }}
        }}}
        forward = _predicate_replace_term(
            _predicate_replace_term(formula, "A", "y"), "B", "z"
        )
        reverse = _predicate_replace_term(
            _predicate_replace_term(formula, "B", "z"), "A", "y"
        )

        forward_outer = forward["forall"]["var"]
        forward_inner = forward["forall"]["formula"]["exists"]["var"]
        reverse_outer = reverse["forall"]["var"]
        reverse_inner = reverse["forall"]["formula"]["exists"]["var"]
        self.assertNotEqual(forward_outer, "y")
        self.assertNotEqual(forward_inner, "z")
        self.assertNotEqual(reverse_outer, "y")
        self.assertNotEqual(reverse_inner, "z")

        domain = ["A", "B"]
        environment = {"y": "A", "z": "B"}
        for mask in range(16):
            extension = [
                [left, right]
                for bit, (left, right) in enumerate(
                    (("A", "A"), ("A", "B"), ("B", "A"), ("B", "B"))
                )
                if mask & (1 << bit)
            ]
            relations = {"R": extension}
            before = _predicate_formula_value(
                formula, {}, domain, environment, relations, {"R": 2}
            )
            after_forward = _predicate_formula_value(
                forward, {}, domain, environment, relations, {"R": 2}
            )
            after_reverse = _predicate_formula_value(
                reverse, {}, domain, environment, relations, {"R": 2}
            )
            self.assertEqual(before, after_forward, f"forward order, relation mask {mask}")
            self.assertEqual(before, after_reverse, f"reverse order, relation mask {mask}")


    def test_overlapping_equality_substitution_chain_respects_shadowing(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_value, _predicate_replace_term,
        )

        # A→B followed by B→C overlaps: the inserted B is also the next
        # source term. Quantified B/C binders force capture avoidance midway.
        formula = {"forall": {"var": "B", "formula": {
            "exists": {"var": "C", "formula": {
                "atom": {"predicate": "R3", "args": ["A", "B", "C"]}
            }}
        }}}
        forward = _predicate_replace_term(
            _predicate_replace_term(formula, "A", "B"), "B", "C"
        )
        reverse = _predicate_replace_term(
            _predicate_replace_term(formula, "B", "C"), "A", "B"
        )

        self.assertNotEqual(forward["forall"]["var"], "B")
        self.assertNotEqual(
            forward["forall"]["formula"]["exists"]["var"], "C"
        )
        self.assertNotEqual(reverse["forall"]["var"], "B")

        domain = ["a", "b"]
        environment = {"A": "a", "B": "a", "C": "a"}
        tuples = [
            [first, second, third]
            for first in domain for second in domain for third in domain
        ]
        for mask in range(1 << len(tuples)):
            extension = [
                item for bit, item in enumerate(tuples) if mask & (1 << bit)
            ]
            relations = {"R3": extension}
            before = _predicate_formula_value(
                formula, {}, domain, environment, relations, {"R3": 3}
            )
            after_forward = _predicate_formula_value(
                forward, {}, domain, environment, relations, {"R3": 3}
            )
            after_reverse = _predicate_formula_value(
                reverse, {}, domain, environment, relations, {"R3": 3}
            )
            self.assertEqual(before, after_forward, f"forward chain, mask {mask}")
            self.assertEqual(before, after_reverse, f"reverse chain, mask {mask}")


    def test_three_stage_equality_substitution_chain_preserves_semantics(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_value, _predicate_replace_term,
        )

        # A→B→C→D: each inserted term becomes the next source. B and C
        # collide with nested binders; D remains free after the final step.
        formula = {"forall": {"var": "B", "formula": {
            "exists": {"var": "C", "formula": {
                "atom": {"predicate": "R3", "args": ["A", "B", "C"]}
            }}
        }}}
        forward = formula
        for source, target in (("A", "B"), ("B", "C"), ("C", "D")):
            forward = _predicate_replace_term(forward, source, target)

        reverse = formula
        for source, target in (("C", "D"), ("B", "C"), ("A", "B")):
            reverse = _predicate_replace_term(reverse, source, target)

        self.assertNotEqual(forward["forall"]["var"], "B")
        self.assertNotEqual(
            forward["forall"]["formula"]["exists"]["var"], "C"
        )
        self.assertNotEqual(reverse["forall"]["var"], "B")

        domain = ["a", "b"]
        environment = {"A": "a", "B": "a", "C": "a", "D": "a"}
        tuples = [
            [first, second, third]
            for first in domain for second in domain for third in domain
        ]
        for mask in range(1 << len(tuples)):
            extension = [
                item for bit, item in enumerate(tuples) if mask & (1 << bit)
            ]
            relations = {"R3": extension}
            before = _predicate_formula_value(
                formula, {}, domain, environment, relations, {"R3": 3}
            )
            after_forward = _predicate_formula_value(
                forward, {}, domain, environment, relations, {"R3": 3}
            )
            after_reverse = _predicate_formula_value(
                reverse, {}, domain, environment, relations, {"R3": 3}
            )
            self.assertEqual(before, after_forward, f"forward three-stage chain, mask {mask}")
            self.assertEqual(before, after_reverse, f"reverse three-stage chain, mask {mask}")



    def test_four_stage_equality_substitution_chain_preserves_semantics(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_value, _predicate_replace_term,
        )

        # A→B→C→D→E. Four nested binders collide successively with
        # replacement targets; each must be renamed without capturing the
        # newly introduced free term.
        formula = {"forall": {"var": "B", "formula": {
            "exists": {"var": "C", "formula": {
                "forall": {"var": "D", "formula": {
                    "exists": {"var": "E", "formula": {
                        "atom": {"predicate": "R4", "args": ["A", "B", "D", "E"]}
                    }}
                }}
            }}
        }}}

        def apply_chain(pairs):
            result = formula
            for source, target in pairs:
                result = _predicate_replace_term(result, source, target)
            return result

        forward = apply_chain((("A", "B"), ("B", "C"), ("C", "D"), ("D", "E")))
        reverse = apply_chain((("D", "E"), ("C", "D"), ("B", "C"), ("A", "B")))

        for transformed in (forward, reverse):
            node = transformed
            names = []
            for operator in ("forall", "exists", "forall", "exists"):
                self.assertIn(operator, node)
                names.append(node[operator]["var"])
                node = node[operator]["formula"]
            self.assertEqual(len(set(names)), 4)
            if transformed is forward:
                self.assertTrue(all(name.startswith("_origin_alpha_") for name in names))
                self.assertEqual(node["atom"]["args"][0], "E")
            else:
                # In reverse order B→C is correctly blocked by the outer
                # forall B binder; that binder is renamed only by A→B later.
                self.assertTrue(names[0].startswith("_origin_alpha_"))
                self.assertEqual(names[1:], ["C", "D", "E"])
                self.assertEqual(node["atom"]["args"][0], "B")

        domain = ["a", "b"]
        environment = {"A": "a", "B": "a", "E": "a"}
        tuples = [
            [first, second, third, fourth]
            for first in domain for second in domain
            for third in domain for fourth in domain
        ]
        # Sample 256 evenly spaced interpretations from the 65,536 possible
        # four-place relation extensions to keep CI bounded.
        for mask in range(0, 1 << len(tuples), 257):
            extension = [
                item for bit, item in enumerate(tuples) if mask & (1 << bit)
            ]
            relations = {"R4": extension}
            before = _predicate_formula_value(
                formula, {}, domain, environment, relations, {"R4": 4}
            )
            after_forward = _predicate_formula_value(
                forward, {}, domain, environment, relations, {"R4": 4}
            )
            after_reverse = _predicate_formula_value(
                reverse, {}, domain, environment, relations, {"R4": 4}
            )
            self.assertEqual(before, after_forward, f"forward four-stage chain, mask {mask}")
            self.assertEqual(before, after_reverse, f"reverse four-stage chain, mask {mask}")

    def test_four_nested_same_name_binders_preserve_shadowing_on_finite_models(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_value, _predicate_rename_bound_variable,
        )

        formula = {"forall": {"var": "x", "formula": {"and": [
            {"atom": {"predicate": "P", "args": ["x"]}},
            {"exists": {"var": "x", "formula": {"and": [
                {"atom": {"predicate": "Q", "args": ["x"]}},
                {"forall": {"var": "x", "formula": {"and": [
                    {"atom": {"predicate": "R", "args": ["x"]}},
                    {"exists": {"var": "x", "formula": {
                        "atom": {"predicate": "S", "args": ["x"]}
                    }}},
                ]}}},
            ]}}},
        ]}}}
        renamed = {"forall": {"var": "_outer_x", "formula":
            _predicate_rename_bound_variable(
                formula["forall"]["formula"], "x", "_outer_x"
            )
        }}

        body = renamed["forall"]["formula"]
        self.assertEqual(body["and"][0]["atom"]["args"], ["_outer_x"])
        self.assertEqual(body["and"][1]["exists"]["var"], "x")
        self.assertEqual(
            body["and"][1]["exists"]["formula"]["and"][1]["forall"]["var"], "x"
        )
        self.assertEqual(
            body["and"][1]["exists"]["formula"]["and"][1]["forall"]
            ["formula"]["and"][1]["exists"]["var"], "x"
        )

        domain = ["a", "b"]
        individuals = [("a",), ("b",)]
        for mask in range(1 << 8):
            predicates = {
                name: {
                    item[0] for bit, item in enumerate(individuals)
                    if mask & (1 << (bit + offset))
                }
                for name, offset in (("P", 0), ("Q", 2), ("R", 4))
            }
            # S is varied independently in the remaining two bits.
            predicates["S"] = {
                item[0] for bit, item in enumerate(individuals)
                if mask & (1 << (bit + 6))
            }
            self.assertEqual(
                _predicate_formula_value(formula, predicates, domain, {}, {}, {}),
                _predicate_formula_value(renamed, predicates, domain, {}, {}, {}),
                f"four-level shadowing changed truth for mask {mask}",
            )

    def test_generated_alpha_name_collision_with_later_substitution_target(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_value, _predicate_replace_term,
        )

        formula = {"forall": {"var": "y", "formula": {
            "exists": {"var": "z", "formula": {
                "atom": {"predicate": "R", "args": ["A", "B"]}
            }}
        }}}
        # A→y generates _origin_alpha_0 for the conflicting forall binder.
        first = _predicate_replace_term(formula, "A", "y")
        self.assertEqual(first["forall"]["var"], "_origin_alpha_0")

        # The next replacement targets that generated name. The generated
        # binder must be renamed again so B→_origin_alpha_0 stays free.
        transformed = _predicate_replace_term(first, "B", "_origin_alpha_0")
        self.assertEqual(transformed["forall"]["var"], "_origin_alpha_1")
        self.assertEqual(
            transformed["forall"]["formula"]["exists"]["formula"]["atom"]["args"],
            ["y", "_origin_alpha_0"],
        )

        domain = ["a", "b"]
        environment = {"A": "a", "B": "b", "y": "a", "_origin_alpha_0": "b"}
        pairs = [("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")]
        for mask in range(1 << len(pairs)):
            relations = {"R": {
                pair for bit, pair in enumerate(pairs) if mask & (1 << bit)
            }}
            before = _predicate_formula_value(
                formula, {}, domain, environment, relations, {"R": 2}
            )
            after = _predicate_formula_value(
                transformed, {}, domain, environment, relations, {"R": 2}
            )
            self.assertEqual(
                before, after,
                f"later target collided with generated alpha name, relation mask {mask}",
            )




    def test_alpha_renaming_reserves_outer_generated_names(self):
        # The outer binder's generated-looking name is reserved while choosing
        # a fresh name for the inner capture-avoiding rename.
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_value, _predicate_replace_term,
        )

        formula = {"forall": {"var": "_origin_alpha_0", "formula": {
            "forall": {"var": "y", "formula": {"and": [
                {"atom": {"predicate": "R", "args": ["A", "y"]}},
                {"atom": {"predicate": "S", "args": ["_origin_alpha_0", "A"]}},
            ]}}
        }}}
        transformed = _predicate_replace_term(formula, "A", "y")
        inner = transformed["forall"]["formula"]["forall"]
        self.assertEqual(transformed["forall"]["var"], "_origin_alpha_0")
        self.assertEqual(inner["var"], "_origin_alpha_1")
        self.assertEqual(inner["formula"]["and"][0]["atom"]["args"], ["y", "_origin_alpha_1"])
        self.assertEqual(
            inner["formula"]["and"][1]["atom"]["args"],
            ["_origin_alpha_0", "y"],
        )

        domain = ["a", "b"]
        pairs = [(a, b) for a in domain for b in domain]
        environment = {"A": "a", "y": "a"}
        for rmask in range(1 << len(pairs)):
            for smask in range(1 << len(pairs)):
                relations = {
                    "R": {pair for bit, pair in enumerate(pairs) if rmask & (1 << bit)},
                    "S": {pair for bit, pair in enumerate(pairs) if smask & (1 << bit)},
                }
                before = _predicate_formula_value(
                    formula, {}, domain, environment, relations, {"R": 2, "S": 2}
                )
                after = _predicate_formula_value(
                    transformed, {}, domain, environment, relations, {"R": 2, "S": 2}
                )
                self.assertEqual(
                    before, after,
                    f"outer reserved alpha name collision: R={rmask}, S={smask}",
                )

    def test_substitution_reaches_equality_and_all_connective_branches(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_value, _predicate_replace_term,
        )

        formula = {"forall": {"var": "y", "formula": {"and": [
            {"atom": {"predicate": "R", "args": ["A", "B"]}},
            {"equals": ["A", "B"]},
            {"not_equals": ["A", "y"]},
            {"not": {"or": [
                {"atom": {"predicate": "P", "args": ["A"]}},
                {"implies": [
                    {"atom": {"predicate": "Q", "args": ["B"]}},
                    {"equals": ["A", "A"]},
                ]},
            ]}},
        ]}}}
        transformed = _predicate_replace_term(formula, "A", "y")
        self.assertEqual(transformed["forall"]["var"], "_origin_alpha_0")
        body = transformed["forall"]["formula"]["and"]
        self.assertEqual(body[0]["atom"]["args"], ["y", "B"])
        self.assertEqual(body[1]["equals"], ["y", "B"])
        self.assertEqual(body[2]["not_equals"], ["y", "_origin_alpha_0"])
        self.assertEqual(body[3]["not"]["or"][0]["atom"]["args"], ["y"])
        self.assertEqual(
            body[3]["not"]["or"][1]["implies"][1]["equals"], ["y", "y"]
        )

        domain = ["a", "b"]
        individuals = [("a",), ("b",)]
        pairs = [(a, b) for a in domain for b in domain]
        # Enumerate all unary P/Q and binary R interpretations: 4*4*16 = 256.
        for pmask in range(4):
            for qmask in range(4):
                for rmask in range(16):
                    predicates = {
                        name: {
                            item[0] for bit, item in enumerate(individuals)
                            if mask & (1 << bit)
                        }
                        for name, mask in (("P", pmask), ("Q", qmask))
                    }
                    relations = {
                        "R": {pair for bit, pair in enumerate(pairs) if rmask & (1 << bit)}
                    }
                    environment = {"A": "a", "B": "b", "y": "a"}
                    before = _predicate_formula_value(
                        formula, predicates, domain, environment, relations, {"R": 2}
                    )
                    after = _predicate_formula_value(
                        transformed, predicates, domain, environment, relations, {"R": 2}
                    )
                    self.assertEqual(
                        before, after,
                        f"connective/equality substitution mismatch P={pmask}, Q={qmask}, R={rmask}",
                    )


    def test_quantifier_transformations_preserve_false_constant(self):
        false_formula = {"false": True}
        universal_false = {"forall": {"var": "x", "formula": false_formula}}
        existential_false = {"exists": {"var": "x", "formula": false_formula}}
        cases = [
            (
                "forall-elim-false",
                {"premises": [universal_false], "conclusion": false_formula},
                {"steps": [
                    {"id": "u", "formula": universal_false, "rule": "premise",
                     "premise_index": 0, "from": []},
                    {"id": "f", "formula": false_formula, "rule": "forall_elim",
                     "individual": "a", "from": ["u"]},
                ]},
            ),
            (
                "exists-intro-false",
                {"premises": [false_formula], "conclusion": existential_false},
                {"steps": [
                    {"id": "f", "formula": false_formula, "rule": "premise",
                     "premise_index": 0, "from": []},
                    {"id": "e", "formula": existential_false, "rule": "exists_intro",
                     "individual": "a", "from": ["f"]},
                ]},
            ),
            (
                "forall-intro-false",
                {"premises": [false_formula], "conclusion": universal_false},
                {"steps": [
                    {"id": "f", "formula": false_formula, "rule": "premise",
                     "premise_index": 0, "from": []},
                    {"id": "u", "formula": universal_false, "rule": "forall_intro",
                     "individual": "a", "variable": "x", "from": ["f"]},
                ]},
            ),
        ]
        for task_id, expected, proof in cases:
            expected = {
                **expected,
                "domain": ["a"],
                "predicates": {},
            }
            valid, reason = _verify_predicate_proof(expected, proof)
            self.assertTrue(valid, f"{task_id}: {reason}")


    def test_generalization_alpha_renames_repeated_target_binders_without_capture(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_value, _predicate_generalize,
        )

        # Both nested binders use the generalization target x. The outer
        # rename must stop at the inner shadowing binder; the recursive
        # generalization then renames that inner binder independently.
        formula = {"exists": {"var": "x", "formula": {
            "and": [
                {"atom": {"predicate": "R", "args": ["a", "x"]}},
                {"forall": {"var": "x", "formula": {
                    "and": [
                        {"atom": {"predicate": "S", "args": ["a", "x"]}},
                        {"atom": {"predicate": "T", "args": ["x", "a"]}},
                    ]
                }}},
            ]
        }}}
        generalized_body = _predicate_generalize(formula, "a", "x")
        generalized = {"forall": {"var": "x", "formula": generalized_body}}

        outer = generalized_body["exists"]["var"]
        inner = generalized_body["exists"]["formula"]["and"][1]["forall"]["var"]
        self.assertNotEqual(outer, "x")
        self.assertNotEqual(inner, "x")
        self.assertNotEqual(outer, inner)

        domain = ["A", "B"]
        pairs = [(left, right) for left in domain for right in domain]
        for rmask in range(16):
            for smask in range(16):
                for tmask in range(16):
                    relations = {
                        name: {
                            pair for bit, pair in enumerate(pairs) if mask & (1 << bit)
                        }
                        for name, mask in (("R", rmask), ("S", smask), ("T", tmask))
                    }
                    # The equality assignment a=x is the side condition for
                    # replacing the arbitrary eigen-individual by x.
                    before = _predicate_formula_value(
                        formula, {}, domain, {"a": "A", "x": "A"}, relations,
                        {"R": 2, "S": 2, "T": 2},
                    )
                    after = _predicate_formula_value(
                        generalized_body, {}, domain, {"x": "A"}, relations,
                        {"R": 2, "S": 2, "T": 2},
                    )
                    self.assertEqual(
                        before, after,
                        f"generalization alpha-renaming mismatch R={rmask}, S={smask}, T={tmask}",
                    )


    def test_forall_intro_rejects_capture_of_free_variable_from_equality_premise(self):
        def atom(name, *terms):
            return {"atom": {"predicate": name, "args": list(terms)}}

        equality = {"equals": ["a", "b"]}
        premise_atom = atom("P", "a")
        substituted_atom = atom("P", "b")
        existential = {"exists": {"var": "b", "formula": atom("P", "b")}}
        unsafe_universal = {"forall": {"var": "b", "formula": existential}}
        safe_universal = {"forall": {"var": "z", "formula": existential}}

        # Equality substitution introduces the free term b. exists_intro
        # binds b in the resulting existential, but b is still free in the
        # equality premise. forall_intro must not use b as its new binder.
        unsafe_expected = {
            "domain": ["a", "b", "c"],
            "predicates": {"P": ["a"]},
            "premises": [equality, premise_atom],
            "conclusion": unsafe_universal,
        }
        unsafe_proof = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "pa", "formula": premise_atom, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "pb", "formula": substituted_atom, "rule": "equality_elim",
             "from": ["eq", "pa"]},
            {"id": "ex", "formula": existential, "rule": "exists_intro",
             "individual": "b", "from": ["pb"]},
            {"id": "bad-all", "formula": unsafe_universal, "rule": "forall_intro",
             "individual": "c", "variable": "b", "from": ["ex"]},
        ]}
        passed, reason = _verify_predicate_proof(unsafe_expected, unsafe_proof)
        self.assertFalse(passed, "forall_intro captured b even though b is free in a premise")
        self.assertIn("forall_intro", reason)

        # Generalizing over an unrelated variable remains valid. This guards
        # against over-rejecting existential formulas whose own binder is b.
        safe_expected = {**unsafe_expected, "conclusion": safe_universal}
        safe_proof = {**unsafe_proof, "steps": [
            *unsafe_proof["steps"][:4],
            {"id": "safe-all", "formula": safe_universal, "rule": "forall_intro",
             "individual": "c", "variable": "z", "from": ["ex"]},
        ]}
        passed, reason = _verify_predicate_proof(safe_expected, safe_proof)
        self.assertTrue(passed, reason)



    def test_nested_existential_witness_allows_bound_name_in_outer_active_assumption(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        p = lambda term: {"atom": {"predicate": "P", "args": [term]}}
        r = lambda term: {"atom": {"predicate": "R", "args": [term]}}
        s = lambda term: {"atom": {"predicate": "S", "args": [term]}}
        existential = {"exists": {"var": "x", "formula": {"and": [p("x"), r("a")]}}}
        outer_assumption = {"forall": {"var": "w", "formula": s("w")}}
        witness_body = {"and": [p("w"), r("a")]}
        conclusion = {"implies": [outer_assumption, r("a")]}
        expected = {
            "domain": ["a"], "predicates": {"P": ["a"], "R": ["a"], "S": ["a"]},
            "premises": [existential], "conclusion": conclusion,
        }
        proof = {"steps": [
            {"id": "e", "formula": existential, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "outer-assumption", "formula": outer_assumption, "rule": "assumption",
             "scope": "outer-assumption-scope", "from": []},
            {"id": "witness", "formula": witness_body, "rule": "exists_assumption",
             "witness": "w", "scope": "witness-scope", "from": ["e"]},
            {"id": "extract-r", "formula": r("a"), "rule": "and_elim",
             "index": 1, "from": ["witness"]},
            {"id": "close-exists", "formula": r("a"), "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["e", "extract-r"]},
            {"id": "close-outer", "formula": conclusion, "rule": "implication_intro",
             "discharge": "outer-assumption-scope", "from": ["outer-assumption", "close-exists"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)



    def test_nested_existential_witness_cannot_reuse_active_outer_witness(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda name, term: {"atom": {"predicate": name, "args": [term]}}
        outer_exists = {"exists": {"var": "x", "formula": atom("P", "a")}}
        inner_exists = {"exists": {"var": "y", "formula": atom("Q", "a")}}
        expected = {
            "domain": ["a"], "predicates": {"P": ["a"], "Q": ["a"]},
            "premises": [outer_exists, inner_exists], "conclusion": atom("P", "a"),
        }
        proof = {"steps": [
            {"id": "outer-premise", "formula": outer_exists, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "outer-witness", "formula": atom("P", "a"),
             "rule": "exists_assumption", "scope": "outer", "witness": "w",
             "from": ["outer-premise"]},
            {"id": "inner-premise", "formula": inner_exists, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "inner-witness", "formula": atom("Q", "a"),
             "rule": "exists_assumption", "scope": "inner", "witness": "w",
             "from": ["inner-premise"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed, "nested existential scopes reused an active witness constant")
        self.assertIn("invalid 'exists_assumption' derivation", reason)



    def test_predicate_proof_enforces_scope_depth_and_step_limits(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        negated = {"not": atom}
        false_formula = {"false": True}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [atom],
            "conclusion": atom,
        }

        # Eight nested scopes are allowed. Discharge them from the inside
        # outward, using the premise and each active negated assumption.
        steps = [{
            "id": "premise",
            "formula": atom,
            "rule": "premise",
            "premise_index": 0,
            "from": [],
        }]
        for index in range(8):
            steps.append({
                "id": f"assumption-{index}",
                "formula": negated,
                "rule": "assumption",
                "scope": f"scope-{index}",
                "from": [],
            })
        for index in reversed(range(8)):
            steps.append({
                "id": f"contradiction-{index}",
                "formula": false_formula,
                "rule": "contradiction",
                "from": ["premise", f"assumption-{index}"],
            })
            steps.append({
                "id": f"discharge-{index}",
                "formula": atom,
                "rule": "proof_by_contradiction",
                "discharge": f"scope-{index}",
                "from": [f"contradiction-{index}"],
            })
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The ninth simultaneously open scope must be rejected.
        too_deep = [{
            "id": "premise",
            "formula": atom,
            "rule": "premise",
            "premise_index": 0,
            "from": [],
        }]
        for index in range(9):
            too_deep.append({
                "id": f"assumption-{index}",
                "formula": negated,
                "rule": "assumption",
                "scope": f"scope-{index}",
                "from": [],
            })
        passed, reason = _verify_predicate_proof(expected, {"steps": too_deep})
        self.assertFalse(passed, "predicate proof accepted nine nested scopes")
        self.assertIn("assumption", reason)

        # The documented 128-step boundary is inclusive; 129 is rejected.
        at_limit = {"steps": [
            {
                "id": f"premise-{index}",
                "formula": atom,
                "rule": "premise",
                "premise_index": 0,
                "from": [],
            }
            for index in range(128)
        ]}
        passed, reason = _verify_predicate_proof(expected, at_limit)
        self.assertTrue(passed, reason)

        over_limit = {"steps": at_limit["steps"] + [{
            "id": "premise-128",
            "formula": atom,
            "rule": "premise",
            "premise_index": 0,
            "from": [],
        }]}
        passed, reason = _verify_predicate_proof(expected, over_limit)
        self.assertFalse(passed, "predicate proof accepted 129 steps")
        self.assertIn("128-step limit", reason)



    def test_predicate_proof_supports_disjunction_elimination_from_scoped_branches(self):
        p = {"atom": {"predicate": "P", "args": ["a"]}}
        q = {"atom": {"predicate": "Q", "args": ["a"]}}
        result = {"atom": {"predicate": "R", "args": ["a"]}}
        disjunction = {"or": [p, q]}
        p_implies_r = {"implies": [p, result]}
        q_implies_r = {"implies": [q, result]}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"], "R": ["a"]},
            "premises": [disjunction, p_implies_r, q_implies_r],
            "conclusion": result,
        }
        proof = {"steps": [
            {"id": "premise-or", "formula": disjunction, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "premise-p-r", "formula": p_implies_r, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "premise-q-r", "formula": q_implies_r, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "assume-p", "formula": p, "rule": "assumption",
             "scope": "left", "from": []},
            {"id": "derive-r-left", "formula": result, "rule": "modus_ponens",
             "from": ["premise-p-r", "assume-p"]},
            {"id": "left-result", "formula": p_implies_r,
             "rule": "implication_intro", "discharge": "left",
             "from": ["assume-p", "derive-r-left"]},
            {"id": "assume-q", "formula": q, "rule": "assumption",
             "scope": "right", "from": []},
            {"id": "derive-r-right", "formula": result, "rule": "modus_ponens",
             "from": ["premise-q-r", "assume-q"]},
            {"id": "right-result", "formula": q_implies_r,
             "rule": "implication_intro", "discharge": "right",
             "from": ["assume-q", "derive-r-right"]},
            {"id": "or-result", "formula": result, "rule": "or_elim",
             "from": ["premise-or", "left-result", "right-result"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

        wrong = {"steps": [dict(step) for step in proof["steps"]]}
        wrong["steps"][-1]["formula"] = p
        passed, reason = _verify_predicate_proof(expected, wrong)
        self.assertFalse(passed, "disjunction elimination accepted a branch-only conclusion")


    def test_predicate_proof_combines_disjunction_elimination_with_existential_scope(self):
        witness_var = "x"
        p_w = {"atom": {"predicate": "P", "args": ["w"]}}
        q_w = {"atom": {"predicate": "Q", "args": ["w"]}}
        result = {"atom": {"predicate": "R", "args": ["a"]}}
        disjunction_w = {"or": [p_w, q_w]}
        existential = {"exists": {"var": witness_var, "formula": {
            "or": [
                {"atom": {"predicate": "P", "args": [witness_var]}},
                {"atom": {"predicate": "Q", "args": [witness_var]}},
            ]
        }}}
        p_implication = {"forall": {"var": "x", "formula": {"implies": [
            {"atom": {"predicate": "P", "args": ["x"]}}, result
        ]}}}
        q_implication = {"forall": {"var": "x", "formula": {"implies": [
            {"atom": {"predicate": "Q", "args": ["x"]}}, result
        ]}}}
        p_to_result = {"implies": [p_w, result]}
        q_to_result = {"implies": [q_w, result]}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": [], "R": ["a"]},
            "premises": [existential, p_implication, q_implication],
            "conclusion": result,
        }
        proof = {"steps": [
            {"id": "exists-premise", "formula": existential, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "p-universal", "formula": p_implication, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "q-universal", "formula": q_implication, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "open-witness", "formula": disjunction_w, "rule": "exists_assumption",
             "scope": "witness-scope", "witness": "w", "from": ["exists-premise"]},
            {"id": "p-instantiated", "formula": p_to_result, "rule": "forall_elim",
             "individual": "w", "from": ["p-universal"]},
            {"id": "q-instantiated", "formula": q_to_result, "rule": "forall_elim",
             "individual": "w", "from": ["q-universal"]},
            {"id": "assume-p", "formula": p_w, "rule": "assumption",
             "scope": "left-branch", "from": []},
            {"id": "derive-left", "formula": result, "rule": "modus_ponens",
             "from": ["p-instantiated", "assume-p"]},
            {"id": "left-implication", "formula": p_to_result,
             "rule": "implication_intro", "discharge": "left-branch",
             "from": ["assume-p", "derive-left"]},
            {"id": "assume-q", "formula": q_w, "rule": "assumption",
             "scope": "right-branch", "from": []},
            {"id": "derive-right", "formula": result, "rule": "modus_ponens",
             "from": ["q-instantiated", "assume-q"]},
            {"id": "right-implication", "formula": q_to_result,
             "rule": "implication_intro", "discharge": "right-branch",
             "from": ["assume-q", "derive-right"]},
            {"id": "case-result", "formula": result, "rule": "or_elim",
             "from": ["open-witness", "left-implication", "right-implication"]},
            {"id": "close-witness", "formula": result, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["exists-premise", "case-result"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

        leaking = {"steps": [dict(step) for step in proof["steps"]]}
        leaking["steps"][-1]["formula"] = {"atom": {"predicate": "R", "args": ["w"]}}
        passed, reason = _verify_predicate_proof(expected, leaking)
        self.assertFalse(passed, "existential elimination accepted a conclusion containing its witness")
        self.assertIn("invalid 'exists_elim' derivation", reason)


    def test_nested_existential_scopes_contain_disjunction_elimination_and_discharge_inner_first(self):
        atom = lambda predicate, term: {"atom": {"predicate": predicate, "args": [term]}}
        result = atom("R", "a")
        outer_exists = {"exists": {"var": "u", "formula": atom("T", "u")}}
        inner_exists = {"exists": {"var": "x", "formula": {
            "or": [atom("P", "x"), atom("Q", "x")]
        }}}
        p_implication = {"forall": {"var": "x", "formula": {"implies": [atom("P", "x"), result]}}}
        q_implication = {"forall": {"var": "x", "formula": {"implies": [atom("Q", "x"), result]}}}
        p_w, q_w = atom("P", "inner_w"), atom("Q", "inner_w")
        disjunction_w = {"or": [p_w, q_w]}
        p_to_r, q_to_r = {"implies": [p_w, result]}, {"implies": [q_w, result]}
        expected = {
            "domain": ["a"],
            "predicates": {"T": ["a"], "P": ["a"], "Q": [], "R": ["a"]},
            "premises": [outer_exists, inner_exists, p_implication, q_implication],
            "conclusion": result,
        }
        proof = {"steps": [
            {"id": "outer-premise", "formula": outer_exists, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "inner-premise", "formula": inner_exists, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "p-universal", "formula": p_implication, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "q-universal", "formula": q_implication, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "open-outer", "formula": atom("T", "outer_w"), "rule": "exists_assumption",
             "witness": "outer_w", "scope": "outer-scope", "from": ["outer-premise"]},
            {"id": "open-inner", "formula": disjunction_w, "rule": "exists_assumption",
             "witness": "inner_w", "scope": "inner-scope", "from": ["inner-premise"]},
            {"id": "p-instantiated", "formula": p_to_r, "rule": "forall_elim",
             "individual": "inner_w", "from": ["p-universal"]},
            {"id": "q-instantiated", "formula": q_to_r, "rule": "forall_elim",
             "individual": "inner_w", "from": ["q-universal"]},
            {"id": "assume-p", "formula": p_w, "rule": "assumption",
             "scope": "left-branch", "from": []},
            {"id": "derive-left", "formula": result, "rule": "modus_ponens",
             "from": ["p-instantiated", "assume-p"]},
            {"id": "left-implication", "formula": p_to_r, "rule": "implication_intro",
             "discharge": "left-branch", "from": ["assume-p", "derive-left"]},
            {"id": "assume-q", "formula": q_w, "rule": "assumption",
             "scope": "right-branch", "from": []},
            {"id": "derive-right", "formula": result, "rule": "modus_ponens",
             "from": ["q-instantiated", "assume-q"]},
            {"id": "right-implication", "formula": q_to_r, "rule": "implication_intro",
             "discharge": "right-branch", "from": ["assume-q", "derive-right"]},
            {"id": "case-result", "formula": result, "rule": "or_elim",
             "from": ["open-inner", "left-implication", "right-implication"]},
            {"id": "close-inner", "formula": result, "rule": "exists_elim",
             "discharge": "inner-scope", "from": ["inner-premise", "case-result"]},
            {"id": "close-outer", "formula": result, "rule": "exists_elim",
             "discharge": "outer-scope", "from": ["outer-premise", "close-inner"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

        wrong_order = {"steps": [*proof["steps"][:15], {
            "id": "close-outer-first", "formula": result, "rule": "exists_elim",
            "discharge": "outer-scope", "from": ["outer-premise", "case-result"],
        }]}
        passed, reason = _verify_predicate_proof(expected, wrong_order)
        self.assertFalse(passed, "outer existential scope closed while inner witness scope remained active")
        self.assertIn("invalid 'exists_elim' derivation", reason)

        inner_leak = {"steps": [dict(step) for step in proof["steps"]]}
        inner_leak["steps"][15]["formula"] = atom("R", "inner_w")
        passed, reason = _verify_predicate_proof(expected, inner_leak)
        self.assertFalse(passed, "inner witness leaked through existential elimination")
        self.assertIn("invalid 'exists_elim' derivation", reason)


    def test_nested_existential_equality_substitution_and_disjunction_share_witness_scopes(self):
        atom = lambda predicate, term: {"atom": {"predicate": predicate, "args": [term]}}
        result = atom("R", "a")
        p_inner, q_inner = atom("P", "inner_w"), atom("Q", "inner_w")
        p_outer, q_outer = atom("P", "outer_w"), atom("Q", "outer_w")
        outer_exists = {"exists": {"var": "u", "formula": atom("T", "u")}}
        inner_exists = {"exists": {"var": "x", "formula": {
            "or": [
                {"atom": {"predicate": "P", "args": ["x"]}},
                {"atom": {"predicate": "Q", "args": ["x"]}},
            ]
        }}}
        universal_equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        p_universal = {"forall": {"var": "z", "formula": {"implies": [
            {"atom": {"predicate": "P", "args": ["z"]}}, result
        ]}}}
        q_universal = {"forall": {"var": "z", "formula": {"implies": [
            {"atom": {"predicate": "Q", "args": ["z"]}}, result
        ]}}}
        p_outer_to_r, q_outer_to_r = {"implies": [p_outer, result]}, {"implies": [q_outer, result]}
        p_to_r, q_to_r = {"implies": [p_inner, result]}, {"implies": [q_inner, result]}
        expected = {
            "domain": ["a"],
            "predicates": {"T": ["a"], "P": ["a"], "Q": [], "R": ["a"]},
            "premises": [outer_exists, inner_exists, universal_equality, p_universal, q_universal],
            "conclusion": result,
        }
        proof = {"steps": [
            {"id": "outer-premise", "formula": outer_exists, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "inner-premise", "formula": inner_exists, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "all-equal", "formula": universal_equality, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "p-universal", "formula": p_universal, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "q-universal", "formula": q_universal, "rule": "premise",
             "premise_index": 4, "from": []},
            {"id": "open-outer", "formula": atom("T", "outer_w"), "rule": "exists_assumption",
             "witness": "outer_w", "scope": "outer-scope", "from": ["outer-premise"]},
            {"id": "open-inner", "formula": {"or": [p_inner, q_inner]}, "rule": "exists_assumption",
             "witness": "inner_w", "scope": "inner-scope", "from": ["inner-premise"]},
            {"id": "eq-first", "formula": {"forall": {"var": "v", "formula": {
                "equals": ["inner_w", "v"]
            }}}, "rule": "forall_elim", "individual": "inner_w", "from": ["all-equal"]},
            {"id": "witness-equality", "formula": {"equals": ["inner_w", "outer_w"]},
             "rule": "forall_elim", "individual": "outer_w", "from": ["eq-first"]},
            {"id": "p-outer-imp", "formula": p_outer_to_r, "rule": "forall_elim",
             "individual": "outer_w", "from": ["p-universal"]},
            {"id": "q-outer-imp", "formula": q_outer_to_r, "rule": "forall_elim",
             "individual": "outer_w", "from": ["q-universal"]},
            {"id": "assume-p", "formula": p_inner, "rule": "assumption",
             "scope": "left-branch", "from": []},
            {"id": "replace-p", "formula": p_outer, "rule": "equality_elim",
             "from": ["witness-equality", "assume-p"]},
            {"id": "derive-p", "formula": result, "rule": "modus_ponens",
             "from": ["p-outer-imp", "replace-p"]},
            {"id": "left-imp", "formula": p_to_r, "rule": "implication_intro",
             "discharge": "left-branch", "from": ["assume-p", "derive-p"]},
            {"id": "assume-q", "formula": q_inner, "rule": "assumption",
             "scope": "right-branch", "from": []},
            {"id": "replace-q", "formula": q_outer, "rule": "equality_elim",
             "from": ["witness-equality", "assume-q"]},
            {"id": "derive-q", "formula": result, "rule": "modus_ponens",
             "from": ["q-outer-imp", "replace-q"]},
            {"id": "right-imp", "formula": q_to_r, "rule": "implication_intro",
             "discharge": "right-branch", "from": ["assume-q", "derive-q"]},
            {"id": "case-result", "formula": result, "rule": "or_elim",
             "from": ["open-inner", "left-imp", "right-imp"]},
            {"id": "close-inner", "formula": result, "rule": "exists_elim",
             "discharge": "inner-scope", "from": ["inner-premise", "case-result"]},
            {"id": "close-outer", "formula": result, "rule": "exists_elim",
             "discharge": "outer-scope", "from": ["outer-premise", "close-inner"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

        wrong_substitution = {"steps": [dict(step) for step in proof["steps"]]}
        wrong_substitution["steps"][12]["formula"] = atom("P", "a")
        passed, reason = _verify_predicate_proof(expected, wrong_substitution)
        self.assertFalse(passed, "equality elimination accepted a term not licensed by the witness equality")
        self.assertIn("invalid 'equality_elim' derivation", reason)

        outer_witness_leak = {"steps": [dict(step) for step in proof["steps"]]}
        outer_witness_leak["steps"][-1]["formula"] = atom("R", "outer_w")
        passed, reason = _verify_predicate_proof(expected, outer_witness_leak)
        self.assertFalse(passed, "outer existential witness leaked through the final discharge")
        self.assertIn("invalid 'exists_elim' derivation", reason)


    def test_equality_substitution_avoids_capturing_active_existential_witness(self):
        atom = lambda relation, *terms: {"atom": {"predicate": relation, "args": list(terms)}}
        outer_exists = {"exists": {"var": "x", "formula": atom("T", "x")}}
        universal_equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        quantified_relation = {"forall": {"var": "w", "formula": atom("R", "a", "w")}}
        conclusion = {"exists": {"var": "x", "formula": atom("R", "x", "a")}}
        expected = {
            "domain": ["a"],
            "predicates": {"T": ["a"]},
            "relations": {"R": [["a", "a"]]},
            "premises": [outer_exists, universal_equality, quantified_relation],
            "conclusion": conclusion,
        }
        proof = {"steps": [
            {"id": "exists-premise", "formula": outer_exists, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "equality-premise", "formula": universal_equality, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "relation-premise", "formula": quantified_relation, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "open-witness", "formula": atom("T", "w"), "rule": "exists_assumption",
             "witness": "w", "scope": "witness-scope", "from": ["exists-premise"]},
            {"id": "eq-first", "formula": {"forall": {"var": "v", "formula": {
                "equals": ["a", "v"]
            }}}, "rule": "forall_elim", "individual": "a", "from": ["equality-premise"]},
            {"id": "a-equals-w", "formula": {"equals": ["a", "w"]},
             "rule": "forall_elim", "individual": "w", "from": ["eq-first"]},
            {"id": "safe-substitution", "formula": {"forall": {
                "var": "_origin_alpha_0", "formula": atom("R", "w", "_origin_alpha_0")
            }}, "rule": "equality_elim", "from": ["a-equals-w", "relation-premise"]},
            {"id": "instantiate", "formula": atom("R", "w", "a"), "rule": "forall_elim",
             "individual": "a", "from": ["safe-substitution"]},
            {"id": "repack", "formula": conclusion, "rule": "exists_intro",
             "individual": "w", "from": ["instantiate"]},
            {"id": "close-witness", "formula": conclusion, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["exists-premise", "repack"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

        captured = {"steps": [dict(step) for step in proof["steps"]]}
        captured["steps"][6]["formula"] = {"forall": {
            "var": "w", "formula": atom("R", "w", "w")
        }}
        passed, reason = _verify_predicate_proof(expected, captured)
        self.assertFalse(passed, "equality substitution captured the active existential witness")
        self.assertIn("invalid 'equality_elim' derivation", reason)

        witness_leak = {"steps": [dict(step) for step in proof["steps"]]}
        witness_leak["steps"][-1]["formula"] = atom("R", "w", "a")
        passed, reason = _verify_predicate_proof(expected, witness_leak)
        self.assertFalse(passed, "the active existential witness escaped in the final conclusion")
        self.assertIn("invalid 'exists_elim' derivation", reason)



    def test_equality_substitution_and_existential_repacking_do_not_bypass_forall_eigenvariable_check(self):
        atom = lambda relation, *terms: {"atom": {"predicate": relation, "args": list(terms)}}
        existential = {"exists": {"var": "x", "formula": atom("T", "x")}}
        universal_equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        quantified_relation = {"forall": {"var": "w", "formula": atom("R", "a", "w")}}
        repacked = {"exists": {"var": "w", "formula": atom("R", "w", "a")}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"T": ["a"]},
            "relations": {"R": [["a", "a"]]},
            "premises": [existential, universal_equality, quantified_relation],
            "conclusion": repacked,
        }
        proof = {"steps": [
            {"id": "exists-premise", "formula": existential, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "equality-premise", "formula": universal_equality, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "relation-premise", "formula": quantified_relation, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "open-witness", "formula": atom("T", "w"), "rule": "exists_assumption",
             "witness": "w", "scope": "witness-scope", "from": ["exists-premise"]},
            {"id": "eq-first", "formula": {"forall": {"var": "v", "formula": {
                "equals": ["a", "v"]
            }}}, "rule": "forall_elim", "individual": "a", "from": ["equality-premise"]},
            {"id": "a-equals-w", "formula": {"equals": ["a", "w"]},
             "rule": "forall_elim", "individual": "w", "from": ["eq-first"]},
            {"id": "safe-substitution", "formula": {"forall": {
                "var": "_origin_alpha_0", "formula": atom("R", "w", "_origin_alpha_0")
            }}, "rule": "equality_elim", "from": ["a-equals-w", "relation-premise"]},
            {"id": "instantiate", "formula": atom("R", "w", "a"), "rule": "forall_elim",
             "individual": "a", "from": ["safe-substitution"]},
            {"id": "repack", "formula": repacked, "rule": "exists_intro",
             "individual": "w", "from": ["instantiate"]},
            {"id": "close-witness", "formula": repacked, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["exists-premise", "repack"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

        # The existential binder named w is safely alpha-renamed when forall_intro
        # attempts to generalize a to w. That capture avoidance must not weaken
        # the independent eigen-individual condition: a still occurs freely in
        # an original premise, so the universal introduction remains invalid.
        invalid_generalization = {"steps": [*proof["steps"], {
            "id": "invalid-generalization",
            "formula": {"forall": {"var": "w", "formula": {
                "exists": {"var": "_origin_alpha_0", "formula": atom("R", "_origin_alpha_0", "w")}
            }}},
            "rule": "forall_intro", "individual": "a", "variable": "w",
            "from": ["close-witness"],
        }]}
        passed, reason = _verify_predicate_proof(expected, invalid_generalization)
        self.assertFalse(passed, "alpha-renaming after equality substitution bypassed forall eigen-individual freshness")
        self.assertIn("invalid 'forall_intro' derivation", reason)


    def test_equality_and_existential_discharge_allow_generalization_only_after_assumption_closes(self):
        atom = lambda relation, *terms: {"atom": {"predicate": relation, "args": list(terms)}}
        existential = {"exists": {"var": "x", "formula": atom("T", "x")}}
        universal_equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        quantified_relation = {"forall": {"var": "x", "formula": {
            "implies": [atom("S", "x"), atom("R", "a", "x")]
        }}}
        assumption = atom("S", "b")
        existential_result = {"exists": {"var": "z", "formula": atom("R", "z", "b")}}
        implication_result = {"implies": [assumption, existential_result]}
        conclusion = {"forall": {"var": "y", "formula": {
            "implies": [atom("S", "y"), {"exists": {"var": "z", "formula": atom("R", "z", "y")}}]
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"T": ["a"], "S": ["b"]},
            "relations": {"R": [["a", "b"]]},
            "premises": [existential, universal_equality, quantified_relation],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "exists-premise", "formula": existential, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "equality-premise", "formula": universal_equality, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "relation-premise", "formula": quantified_relation, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "open-assumption", "formula": assumption, "rule": "assumption",
             "scope": "condition-scope", "from": []},
            {"id": "open-witness", "formula": atom("T", "w"), "rule": "exists_assumption",
             "witness": "w", "scope": "witness-scope", "from": ["exists-premise"]},
            {"id": "eq-first", "formula": {"forall": {"var": "v", "formula": {
                "equals": ["a", "v"]
            }}}, "rule": "forall_elim", "individual": "a", "from": ["equality-premise"]},
            {"id": "a-equals-w", "formula": {"equals": ["a", "w"]},
             "rule": "forall_elim", "individual": "w", "from": ["eq-first"]},
            {"id": "rewrite-relation", "formula": {"forall": {"var": "x", "formula": {
                "implies": [atom("S", "x"), atom("R", "w", "x")]
            }}}, "rule": "equality_elim", "from": ["a-equals-w", "relation-premise"]},
            {"id": "instantiate-relation", "formula": {"implies": [
                assumption, atom("R", "w", "b")
            ]}, "rule": "forall_elim", "individual": "b", "from": ["rewrite-relation"]},
            {"id": "derive-under-assumption", "formula": atom("R", "w", "b"),
             "rule": "modus_ponens", "from": ["instantiate-relation", "open-assumption"]},
            {"id": "repack-existential", "formula": existential_result,
             "rule": "exists_intro", "individual": "w", "from": ["derive-under-assumption"]},
            {"id": "close-witness", "formula": existential_result, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["exists-premise", "repack-existential"]},
            {"id": "close-assumption", "formula": implication_result,
             "rule": "implication_intro", "discharge": "condition-scope",
             "from": ["open-assumption", "close-witness"]},
            {"id": "generalize-after-discharge", "formula": conclusion,
             "rule": "forall_intro", "individual": "b", "variable": "y",
             "from": ["close-assumption"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # Before discharging S(b), the eigen-individual b is still free in an
        # active assumption and must not be universally generalized.
        premature = {"steps": [*steps[:12], {
            "id": "premature-generalization",
            "formula": {"forall": {"var": "y", "formula": existential_result}},
            "rule": "forall_intro", "individual": "b", "variable": "y",
            "from": ["close-witness"],
        }]}
        passed, reason = _verify_predicate_proof(expected, premature)
        self.assertFalse(passed, "forall_intro generalized an individual still used by an active assumption")
        self.assertIn("invalid 'forall_intro' derivation", reason)

        # Discharging the wrong scope must not make the assumption disappear.
        wrong_discharge = {"steps": [dict(step) for step in steps]}
        wrong_discharge["steps"][12]["discharge"] = "witness-scope"
        passed, reason = _verify_predicate_proof(expected, wrong_discharge)
        self.assertFalse(passed, "implication introduction discharged the existential witness scope")
        self.assertIn("invalid 'implication_intro' derivation", reason)


    def test_reductio_inside_existential_scope_discharges_before_implication_and_generalization(self):
        atom = lambda relation, *terms: {"atom": {"predicate": relation, "args": list(terms)}}
        existential = {"exists": {"var": "x", "formula": atom("T", "x")}}
        universal_equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        quantified_relation = {"forall": {"var": "x", "formula": {
            "implies": [atom("S", "x"), atom("R", "a", "x")]
        }}}
        assumption = atom("S", "b")
        existential_result = {"exists": {"var": "z", "formula": atom("R", "z", "b")}}
        negated_result = {"not": existential_result}
        implication_result = {"implies": [assumption, existential_result]}
        conclusion = {"forall": {"var": "y", "formula": {
            "implies": [atom("S", "y"), {"exists": {
                "var": "z", "formula": atom("R", "z", "y")
            }}]
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"T": ["a"], "S": ["b"]},
            "relations": {"R": [["a", "b"]]},
            "premises": [existential, universal_equality, quantified_relation],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "exists-premise", "formula": existential, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "equality-premise", "formula": universal_equality, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "relation-premise", "formula": quantified_relation, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "open-condition", "formula": assumption, "rule": "assumption",
             "scope": "condition-scope", "from": []},
            {"id": "open-witness", "formula": atom("T", "w"), "rule": "exists_assumption",
             "witness": "w", "scope": "witness-scope", "from": ["exists-premise"]},
            {"id": "assume-negated-result", "formula": negated_result, "rule": "assumption",
             "scope": "reductio-scope", "from": []},
            {"id": "eq-first", "formula": {"forall": {"var": "v", "formula": {
                "equals": ["a", "v"]
            }}}, "rule": "forall_elim", "individual": "a", "from": ["equality-premise"]},
            {"id": "a-equals-w", "formula": {"equals": ["a", "w"]},
             "rule": "forall_elim", "individual": "w", "from": ["eq-first"]},
            {"id": "rewrite-relation", "formula": {"forall": {"var": "x", "formula": {
                "implies": [atom("S", "x"), atom("R", "w", "x")]
            }}}, "rule": "equality_elim", "from": ["a-equals-w", "relation-premise"]},
            {"id": "instantiate-relation", "formula": {"implies": [
                assumption, atom("R", "w", "b")
            ]}, "rule": "forall_elim", "individual": "b", "from": ["rewrite-relation"]},
            {"id": "derive-under-condition", "formula": atom("R", "w", "b"),
             "rule": "modus_ponens", "from": ["instantiate-relation", "open-condition"]},
            {"id": "repack-existential", "formula": existential_result,
             "rule": "exists_intro", "individual": "w", "from": ["derive-under-condition"]},
            {"id": "derive-contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["repack-existential", "assume-negated-result"]},
            {"id": "close-reductio", "formula": existential_result,
             "rule": "proof_by_contradiction", "discharge": "reductio-scope",
             "from": ["derive-contradiction"]},
            {"id": "close-witness", "formula": existential_result, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["exists-premise", "close-reductio"]},
            {"id": "close-condition", "formula": implication_result,
             "rule": "implication_intro", "discharge": "condition-scope",
             "from": ["open-condition", "close-witness"]},
            {"id": "generalize", "formula": conclusion, "rule": "forall_intro",
             "individual": "b", "variable": "y", "from": ["close-condition"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The reductio assumption must close before the existential witness scope,
        # and the ordinary condition must close before b can be generalized.
        wrong_reductio_scope = {"steps": [dict(step) for step in steps]}
        wrong_reductio_scope["steps"][13]["discharge"] = "witness-scope"
        passed, reason = _verify_predicate_proof(expected, wrong_reductio_scope)
        self.assertFalse(passed, "reductio discharged the existential witness scope")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)

        premature_generalization = {"steps": [*steps[:15], {
            "id": "premature-generalize",
            "formula": {"forall": {"var": "y", "formula": existential_result}},
            "rule": "forall_intro", "individual": "b", "variable": "y",
            "from": ["close-witness"],
        }]}
        passed, reason = _verify_predicate_proof(expected, premature_generalization)
        self.assertFalse(passed, "forall_intro generalized b while S(b) remained an active assumption")
        self.assertIn("invalid 'forall_intro' derivation", reason)


    def test_nested_reductio_and_implication_discharges_remove_closed_assumptions_from_visibility(self):
        atom = lambda relation, *terms: {"atom": {"predicate": relation, "args": list(terms)}}
        fixed_fact = atom("P", "a")
        outer_assumption = atom("S", "b")
        inner_assumption = atom("Q", "b")
        negated_fact = {"not": fixed_fact}
        inner_implication = {"implies": [inner_assumption, fixed_fact]}
        outer_implication = {"implies": [outer_assumption, inner_implication]}
        conclusion = {"forall": {"var": "y", "formula": {
            "implies": [atom("S", "y"), {"implies": [atom("Q", "y"), fixed_fact]}]
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "S": ["b"], "Q": ["b"]},
            "premises": [fixed_fact],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "fact", "formula": fixed_fact, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "open-outer", "formula": outer_assumption, "rule": "assumption",
             "scope": "outer-condition", "from": []},
            {"id": "open-middle", "formula": inner_assumption, "rule": "assumption",
             "scope": "middle-condition", "from": []},
            {"id": "open-negation", "formula": negated_fact, "rule": "assumption",
             "scope": "reductio-condition", "from": []},
            {"id": "contradiction", "formula": {"false": True}, "rule": "contradiction",
             "from": ["fact", "open-negation"]},
            {"id": "close-negation", "formula": fixed_fact, "rule": "proof_by_contradiction",
             "discharge": "reductio-condition", "from": ["contradiction"]},
            {"id": "close-middle", "formula": inner_implication, "rule": "implication_intro",
             "discharge": "middle-condition", "from": ["open-middle", "close-negation"]},
            {"id": "close-outer", "formula": outer_implication, "rule": "implication_intro",
             "discharge": "outer-condition", "from": ["open-outer", "close-middle"]},
            {"id": "generalize", "formula": conclusion, "rule": "forall_intro",
             "individual": "b", "variable": "y", "from": ["close-outer"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # Each discharged assumption line becomes inaccessible immediately
        # after its own scope closes, not merely after all scopes have closed.
        for step_index, assumption_ref in [
            (6, "open-negation"),
            (7, "open-middle"),
            (8, "open-outer"),
        ]:
            mutated = {"steps": [dict(step) for step in steps]}
            mutated["steps"][step_index]["from"] = [assumption_ref]
            passed, reason = _verify_predicate_proof(expected, mutated)
            self.assertFalse(passed, f"closed assumption line {assumption_ref} remained referenceable")
            self.assertIn("outside the active assumption scopes", reason)


    def test_alternating_existential_and_reductio_scopes_close_in_reverse_order(self):
        atom = lambda predicate, *terms: {"atom": {"predicate": predicate, "args": list(terms)}}
        exists_t = {"exists": {"var": "x", "formula": atom("T", "x")}}
        exists_u = {"exists": {"var": "y", "formula": atom("U", "y")}}
        fact_p = atom("P", "a")
        fact_q = atom("Q", "a")
        neg_p = {"not": fact_p}
        neg_q = {"not": fact_q}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"T": ["a"], "U": ["b"], "P": ["a"], "Q": ["a"]},
            "premises": [exists_t, exists_u, fact_p, fact_q],
            "conclusion": fact_p,
        }
        steps = [
            {"id": "exists-t-premise", "formula": exists_t, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "exists-u-premise", "formula": exists_u, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "p-premise", "formula": fact_p, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "q-premise", "formula": fact_q, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "open-witness-t", "formula": atom("T", "w1"),
             "rule": "exists_assumption", "witness": "w1", "scope": "witness-t",
             "from": ["exists-t-premise"]},
            {"id": "open-neg-p", "formula": neg_p, "rule": "assumption",
             "scope": "reductio-p", "from": []},
            {"id": "open-witness-u", "formula": atom("U", "w2"),
             "rule": "exists_assumption", "witness": "w2", "scope": "witness-u",
             "from": ["exists-u-premise"]},
            {"id": "open-neg-q", "formula": neg_q, "rule": "assumption",
             "scope": "reductio-q", "from": []},
            {"id": "contradict-q", "formula": {"false": True}, "rule": "contradiction",
             "from": ["q-premise", "open-neg-q"]},
            {"id": "close-neg-q", "formula": fact_q, "rule": "proof_by_contradiction",
             "discharge": "reductio-q", "from": ["contradict-q"]},
            {"id": "close-witness-u", "formula": fact_q, "rule": "exists_elim",
             "discharge": "witness-u", "from": ["exists-u-premise", "close-neg-q"]},
            {"id": "contradict-p", "formula": {"false": True}, "rule": "contradiction",
             "from": ["p-premise", "open-neg-p"]},
            {"id": "close-neg-p", "formula": fact_p, "rule": "proof_by_contradiction",
             "discharge": "reductio-p", "from": ["contradict-p"]},
            {"id": "close-witness-t", "formula": fact_p, "rule": "exists_elim",
             "discharge": "witness-t", "from": ["exists-t-premise", "close-neg-p"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # Reductio must close its own innermost assumption, not the
        # simultaneously active existential witness scope.
        wrong_inner_reductio = {"steps": [dict(step) for step in steps]}
        wrong_inner_reductio["steps"][9]["discharge"] = "witness-u"
        passed, reason = _verify_predicate_proof(expected, wrong_inner_reductio)
        self.assertFalse(passed, "inner reductio discharged an existential witness scope")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)

        # Existential elimination must close the innermost witness, not w1.
        wrong_inner_existential = {"steps": [dict(step) for step in steps]}
        wrong_inner_existential["steps"][10]["discharge"] = "witness-t"
        passed, reason = _verify_predicate_proof(expected, wrong_inner_existential)
        self.assertFalse(passed, "inner existential elimination closed the outer witness")
        self.assertIn("invalid 'exists_elim' derivation", reason)

        # The outer reductio cannot close while the inner witness scope is open.
        wrong_outer_reductio = {"steps": [dict(step) for step in steps]}
        wrong_outer_reductio["steps"][12]["discharge"] = "witness-u"
        passed, reason = _verify_predicate_proof(expected, wrong_outer_reductio)
        self.assertFalse(passed, "outer reductio discharged a non-assumption scope")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)

        # The final existential elimination must close w1 only after the
        # intervening reductio scope has already been discharged.
        wrong_outer_existential = {"steps": [dict(step) for step in steps]}
        wrong_outer_existential["steps"][13]["discharge"] = "reductio-p"
        passed, reason = _verify_predicate_proof(expected, wrong_outer_existential)
        self.assertFalse(passed, "outer existential elimination discharged a reductio scope")
        self.assertIn("invalid 'exists_elim' derivation", reason)


    def test_nested_existential_equality_rewrites_under_reductio_before_ordered_discharge(self):
        atom = lambda relation, *terms: {"atom": {"predicate": relation, "args": list(terms)}}
        exists_t = {"exists": {"var": "x", "formula": atom("T", "x")}}
        exists_u = {"exists": {"var": "y", "formula": atom("U", "y")}}
        universal_equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        quantified_relation = {"forall": {"var": "x", "formula": {
            "implies": [atom("S", "x"), atom("R", "a", "x")]
        }}}
        assumption = atom("S", "b")
        existential_result = {"exists": {"var": "z", "formula": atom("R", "z", "b")}}
        negated_result = {"not": existential_result}
        implication_result = {"implies": [assumption, existential_result]}
        conclusion = {"forall": {"var": "y", "formula": {
            "implies": [atom("S", "y"), {"exists": {
                "var": "z", "formula": atom("R", "z", "y")
            }}]
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"T": ["a"], "U": ["b"], "S": ["b"]},
            "relations": {"R": [["a", "b"]]},
            "premises": [exists_t, exists_u, universal_equality, quantified_relation],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "exists-t", "formula": exists_t, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "exists-u", "formula": exists_u, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "equality-premise", "formula": universal_equality, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "relation-premise", "formula": quantified_relation, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "open-condition", "formula": assumption, "rule": "assumption",
             "scope": "condition", "from": []},
            {"id": "open-w1", "formula": atom("T", "w1"), "rule": "exists_assumption",
             "witness": "w1", "scope": "witness-1", "from": ["exists-t"]},
            {"id": "open-negation", "formula": negated_result, "rule": "assumption",
             "scope": "reductio", "from": []},
            {"id": "open-w2", "formula": atom("U", "w2"), "rule": "exists_assumption",
             "witness": "w2", "scope": "witness-2", "from": ["exists-u"]},
            {"id": "eq-a-first", "formula": {"forall": {"var": "v", "formula": {
                "equals": ["a", "v"]
            }}}, "rule": "forall_elim", "individual": "a", "from": ["equality-premise"]},
            {"id": "a-equals-w1", "formula": {"equals": ["a", "w1"]},
             "rule": "forall_elim", "individual": "w1", "from": ["eq-a-first"]},
            {"id": "rewrite-a-to-w1", "formula": {"forall": {"var": "x", "formula": {
                "implies": [atom("S", "x"), atom("R", "w1", "x")]
            }}}, "rule": "equality_elim", "from": ["a-equals-w1", "relation-premise"]},
            {"id": "instantiate", "formula": {"implies": [
                assumption, atom("R", "w1", "b")
            ]}, "rule": "forall_elim", "individual": "b", "from": ["rewrite-a-to-w1"]},
            {"id": "derive-r-w1", "formula": atom("R", "w1", "b"),
             "rule": "modus_ponens", "from": ["instantiate", "open-condition"]},
            {"id": "eq-w1-first", "formula": {"forall": {"var": "v", "formula": {
                "equals": ["w1", "v"]
            }}}, "rule": "forall_elim", "individual": "w1", "from": ["equality-premise"]},
            {"id": "w1-equals-w2", "formula": {"equals": ["w1", "w2"]},
             "rule": "forall_elim", "individual": "w2", "from": ["eq-w1-first"]},
            {"id": "rewrite-w1-to-w2", "formula": atom("R", "w2", "b"),
             "rule": "equality_elim", "from": ["w1-equals-w2", "derive-r-w1"]},
            {"id": "repack", "formula": existential_result, "rule": "exists_intro",
             "individual": "w2", "from": ["rewrite-w1-to-w2"]},
            # Discharge w2 while the negated-result assumption is still open:
            # the existential conclusion is independent of this witness.
            {"id": "close-w2", "formula": existential_result, "rule": "exists_elim",
             "discharge": "witness-2", "from": ["exists-u", "repack"]},
            {"id": "contradiction", "formula": {"false": True}, "rule": "contradiction",
             "from": ["close-w2", "open-negation"]},
            {"id": "close-reductio", "formula": existential_result,
             "rule": "proof_by_contradiction", "discharge": "reductio",
             "from": ["contradiction"]},
            {"id": "close-w1", "formula": existential_result, "rule": "exists_elim",
             "discharge": "witness-1", "from": ["exists-t", "close-reductio"]},
            {"id": "close-condition", "formula": implication_result,
             "rule": "implication_intro", "discharge": "condition",
             "from": ["open-condition", "close-w1"]},
            {"id": "generalize", "formula": conclusion, "rule": "forall_intro",
             "individual": "b", "variable": "y", "from": ["close-condition"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # Equality substitution must not be able to use the inner witness
        # after its existential scope has been discharged.
        leaked_inner_witness = {"steps": [dict(step) for step in steps]}
        leaked_inner_witness["steps"][20]["from"] = ["exists-t", "rewrite-w1-to-w2"]
        passed, reason = _verify_predicate_proof(expected, leaked_inner_witness)
        self.assertFalse(passed, "inner witness escaped through existential elimination")
        self.assertIn("outside the active assumption scopes", reason)

        # The inner witness must close before reductio; the outer witness must remain open until afterward.
        premature_witness_close = {"steps": [dict(step) for step in steps]}
        premature_witness_close["steps"][17]["discharge"] = "reductio"
        passed, reason = _verify_predicate_proof(expected, premature_witness_close)
        self.assertFalse(passed, "existential elimination closed a witness before reductio")
        self.assertIn("invalid 'exists_elim' derivation", reason)

        premature_outer_witness_close = {"steps": [dict(step) for step in steps]}
        premature_outer_witness_close["steps"][20]["discharge"] = "reductio"
        passed, reason = _verify_predicate_proof(expected, premature_outer_witness_close)
        self.assertFalse(passed, "outer existential witness closed before reductio")
        self.assertIn("invalid 'exists_elim' derivation", reason)

        # Generalization is forbidden while the ordinary condition remains open.
        premature_generalization = {"steps": [*steps[:22], {
            "id": "premature-generalize",
            "formula": {"forall": {"var": "y", "formula": existential_result}},
            "rule": "forall_intro", "individual": "b", "variable": "y",
            "from": ["close-w1"],
        }]}
        passed, reason = _verify_predicate_proof(expected, premature_generalization)
        self.assertFalse(passed, "forall_intro generalized b while its condition remained active")
        self.assertIn("outside the active assumption scopes", reason)


    def test_existential_witness_collision_alpha_renames_before_reductio_discharge(self):
        atom = lambda relation, *terms: {"atom": {"predicate": relation, "args": list(terms)}}
        existential_witness_premise = {"exists": {"var": "x", "formula": atom("T", "x")}}
        universal_equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        quantified_relation = {"forall": {"var": "w", "formula": {
            "implies": [atom("S", "w"), atom("R", "a", "w")]
        }}}
        condition = atom("S", "a")
        existential_result = {"exists": {"var": "z", "formula": atom("R", "z", "a")}}
        negated_result = {"not": existential_result}
        alpha_safe_relation = {"forall": {"var": "_origin_alpha_0", "formula": {
            "implies": [
                atom("S", "_origin_alpha_0"),
                atom("R", "w", "_origin_alpha_0"),
            ]
        }}}
        expected = {
            "domain": ["a"],
            "predicates": {"T": ["a"], "S": ["a"]},
            "relations": {"R": [["a", "a"]]},
            "premises": [
                existential_witness_premise,
                universal_equality,
                quantified_relation,
                condition,
            ],
            "conclusion": existential_result,
        }
        steps = [
            {"id": "exists-premise", "formula": existential_witness_premise,
             "rule": "premise", "premise_index": 0, "from": []},
            {"id": "equality-premise", "formula": universal_equality,
             "rule": "premise", "premise_index": 1, "from": []},
            {"id": "relation-premise", "formula": quantified_relation,
             "rule": "premise", "premise_index": 2, "from": []},
            {"id": "condition-premise", "formula": condition,
             "rule": "premise", "premise_index": 3, "from": []},
            {"id": "open-witness", "formula": atom("T", "w"),
             "rule": "exists_assumption", "witness": "w", "scope": "witness",
             "from": ["exists-premise"]},
            {"id": "open-reductio", "formula": negated_result,
             "rule": "assumption", "scope": "reductio", "from": []},
            {"id": "eq-first", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["a", "v"]}}},
             "rule": "forall_elim", "individual": "a", "from": ["equality-premise"]},
            {"id": "a-equals-w", "formula": {"equals": ["a", "w"]},
             "rule": "forall_elim", "individual": "w", "from": ["eq-first"]},
            {"id": "safe-rewrite", "formula": alpha_safe_relation,
             "rule": "equality_elim", "from": ["a-equals-w", "relation-premise"]},
            {"id": "instantiate", "formula": {"implies": [condition, atom("R", "w", "a")]},
             "rule": "forall_elim", "individual": "a", "from": ["safe-rewrite"]},
            {"id": "derive-r", "formula": atom("R", "w", "a"),
             "rule": "modus_ponens", "from": ["instantiate", "condition-premise"]},
            {"id": "repack", "formula": existential_result, "rule": "exists_intro",
             "individual": "w", "from": ["derive-r"]},
            {"id": "contradiction", "formula": {"false": True}, "rule": "contradiction",
             "from": ["repack", "open-reductio"]},
            {"id": "close-reductio", "formula": existential_result,
             "rule": "proof_by_contradiction", "discharge": "reductio",
             "from": ["contradiction"]},
            {"id": "close-witness", "formula": existential_result,
             "rule": "exists_elim", "discharge": "witness",
             "from": ["exists-premise", "close-reductio"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # If the binder is not alpha-renamed, the free witness w is captured.
        captured = {"steps": [dict(step) for step in steps]}
        captured[ "steps"][8]["formula"] = {"forall": {"var": "w", "formula": {
            "implies": [atom("S", "w"), atom("R", "w", "w")]
        }}}
        passed, reason = _verify_predicate_proof(expected, captured)
        self.assertFalse(passed, "equality substitution captured the active existential witness")
        self.assertIn("invalid 'equality_elim' derivation", reason)

        # The witness scope cannot be discharged before the nested reductio scope.
        wrong_discharge = {"steps": [dict(step) for step in steps]}
        wrong_discharge["steps"][13]["discharge"] = "witness"
        passed, reason = _verify_predicate_proof(expected, wrong_discharge)
        self.assertFalse(passed, "existential elimination closed the outer witness first")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)


    def test_equality_substitution_skips_reserved_outer_alpha_name_inside_reductio(self):
        atom = lambda relation, *terms: {"atom": {"predicate": relation, "args": list(terms)}}
        exists_t = {"exists": {"var": "x", "formula": atom("T", "x")}}
        universal_equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        quantified_relation = {"forall": {"var": "_origin_alpha_0", "formula": {
            "forall": {"var": "w", "formula": {
                "implies": [
                    atom("S", "_origin_alpha_0"),
                    atom("R", "a", "w"),
                ]
            }}
        }}}
        alpha_safe_relation = {"forall": {"var": "_origin_alpha_0", "formula": {
            "forall": {"var": "_origin_alpha_1", "formula": {
                "implies": [
                    atom("S", "_origin_alpha_0"),
                    atom("R", "w", "_origin_alpha_1"),
                ]
            }}
        }}}
        condition = atom("S", "a")
        result = {"exists": {"var": "z", "formula": atom("R", "z", "a")}}
        negated_result = {"not": result}
        expected = {
            "domain": ["a"],
            "predicates": {"T": ["a"], "S": ["a"]},
            "relations": {"R": [["a", "a"]]},
            "premises": [exists_t, universal_equality, quantified_relation, condition],
            "conclusion": result,
        }
        steps = [
            {"id": "exists-premise", "formula": exists_t, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "equality-premise", "formula": universal_equality, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "relation-premise", "formula": quantified_relation, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "condition-premise", "formula": condition, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "open-witness", "formula": atom("T", "w"),
             "rule": "exists_assumption", "witness": "w", "scope": "witness",
             "from": ["exists-premise"]},
            {"id": "open-reductio", "formula": negated_result,
             "rule": "assumption", "scope": "reductio", "from": []},
            {"id": "eq-first", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["a", "v"]}}},
             "rule": "forall_elim", "individual": "a", "from": ["equality-premise"]},
            {"id": "a-equals-w", "formula": {"equals": ["a", "w"]},
             "rule": "forall_elim", "individual": "w", "from": ["eq-first"]},
            {"id": "reserved-alpha-rewrite", "formula": alpha_safe_relation,
             "rule": "equality_elim", "from": ["a-equals-w", "relation-premise"]},
            {"id": "instantiate-outer", "formula": {"forall": {"var": "_origin_alpha_1",
                "formula": {"implies": [condition, atom("R", "w", "_origin_alpha_1")]}}},
             "rule": "forall_elim", "individual": "a", "from": ["reserved-alpha-rewrite"]},
            {"id": "instantiate-inner", "formula": {"implies": [condition, atom("R", "w", "a")]},
             "rule": "forall_elim", "individual": "a", "from": ["instantiate-outer"]},
            {"id": "derive-r", "formula": atom("R", "w", "a"),
             "rule": "modus_ponens", "from": ["instantiate-inner", "condition-premise"]},
            {"id": "repack", "formula": result, "rule": "exists_intro",
             "individual": "w", "from": ["derive-r"]},
            {"id": "contradiction", "formula": {"false": True}, "rule": "contradiction",
             "from": ["repack", "open-reductio"]},
            {"id": "close-reductio", "formula": result,
             "rule": "proof_by_contradiction", "discharge": "reductio",
             "from": ["contradiction"]},
            {"id": "close-witness", "formula": result, "rule": "exists_elim",
             "discharge": "witness", "from": ["exists-premise", "close-reductio"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # Reusing the already-active outer alpha name for the inner binder
        # would capture the outer S-variable and must be rejected.
        colliding_alpha = {"steps": [dict(step) for step in steps]}
        colliding_alpha["steps"][8]["formula"] = {
            "forall": {
                "var": "_origin_alpha_0",
                "formula": {
                    "forall": {
                        "var": "_origin_alpha_0",
                        "formula": {"implies": [
                            atom("S", "_origin_alpha_0"),
                            atom("R", "w", "_origin_alpha_0"),
                        ]},
                    }
                },
            }
        }
        passed, reason = _verify_predicate_proof(expected, colliding_alpha)
        self.assertFalse(passed, "inner alpha-renaming reused an enclosing binder name")
        self.assertIn("invalid 'equality_elim' derivation", reason)

        # Omitting alpha-renaming captures w as the inner bound variable.
        captured_witness = {"steps": [dict(step) for step in steps]}
        captured_witness["steps"][8]["formula"] = {
            "forall": {
                "var": "_origin_alpha_0",
                "formula": {
                    "forall": {
                        "var": "w",
                        "formula": {"implies": [
                            atom("S", "_origin_alpha_0"),
                            atom("R", "w", "w"),
                        ]},
                    }
                },
            }
        }
        passed, reason = _verify_predicate_proof(expected, captured_witness)
        self.assertFalse(passed, "equality substitution captured the existential witness")
        self.assertIn("invalid 'equality_elim' derivation", reason)


    def test_chained_equality_rewrite_avoids_next_replacement_target_capture(self):
        from examples.evaluate_architect_taskbench import _predicate_formula_value

        # First A→B renames the B-binder to _origin_alpha_0.
        # The next C→_origin_alpha_0 would capture its inserted term unless
        # the second pass renames that binder again to _origin_alpha_1.
        first_equality = {"equals": ["A", "B"]}
        second_equality = {"equals": ["C", "_origin_alpha_0"]}
        source = {"forall": {"var": "B", "formula": {
            "atom": {"predicate": "R3", "args": ["A", "C", "B"]}
        }}}
        after_first = {"forall": {"var": "_origin_alpha_0", "formula": {
            "atom": {"predicate": "R3", "args": ["B", "C", "_origin_alpha_0"]}
        }}}
        after_second = {"forall": {"var": "_origin_alpha_1", "formula": {
            "atom": {"predicate": "R3", "args": ["B", "_origin_alpha_0", "_origin_alpha_1"]}
        }}}
        expected = {
            "domain": ["A", "B", "C", "_origin_alpha_0", "a", "b"],
            "predicates": {},
            "relation_arities": {"R3": 3},
            "relations": {"R3": []},
            "premises": [first_equality, second_equality, source],
            "conclusion": after_second,
        }
        proof = {"steps": [
            {"id": "eq-ab", "formula": first_equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "eq-c-alpha0", "formula": second_equality, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "source", "formula": source, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "rewrite-a-to-b", "formula": after_first,
             "rule": "equality_elim", "from": ["eq-ab", "source"]},
            {"id": "rewrite-c-to-alpha0", "formula": after_second,
             "rule": "equality_elim", "from": ["eq-c-alpha0", "rewrite-a-to-b"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

        # If the second pass leaves the binder unchanged, the inserted
        # _origin_alpha_0 is captured and the result is not derivable.
        captured = {"steps": [dict(step) for step in proof["steps"]]}
        captured["steps"][-1]["formula"] = {"forall": {
            "var": "_origin_alpha_0",
            "formula": {"atom": {"predicate": "R3",
                "args": ["B", "_origin_alpha_0", "_origin_alpha_0"]}},
        }}
        passed, reason = _verify_predicate_proof(expected, captured)
        self.assertFalse(passed, "second equality substitution captured its replacement term")
        self.assertIn("invalid 'equality_elim' derivation", reason)

        # Both equalities hold under this assignment. Check preservation for
        # every ternary relation extension on a two-element domain.
        domain = ["a", "b"]
        environment = {"A": "a", "B": "a", "C": "a", "_origin_alpha_0": "a"}
        tuples = [
            [first, second, third]
            for first in domain for second in domain for third in domain
        ]
        for mask in range(1 << len(tuples)):
            extension = [
                item for bit, item in enumerate(tuples) if mask & (1 << bit)
            ]
            relations = {"R3": extension}
            before = _predicate_formula_value(
                source, {}, domain, environment, relations, {"R3": 3}
            )
            after = _predicate_formula_value(
                after_second, {}, domain, environment, relations, {"R3": 3}
            )
            self.assertEqual(before, after, f"chained capture-avoidance, mask {mask}")


    def test_three_stage_rewrite_chain_reserves_each_generated_alpha_name(self):
        from examples.evaluate_architect_taskbench import _predicate_formula_value

        equalities = [
            {"equals": ["A", "B"]},
            {"equals": ["C", "_origin_alpha_0"]},
            {"equals": ["D", "_origin_alpha_1"]},
        ]
        source = {"forall": {"var": "B", "formula": {
            "exists": {"var": "Y", "formula": {
                "forall": {"var": "Z", "formula": {
                    "and": [
                        {"atom": {"predicate": "R4", "args": ["A", "C", "D", "B"]}},
                        {"atom": {"predicate": "S", "args": ["Y"]}},
                        {"atom": {"predicate": "T", "args": ["Z"]}},
                    ]
                }}
            }}
        }}}
        after_one = {"forall": {"var": "_origin_alpha_0", "formula": {
            "exists": {"var": "Y", "formula": {
                "forall": {"var": "Z", "formula": {
                    "and": [
                        {"atom": {"predicate": "R4", "args": ["B", "C", "D", "_origin_alpha_0"]}},
                        {"atom": {"predicate": "S", "args": ["Y"]}},
                        {"atom": {"predicate": "T", "args": ["Z"]}},
                    ]
                }}
            }}
        }}}
        after_two = {"forall": {"var": "_origin_alpha_1", "formula": {
            "exists": {"var": "Y", "formula": {
                "forall": {"var": "Z", "formula": {
                    "and": [
                        {"atom": {"predicate": "R4", "args": ["B", "_origin_alpha_0", "D", "_origin_alpha_1"]}},
                        {"atom": {"predicate": "S", "args": ["Y"]}},
                        {"atom": {"predicate": "T", "args": ["Z"]}},
                    ]
                }}
            }}
        }}}
        after_three = {"forall": {"var": "_origin_alpha_2", "formula": {
            "exists": {"var": "Y", "formula": {
                "forall": {"var": "Z", "formula": {
                    "and": [
                        {"atom": {"predicate": "R4", "args": ["B", "_origin_alpha_0", "_origin_alpha_1", "_origin_alpha_2"]}},
                        {"atom": {"predicate": "S", "args": ["Y"]}},
                        {"atom": {"predicate": "T", "args": ["Z"]}},
                    ]
                }}
            }}
        }}}
        expected = {
            "domain": ["A", "B", "C", "D", "_origin_alpha_0", "_origin_alpha_1", "_origin_alpha_2", "a"],
            "predicates": {"S": ["a"], "T": ["a"]},
            "relation_arities": {"R4": 4},
            "relations": {"R4": []},
            "premises": equalities + [source],
            "conclusion": after_three,
        }
        steps = [
            {"id": f"eq-{i}", "formula": equality, "rule": "premise",
             "premise_index": i, "from": []}
            for i, equality in enumerate(equalities)
        ]
        steps.append({"id": "source", "formula": source, "rule": "premise",
                      "premise_index": 3, "from": []})
        for i, (equality_id, prior_id, result) in enumerate([
            ("eq-0", "source", after_one),
            ("eq-1", "rewrite-1", after_two),
            ("eq-2", "rewrite-2", after_three),
        ], start=1):
            steps.append({"id": f"rewrite-{i}", "formula": result,
                          "rule": "equality_elim",
                          "from": [equality_id, prior_id]})
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # Each generated alpha name is deliberately used as the next
        # equality's replacement target. Leaving the binder unchanged at
        # any stage captures a term that must remain free.
        for index, wrong in enumerate((after_one, after_two, after_three)):
            mutated = {"steps": [dict(step) for step in steps]}
            target_step = mutated["steps"][4 + index]
            wrong_formula = {
                0: {"forall": {"var": "B", "formula": after_one["forall"]["formula"]}},
                1: {"forall": {"var": "_origin_alpha_0", "formula": after_two["forall"]["formula"]}},
                2: {"forall": {"var": "_origin_alpha_1", "formula": after_three["forall"]["formula"]}},
            }[index]
            target_step["formula"] = wrong_formula
            passed, reason = _verify_predicate_proof(expected, mutated)
            self.assertFalse(passed, f"stage {index + 1} accepted a captured replacement")
            self.assertIn("invalid 'equality_elim' derivation", reason)

        # Under assignments satisfying all three equalities, exhaust all
        # 65,536 extensions of R4 on a two-element domain.
        domain = ["a", "b"]
        environment = {
            "A": "a", "B": "a", "C": "a", "D": "a",
            "_origin_alpha_0": "a", "_origin_alpha_1": "a",
        }
        tuples = [
            [first, second, third, fourth]
            for first in domain for second in domain
            for third in domain for fourth in domain
        ]
        for mask in range(1 << len(tuples)):
            extension = [
                item for bit, item in enumerate(tuples) if mask & (1 << bit)
            ]
            relations = {"R4": extension}
            before = _predicate_formula_value(
                source, {}, domain, environment, relations, {"R4": 4}
            )
            after = _predicate_formula_value(
                after_three, {}, domain, environment, relations, {"R4": 4}
            )
            self.assertEqual(before, after, f"three-stage alpha reservation, mask {mask}")



    def test_nested_shadowing_binders_are_renamed_without_rewriting_shadowed_source(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_value, _predicate_replace_term,
        )

        # Both B binders would capture A→B, so each gets its own fresh name.
        # The innermost A binder shadows the source term and must remain intact.
        source = {"forall": {"var": "B", "formula": {
            "exists": {"var": "B", "formula": {
                "or": [
                    {"atom": {"predicate": "R", "args": ["A", "B"]}},
                    {"exists": {"var": "A", "formula": {
                        "atom": {"predicate": "R", "args": ["A", "B"]}
                    }}},
                ]
            }}
        }}}
        expected = {"forall": {"var": "_origin_alpha_0", "formula": {
            "exists": {"var": "_origin_alpha_1", "formula": {
                "or": [
                    {"atom": {"predicate": "R", "args": ["B", "_origin_alpha_1"]}},
                    {"exists": {"var": "A", "formula": {
                        "atom": {"predicate": "R", "args": ["A", "_origin_alpha_1"]}
                    }}},
                ]
            }}
        }}}

        actual = _predicate_replace_term(source, "A", "B")
        self.assertEqual(actual, expected)

        # With A and free B denoting the same individual, substitution preserves
        # truth for every binary relation extension on a two-element domain.
        domain = ["a", "b"]
        environment = {"A": "a", "B": "a"}
        pairs = [[left, right] for left in domain for right in domain]
        for mask in range(1 << len(pairs)):
            extension = [pair for bit, pair in enumerate(pairs) if mask & (1 << bit)]
            relations = {"R": extension}
            before = _predicate_formula_value(
                source, {}, domain, environment, relations, {"R": 2}
            )
            after = _predicate_formula_value(
                expected, {}, domain, environment, relations, {"R": 2}
            )
            self.assertEqual(before, after, f"nested shadowing preservation, mask {mask}")

        # A wrong result that rewrites the A occurrences beneath exists A
        # changes the meaning and must not be accepted as the substitution.
        captured_source = {"forall": {"var": "_origin_alpha_0", "formula": {
            "exists": {"var": "_origin_alpha_1", "formula": {
                "or": [
                    {"atom": {"predicate": "R", "args": ["B", "_origin_alpha_1"]}},
                    {"exists": {"var": "A", "formula": {
                        "atom": {"predicate": "R", "args": ["B", "_origin_alpha_1"]}
                    }}},
                ]
            }}
        }}}
        self.assertNotEqual(captured_source, expected)



    def test_equality_alpha_rename_then_forall_intro_preserves_eigenvariable_rules(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, *terms: {"atom": {"predicate": relation, "args": list(terms)}}
        equality = {"equals": ["a", "b"]}
        quantified = {"forall": {"var": "b", "formula": atom("R", "a", "b")}}
        rewritten = {"forall": {"var": "_origin_alpha_0", "formula": atom("R", "b", "_origin_alpha_0")}}
        instance = atom("R", "b", "c")
        generalized = {"forall": {"var": "z", "formula": atom("R", "b", "z")}}
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {},
            "relations": {"R": [["b", "c"]]},
            "premises": [equality, quantified],
            "conclusion": generalized,
        }
        steps = [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "quantified", "formula": quantified, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "rewrite", "formula": rewritten, "rule": "equality_elim",
             "from": ["eq", "quantified"]},
            {"id": "instantiate", "formula": instance, "rule": "forall_elim",
             "individual": "c", "from": ["rewrite"]},
            {"id": "generalize", "formula": generalized, "rule": "forall_intro",
             "individual": "c", "variable": "z", "from": ["instantiate"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # Reusing b as the generalized variable is forbidden because b is
        # free in the original equality premise, even though it is bound in
        # the rewritten quantified relation.
        captured_generalization = {"steps": [*steps[:-1], {
            "id": "bad-generalize",
            "formula": {"forall": {"var": "b", "formula": atom("R", "b", "b")}},
            "rule": "forall_intro", "individual": "c", "variable": "b",
            "from": ["instantiate"],
        }]}
        passed, reason = _verify_predicate_proof(expected, captured_generalization)
        self.assertFalse(passed, "forall_intro generalized a term free in an original premise")
        self.assertIn("forall_intro", reason)

        # If equality substitution leaves the quantified binder named b,
        # the replacement term b is captured; the incorrect rewrite is rejected.
        captured_rewrite = {"steps": [*steps]}
        captured_rewrite["steps"][2] = {
            "id": "rewrite", "formula": {"forall": {"var": "b",
                "formula": atom("R", "b", "b")}},
            "rule": "equality_elim", "from": ["eq", "quantified"],
        }
        passed, reason = _verify_predicate_proof(expected, captured_rewrite)
        self.assertFalse(passed, "equality_elim accepted a capture-prone quantified result")
        self.assertIn("equality_elim", reason)


    def test_existential_witness_equality_rewrite_then_forall_intro_closes_without_leak(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, *terms: {"atom": {"predicate": relation, "args": list(terms)}}
        existential = {"exists": {"var": "x", "formula": atom("P", "x")}}
        universal_equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        quantified_relation = {"forall": {"var": "x", "formula": atom("R", "a", "x")}}
        rewritten = {"forall": {"var": "x", "formula": atom("R", "w", "x")}}
        instance = atom("R", "w", "c")
        generalized = {"forall": {"var": "y", "formula": atom("R", "w", "y")}}
        conclusion = {"exists": {"var": "z", "formula": {
            "forall": {"var": "y", "formula": atom("R", "z", "y")}
        }}}
        expected = {
            "domain": ["a", "c"],
            "predicates": {"P": ["a"]},
            "relations": {"R": [["a", "a"], ["a", "c"]]},
            "premises": [existential, universal_equality, quantified_relation],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "exists", "formula": existential, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "equality", "formula": universal_equality, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "relation", "formula": quantified_relation, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "open-witness", "formula": atom("P", "w"),
             "rule": "exists_assumption", "witness": "w", "scope": "witness-w",
             "from": ["exists"]},
            {"id": "eq-first", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["a", "v"]}}},
             "rule": "forall_elim", "individual": "a", "from": ["equality"]},
            {"id": "a-equals-w", "formula": {"equals": ["a", "w"]},
             "rule": "forall_elim", "individual": "w", "from": ["eq-first"]},
            {"id": "rewrite", "formula": rewritten, "rule": "equality_elim",
             "from": ["a-equals-w", "relation"]},
            {"id": "instantiate", "formula": instance, "rule": "forall_elim",
             "individual": "c", "from": ["rewrite"]},
            {"id": "generalize", "formula": generalized, "rule": "forall_intro",
             "individual": "c", "variable": "y", "from": ["instantiate"]},
            {"id": "repack", "formula": conclusion, "rule": "exists_intro",
             "individual": "w", "from": ["generalize"]},
            {"id": "close-witness", "formula": conclusion, "rule": "exists_elim",
             "discharge": "witness-w", "from": ["exists", "repack"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The witness may be used inside the branch, but cannot escape in
        # the discharged conclusion or be generalized as an eigenvariable.
        leaked = {"steps": [dict(step) for step in steps]}
        leaked["steps"][-1]["formula"] = generalized
        passed, reason = _verify_predicate_proof(expected, leaked)
        self.assertFalse(passed, "exists_elim allowed its temporary witness to leak")
        self.assertIn("exists_elim", reason)

        witness_generalization = {"steps": [*steps[:8], {
            "id": "bad-generalize",
            "formula": {"forall": {"var": "y", "formula": atom("R", "w", "y")}},
            "rule": "forall_intro", "individual": "w", "variable": "y",
            "from": ["instantiate"],
        }, *steps[9:]]}
        passed, reason = _verify_predicate_proof(expected, witness_generalization)
        self.assertFalse(passed, "forall_intro accepted the active existential witness")
        self.assertIn("forall_intro", reason)


    def test_two_existential_witnesses_equality_rewrite_forall_intro_and_ordered_discharge(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, *terms: {"atom": {"predicate": relation, "args": list(terms)}}
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "x", "formula": atom("Q", "x")}}
        universal_equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        quantified_relation = {"forall": {"var": "x", "formula": atom("R", "a", "x")}}
        rewritten_w1 = {"forall": {"var": "x", "formula": atom("R", "w1", "x")}}
        instance_w1 = atom("R", "w1", "c")
        instance_w2 = atom("R", "w2", "c")
        generalized_w2 = {"forall": {"var": "y", "formula": atom("R", "w2", "y")}}
        conclusion = {"exists": {"var": "z", "formula": {
            "forall": {"var": "y", "formula": atom("R", "z", "y")}
        }}}
        expected = {
            "domain": ["a", "c"],
            "predicates": {"P": ["a"], "Q": ["a"]},
            "relations": {"R": [["a", "a"], ["a", "c"]]},
            "premises": [exists_p, exists_q, universal_equality, quantified_relation],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "exists-q", "formula": exists_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "equality", "formula": universal_equality, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "relation", "formula": quantified_relation, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "open-w1", "formula": atom("P", "w1"),
             "rule": "exists_assumption", "witness": "w1", "scope": "scope-w1",
             "from": ["exists-p"]},
            {"id": "open-w2", "formula": atom("Q", "w2"),
             "rule": "exists_assumption", "witness": "w2", "scope": "scope-w2",
             "from": ["exists-q"]},
            {"id": "eq-a-first", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["a", "v"]}}},
             "rule": "forall_elim", "individual": "a", "from": ["equality"]},
            {"id": "a-equals-w1", "formula": {"equals": ["a", "w1"]},
             "rule": "forall_elim", "individual": "w1", "from": ["eq-a-first"]},
            {"id": "rewrite-a-to-w1", "formula": rewritten_w1,
             "rule": "equality_elim", "from": ["a-equals-w1", "relation"]},
            {"id": "instantiate-w1", "formula": instance_w1,
             "rule": "forall_elim", "individual": "c", "from": ["rewrite-a-to-w1"]},
            {"id": "eq-w1-first", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["w1", "v"]}}},
             "rule": "forall_elim", "individual": "w1", "from": ["equality"]},
            {"id": "w1-equals-w2", "formula": {"equals": ["w1", "w2"]},
             "rule": "forall_elim", "individual": "w2", "from": ["eq-w1-first"]},
            {"id": "rewrite-w1-to-w2", "formula": instance_w2,
             "rule": "equality_elim", "from": ["w1-equals-w2", "instantiate-w1"]},
            {"id": "generalize-w2", "formula": generalized_w2,
             "rule": "forall_intro", "individual": "c", "variable": "y",
             "from": ["rewrite-w1-to-w2"]},
            {"id": "repack-w2", "formula": conclusion, "rule": "exists_intro",
             "individual": "w2", "from": ["generalize-w2"]},
            {"id": "close-w2", "formula": conclusion, "rule": "exists_elim",
             "discharge": "scope-w2", "from": ["exists-q", "repack-w2"]},
            {"id": "close-w1", "formula": conclusion, "rule": "exists_elim",
             "discharge": "scope-w1", "from": ["exists-p", "close-w2"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # Reversing the discharge order must not close the outer witness first.
        wrong_order = {"steps": [dict(step) for step in steps]}
        wrong_order["steps"][15]["discharge"] = "scope-w1"
        passed, reason = _verify_predicate_proof(expected, wrong_order)
        self.assertFalse(passed, "outer existential witness was discharged before the inner witness")
        self.assertIn("exists_elim", reason)

        # Neither temporary witness may appear in the final theorem.
        leaked_witness = {"steps": [dict(step) for step in steps]}
        # Attempt the leak at the inner discharge itself, while w2 is still
        # active; this reaches exists_elim's witness-independence guard.
        leaked_witness["steps"][15]["formula"] = generalized_w2
        passed, reason = _verify_predicate_proof(expected, leaked_witness)
        self.assertFalse(passed, "the inner existential witness escaped its own discharge")
        self.assertIn("exists_elim", reason)


    def test_nested_existential_witnesses_force_collision_safe_equality_alpha_rename(self):
        from examples.evaluate_architect_taskbench import _predicate_replace_term, _verify_predicate_proof

        atom = lambda relation, *terms: {"atom": {"predicate": relation, "args": list(terms)}}
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "x", "formula": atom("Q", "x")}}
        universal_equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        quantified_relation = {"forall": {"var": "_origin_alpha_0", "formula": {
            "forall": {"var": "w2", "formula": atom("R", "a", "w2")}
        }}}
        rewritten = {"forall": {"var": "_origin_alpha_0", "formula": {
            "forall": {"var": "_origin_alpha_1", "formula": atom("R", "w2", "_origin_alpha_1")}
        }}}
        after_outer_instantiation = {"forall": {"var": "_origin_alpha_1",
            "formula": atom("R", "w2", "_origin_alpha_1")}}
        instance = atom("R", "w2", "c")
        generalized = {"forall": {"var": "y", "formula": atom("R", "w2", "y")}}
        conclusion = {"exists": {"var": "z", "formula": {
            "forall": {"var": "y", "formula": atom("R", "z", "y")}
        }}}
        expected = {
            "domain": ["a", "c"],
            "predicates": {"P": ["a"], "Q": ["a"]},
            "relations": {"R": [["a", "c"]]},
            "premises": [exists_p, exists_q, universal_equality, quantified_relation],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "exists-q", "formula": exists_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "equality", "formula": universal_equality, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "relation", "formula": quantified_relation, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "open-w1", "formula": atom("P", "w1"),
             "rule": "exists_assumption", "witness": "w1", "scope": "scope-w1",
             "from": ["exists-p"]},
            {"id": "open-w2", "formula": atom("Q", "w2"),
             "rule": "exists_assumption", "witness": "w2", "scope": "scope-w2",
             "from": ["exists-q"]},
            {"id": "eq-first", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["a", "v"]}}},
             "rule": "forall_elim", "individual": "a", "from": ["equality"]},
            {"id": "a-equals-w2", "formula": {"equals": ["a", "w2"]},
             "rule": "forall_elim", "individual": "w2", "from": ["eq-first"]},
            {"id": "collision-safe-rewrite", "formula": rewritten,
             "rule": "equality_elim", "from": ["a-equals-w2", "relation"]},
            {"id": "instantiate-alpha0", "formula": after_outer_instantiation,
             "rule": "forall_elim", "individual": "c", "from": ["collision-safe-rewrite"]},
            {"id": "instantiate-alpha1", "formula": instance,
             "rule": "forall_elim", "individual": "c", "from": ["instantiate-alpha0"]},
            {"id": "generalize", "formula": generalized, "rule": "forall_intro",
             "individual": "c", "variable": "y", "from": ["instantiate-alpha1"]},
            {"id": "repack", "formula": conclusion, "rule": "exists_intro",
             "individual": "w2", "from": ["generalize"]},
            {"id": "close-w2", "formula": conclusion, "rule": "exists_elim",
             "discharge": "scope-w2", "from": ["exists-q", "repack"]},
            {"id": "close-w1", "formula": conclusion, "rule": "exists_elim",
             "discharge": "scope-w1", "from": ["exists-p", "close-w2"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The inner binder collides with the active witness; omitting its
        # alpha-renaming would capture the replacement term w2.
        captured = {"steps": [dict(step) for step in steps]}
        captured["steps"][8]["formula"] = {"forall": {"var": "_origin_alpha_0",
            "formula": {"forall": {"var": "w2", "formula": atom("R", "w2", "w2")}}
        }}
        passed, reason = _verify_predicate_proof(expected, captured)
        self.assertFalse(passed, "equality substitution captured the inner existential witness")
        self.assertIn("equality_elim", reason)

        # The allocator itself must skip the already-present _origin_alpha_0.
        self.assertEqual(
            _predicate_replace_term(quantified_relation, "a", "w2"),
            rewritten,
        )


    def test_three_nested_existential_witnesses_skip_three_reserved_alpha_names_and_prevent_reuse(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, *terms: {"atom": {"predicate": relation, "args": list(terms)}}
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "x", "formula": atom("Q", "x")}}
        exists_u = {"exists": {"var": "x", "formula": atom("U", "x")}}
        universal_equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        source = {"forall": {"var": "_origin_alpha_0", "formula": {
            "forall": {"var": "_origin_alpha_1", "formula": {
                "forall": {"var": "_origin_alpha_2", "formula": {
                    "forall": {"var": "w3", "formula": atom("R", "a", "w3")}
                }}
            }}
        }}}
        rewritten = {"forall": {"var": "_origin_alpha_0", "formula": {
            "forall": {"var": "_origin_alpha_1", "formula": {
                "forall": {"var": "_origin_alpha_2", "formula": {
                    "forall": {"var": "_origin_alpha_3", "formula": atom("R", "w3", "_origin_alpha_3")}
                }}
            }}
        }}}
        after0 = {"forall": {"var": "_origin_alpha_1", "formula": {
            "forall": {"var": "_origin_alpha_2", "formula": {
                "forall": {"var": "_origin_alpha_3", "formula": atom("R", "w3", "_origin_alpha_3")}
            }}
        }}}
        after1 = {"forall": {"var": "_origin_alpha_2", "formula": {
            "forall": {"var": "_origin_alpha_3", "formula": atom("R", "w3", "_origin_alpha_3")}
        }}}
        after2 = {"forall": {"var": "_origin_alpha_3",
            "formula": atom("R", "w3", "_origin_alpha_3")}}
        instance = atom("R", "w3", "c")
        generalized = {"forall": {"var": "y", "formula": atom("R", "w3", "y")}}
        conclusion = {"exists": {"var": "z", "formula": {
            "forall": {"var": "y", "formula": atom("R", "z", "y")}
        }}}
        expected = {
            "domain": ["a", "c"],
            "predicates": {"P": ["a"], "Q": ["a"], "U": ["a"]},
            "relations": {"R": [["a", "c"]]},
            "premises": [exists_p, exists_q, exists_u, universal_equality, source],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "exists-q", "formula": exists_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "exists-u", "formula": exists_u, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "equality", "formula": universal_equality, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "relation", "formula": source, "rule": "premise",
             "premise_index": 4, "from": []},
            {"id": "open-w1", "formula": atom("P", "w1"), "rule": "exists_assumption",
             "witness": "w1", "scope": "scope-w1", "from": ["exists-p"]},
            {"id": "open-w2", "formula": atom("Q", "w2"), "rule": "exists_assumption",
             "witness": "w2", "scope": "scope-w2", "from": ["exists-q"]},
            {"id": "open-w3", "formula": atom("U", "w3"), "rule": "exists_assumption",
             "witness": "w3", "scope": "scope-w3", "from": ["exists-u"]},
            {"id": "eq-first", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["a", "v"]}}},
             "rule": "forall_elim", "individual": "a", "from": ["equality"]},
            {"id": "a-equals-w3", "formula": {"equals": ["a", "w3"]},
             "rule": "forall_elim", "individual": "w3", "from": ["eq-first"]},
            {"id": "rewrite", "formula": rewritten, "rule": "equality_elim",
             "from": ["a-equals-w3", "relation"]},
            {"id": "instantiate-alpha0", "formula": after0, "rule": "forall_elim",
             "individual": "c", "from": ["rewrite"]},
            {"id": "instantiate-alpha1", "formula": after1, "rule": "forall_elim",
             "individual": "c", "from": ["instantiate-alpha0"]},
            {"id": "instantiate-alpha2", "formula": after2, "rule": "forall_elim",
             "individual": "c", "from": ["instantiate-alpha1"]},
            {"id": "instantiate-alpha3", "formula": instance, "rule": "forall_elim",
             "individual": "c", "from": ["instantiate-alpha2"]},
            {"id": "generalize", "formula": generalized, "rule": "forall_intro",
             "individual": "c", "variable": "y", "from": ["instantiate-alpha3"]},
            {"id": "repack", "formula": conclusion, "rule": "exists_intro",
             "individual": "w3", "from": ["generalize"]},
            {"id": "close-w3", "formula": conclusion, "rule": "exists_elim",
             "discharge": "scope-w3", "from": ["exists-u", "repack"]},
            {"id": "close-w2", "formula": conclusion, "rule": "exists_elim",
             "discharge": "scope-w2", "from": ["exists-q", "close-w3"]},
            {"id": "close-w1", "formula": conclusion, "rule": "exists_elim",
             "discharge": "scope-w1", "from": ["exists-p", "close-w2"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The allocator must skip all three names already present in source.
        from examples.evaluate_architect_taskbench import _predicate_replace_term
        self.assertEqual(_predicate_replace_term(source, "a", "w3"), rewritten)

        # Once w3 has been discharged, it remains unavailable as a fresh witness.
        reused = {"steps": [dict(step) for step in steps]}
        reused["steps"].insert(18, {
            "id": "reuse-closed-w3", "formula": atom("U", "w3"),
            "rule": "exists_assumption", "witness": "w3",
            "scope": "scope-w3-again", "from": ["exists-u"],
        })
        passed, reason = _verify_predicate_proof(expected, reused)
        self.assertFalse(passed, "a discharged existential witness was reused")
        self.assertIn("exists_assumption", reason)


    def test_three_nested_witnesses_contain_reductio_and_equality_capture_avoidance(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, *terms: {"atom": {"predicate": relation, "args": list(terms)}}
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "x", "formula": atom("Q", "x")}}
        exists_u = {"exists": {"var": "x", "formula": atom("U", "x")}}
        equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        source = {"forall": {"var": "w3", "formula": atom("R", "a", "w3")}}
        rewritten = {"forall": {"var": "_origin_alpha_0", "formula": atom("R", "w3", "_origin_alpha_0")}}
        result = {"exists": {"var": "z", "formula": atom("R", "z", "c")}}
        negated_result = {"not": result}
        expected = {
            "domain": ["a", "c"],
            "predicates": {"P": ["a"], "Q": ["a"], "U": ["a"]},
            "relations": {"R": [["a", "c"]]},
            "premises": [exists_p, exists_q, exists_u, equality, source],
            "conclusion": result,
        }
        steps = [
            {"id": "exists-p", "formula": exists_p, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "exists-q", "formula": exists_q, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "exists-u", "formula": exists_u, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "equality", "formula": equality, "rule": "premise", "premise_index": 3, "from": []},
            {"id": "relation", "formula": source, "rule": "premise", "premise_index": 4, "from": []},
            {"id": "open-w1", "formula": atom("P", "w1"), "rule": "exists_assumption",
             "witness": "w1", "scope": "scope-w1", "from": ["exists-p"]},
            {"id": "open-w2", "formula": atom("Q", "w2"), "rule": "exists_assumption",
             "witness": "w2", "scope": "scope-w2", "from": ["exists-q"]},
            {"id": "open-w3", "formula": atom("U", "w3"), "rule": "exists_assumption",
             "witness": "w3", "scope": "scope-w3", "from": ["exists-u"]},
            {"id": "open-reductio", "formula": negated_result, "rule": "assumption",
             "scope": "scope-reductio", "from": []},
            {"id": "eq-first", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["a", "v"]}}},
             "rule": "forall_elim", "individual": "a", "from": ["equality"]},
            {"id": "a-equals-w3", "formula": {"equals": ["a", "w3"]},
             "rule": "forall_elim", "individual": "w3", "from": ["eq-first"]},
            {"id": "capture-avoiding-rewrite", "formula": rewritten,
             "rule": "equality_elim", "from": ["a-equals-w3", "relation"]},
            {"id": "instantiate", "formula": atom("R", "w3", "c"),
             "rule": "forall_elim", "individual": "c", "from": ["capture-avoiding-rewrite"]},
            {"id": "repack", "formula": result, "rule": "exists_intro",
             "individual": "w3", "from": ["instantiate"]},
            {"id": "contradiction", "formula": {"false": True}, "rule": "contradiction",
             "from": ["repack", "open-reductio"]},
            {"id": "close-reductio", "formula": result, "rule": "proof_by_contradiction",
             "discharge": "scope-reductio", "from": ["contradiction"]},
            {"id": "close-w3", "formula": result, "rule": "exists_elim",
             "discharge": "scope-w3", "from": ["exists-u", "close-reductio"]},
            {"id": "close-w2", "formula": result, "rule": "exists_elim",
             "discharge": "scope-w2", "from": ["exists-q", "close-w3"]},
            {"id": "close-w1", "formula": result, "rule": "exists_elim",
             "discharge": "scope-w1", "from": ["exists-p", "close-w2"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The innermost witness must remain open until the nested reductio closes.
        wrong_order = {"steps": [dict(step) for step in steps]}
        wrong_order["steps"][15]["discharge"] = "scope-w3"
        passed, reason = _verify_predicate_proof(expected, wrong_order)
        self.assertFalse(passed, "exists_elim discharged an outer scope before reductio")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)

        # Omitting alpha-renaming would capture the free witness in the source binder.
        captured = {"steps": [dict(step) for step in steps]}
        captured["steps"][11]["formula"] = {"forall": {"var": "w3",
            "formula": atom("R", "w3", "w3")}}
        passed, reason = _verify_predicate_proof(expected, captured)
        self.assertFalse(passed, "equality substitution captured the innermost witness")
        self.assertIn("invalid 'equality_elim' derivation", reason)

        # The theorem and the innermost discharge may not expose any temporary witness.
        leaked = {"steps": [dict(step) for step in steps]}
        leaked["steps"][16]["formula"] = {"exists": {"var": "z",
            "formula": atom("R", "z", "w3")}}
        passed, reason = _verify_predicate_proof(expected, leaked)
        self.assertFalse(passed, "the innermost witness escaped existential elimination")
        self.assertIn("invalid 'exists_elim' derivation", reason)


    def test_three_nested_witnesses_reductio_equality_and_implication_discharge(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, *terms: {"atom": {"predicate": relation, "args": list(terms)}}
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "x", "formula": atom("Q", "x")}}
        exists_u = {"exists": {"var": "x", "formula": atom("U", "x")}}
        equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        source_relation = {"forall": {"var": "w3", "formula": {
            "implies": [atom("S", "w3"), atom("R", "a", "w3")]
        }}}
        rewritten_relation = {"forall": {"var": "_origin_alpha_0", "formula": {
            "implies": [
                atom("S", "_origin_alpha_0"),
                atom("R", "w3", "_origin_alpha_0"),
            ]
        }}}
        condition = atom("S", "b")
        existential_result = {"exists": {"var": "z", "formula": atom("R", "z", "b")}}
        negated_result = {"not": existential_result}
        implication_result = {"implies": [condition, existential_result]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["a"], "U": ["a"], "S": ["b"]},
            "relations": {"R": [["a", "b"]]},
            "premises": [exists_p, exists_q, exists_u, equality, source_relation],
            "conclusion": implication_result,
        }
        steps = [
            {"id": "exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "exists-q", "formula": exists_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "exists-u", "formula": exists_u, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "equality-premise", "formula": equality, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "relation-premise", "formula": source_relation, "rule": "premise",
             "premise_index": 4, "from": []},
            {"id": "open-condition", "formula": condition, "rule": "assumption",
             "scope": "condition", "from": []},
            {"id": "open-w1", "formula": atom("P", "w1"), "rule": "exists_assumption",
             "witness": "w1", "scope": "scope-w1", "from": ["exists-p"]},
            {"id": "open-w2", "formula": atom("Q", "w2"), "rule": "exists_assumption",
             "witness": "w2", "scope": "scope-w2", "from": ["exists-q"]},
            {"id": "open-w3", "formula": atom("U", "w3"), "rule": "exists_assumption",
             "witness": "w3", "scope": "scope-w3", "from": ["exists-u"]},
            {"id": "open-reductio", "formula": negated_result, "rule": "assumption",
             "scope": "scope-reductio", "from": []},
            {"id": "eq-first", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["a", "v"]}}},
             "rule": "forall_elim", "individual": "a", "from": ["equality-premise"]},
            {"id": "a-equals-w3", "formula": {"equals": ["a", "w3"]},
             "rule": "forall_elim", "individual": "w3", "from": ["eq-first"]},
            {"id": "capture-avoiding-rewrite", "formula": rewritten_relation,
             "rule": "equality_elim", "from": ["a-equals-w3", "relation-premise"]},
            {"id": "instantiate", "formula": {"implies": [
                condition, atom("R", "w3", "b")
            ]}, "rule": "forall_elim", "individual": "b",
             "from": ["capture-avoiding-rewrite"]},
            {"id": "derive-r", "formula": atom("R", "w3", "b"),
             "rule": "modus_ponens", "from": ["instantiate", "open-condition"]},
            {"id": "repack", "formula": existential_result, "rule": "exists_intro",
             "individual": "w3", "from": ["derive-r"]},
            {"id": "contradiction", "formula": {"false": True}, "rule": "contradiction",
             "from": ["repack", "open-reductio"]},
            {"id": "close-reductio", "formula": existential_result,
             "rule": "proof_by_contradiction", "discharge": "scope-reductio",
             "from": ["contradiction"]},
            {"id": "close-w3", "formula": existential_result, "rule": "exists_elim",
             "discharge": "scope-w3", "from": ["exists-u", "close-reductio"]},
            {"id": "close-w2", "formula": existential_result, "rule": "exists_elim",
             "discharge": "scope-w2", "from": ["exists-q", "close-w3"]},
            {"id": "close-w1", "formula": existential_result, "rule": "exists_elim",
             "discharge": "scope-w1", "from": ["exists-p", "close-w2"]},
            {"id": "close-condition", "formula": implication_result,
             "rule": "implication_intro", "discharge": "condition",
             "from": ["open-condition", "close-w1"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # Reductio must close before any of the enclosing existential witnesses.
        premature_witness_close = {"steps": [dict(step) for step in steps]}
        premature_witness_close["steps"][17]["discharge"] = "scope-w3"
        passed, reason = _verify_predicate_proof(expected, premature_witness_close)
        self.assertFalse(passed, "existential witness closed before the reductio assumption")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)

        # The implication assumption must remain active until all witness scopes close.
        premature_implication = {"steps": [dict(step) for step in steps]}
        premature_implication["steps"][18]["discharge"] = "condition"
        passed, reason = _verify_predicate_proof(expected, premature_implication)
        self.assertFalse(passed, "implication assumption was discharged as an existential witness")
        self.assertIn("invalid 'exists_elim' derivation", reason)

        # A result that mentions w3 cannot escape the innermost existential scope.
        leaked_witness = {"steps": [dict(step) for step in steps]}
        leaked_witness["steps"][18]["formula"] = {"exists": {"var": "z",
            "formula": atom("R", "z", "w3")}}
        passed, reason = _verify_predicate_proof(expected, leaked_witness)
        self.assertFalse(passed, "innermost witness leaked through existential elimination")
        self.assertIn("invalid 'exists_elim' derivation", reason)

        # Without alpha-renaming, the binder w3 captures the replacement witness.
        captured = {"steps": [dict(step) for step in steps]}
        captured["steps"][12]["formula"] = {"forall": {"var": "w3", "formula": {
            "implies": [atom("S", "w3"), atom("R", "w3", "w3")]
        }}}
        passed, reason = _verify_predicate_proof(expected, captured)
        self.assertFalse(passed, "equality substitution captured the active witness")
        self.assertIn("invalid 'equality_elim' derivation", reason)


    def test_sequential_quantifier_elimination_and_introduction_after_existential_branch_closes(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda predicate, *terms: {"atom": {"predicate": predicate, "args": list(terms)}}
        all_p = {"forall": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "x", "formula": atom("Q", "x")}}
        all_q_to_r = {"forall": {"var": "x", "formula": {
            "implies": [atom("Q", "x"), atom("R", "x")]
        }}}
        all_r_to_s = {"forall": {"var": "x", "formula": {
            "implies": [atom("R", "x"), atom("S", "x")]
        }}}
        condition = atom("P", "y")
        existential_s = {"exists": {"var": "z", "formula": atom("S", "z")}}
        implication = {"implies": [condition, existential_s]}
        generalized_implication = {"implies": [atom("P", "t"), existential_s]}
        conclusion = {"forall": {"var": "t", "formula": generalized_implication}}
        expected = {
            "domain": ["a", "b", "y"],
            "predicates": {"P": ["a", "b", "y"], "Q": ["a"], "R": ["a"], "S": ["a"]},
            "premises": [all_p, exists_q, all_q_to_r, all_r_to_s],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "all-p", "formula": all_p, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "exists-q", "formula": exists_q, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "all-q-r", "formula": all_q_to_r, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "all-r-s", "formula": all_r_to_s, "rule": "premise", "premise_index": 3, "from": []},
            {"id": "open-condition", "formula": condition, "rule": "assumption",
             "scope": "condition", "from": []},
            {"id": "open-witness", "formula": atom("Q", "w"),
             "rule": "exists_assumption", "witness": "w", "scope": "witness",
             "from": ["exists-q"]},
            {"id": "p-universal-instance", "formula": atom("P", "y"),
             "rule": "forall_elim", "individual": "y", "from": ["all-p"]},
            {"id": "q-to-r-instance", "formula": {"implies": [atom("Q", "w"), atom("R", "w")]},
             "rule": "forall_elim", "individual": "w", "from": ["all-q-r"]},
            {"id": "derive-r", "formula": atom("R", "w"), "rule": "modus_ponens",
             "from": ["q-to-r-instance", "open-witness"]},
            {"id": "r-to-s-instance", "formula": {"implies": [atom("R", "w"), atom("S", "w")]},
             "rule": "forall_elim", "individual": "w", "from": ["all-r-s"]},
            {"id": "derive-s", "formula": atom("S", "w"), "rule": "modus_ponens",
             "from": ["r-to-s-instance", "derive-r"]},
            {"id": "introduce-exists", "formula": existential_s, "rule": "exists_intro",
             "individual": "w", "from": ["derive-s"]},
            {"id": "close-witness", "formula": existential_s, "rule": "exists_elim",
             "discharge": "witness", "from": ["exists-q", "introduce-exists"]},
            {"id": "close-condition", "formula": implication, "rule": "implication_intro",
             "discharge": "condition", "from": ["open-condition", "close-witness"]},
            {"id": "generalize-condition", "formula": conclusion, "rule": "forall_intro",
             "individual": "y", "variable": "t", "from": ["close-condition"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The existential witness must be discharged before implication closure,
        # and the implication must close before universal generalization.
        premature_implication = {"steps": [dict(step) for step in steps]}
        premature_implication["steps"][12]["rule"] = "implication_intro"
        premature_implication["steps"][12]["discharge"] = "condition"
        passed, reason = _verify_predicate_proof(expected, premature_implication)
        self.assertFalse(passed, "implication closed while existential witness remained active")
        self.assertIn("invalid 'implication_intro' derivation", reason)

        premature_generalization = {"steps": [dict(step) for step in steps]}
        premature_generalization["steps"][14]["from"] = ["introduce-exists"]
        passed, reason = _verify_predicate_proof(expected, premature_generalization)
        self.assertFalse(passed, "universal introduction generalized while assumptions remained open")
        self.assertIn("outside the active assumption scopes", reason)

        # The witness may not occur in the conclusion after existential elimination.
        leaked = {"steps": [dict(step) for step in steps]}
        leaked["steps"][12]["formula"] = {"exists": {"var": "z",
            "formula": atom("S", "w")}}
        passed, reason = _verify_predicate_proof(expected, leaked)
        self.assertFalse(passed, "existential witness leaked into the discharged result")
        self.assertIn("invalid 'exists_elim' derivation", reason)

        # A discharged condition line is no longer referenceable after implication introduction.
        stale_reference = {"steps": [dict(step) for step in steps]}
        stale_reference["steps"].append({
            "id": "use-closed-condition", "formula": condition,
            "rule": "reiteration", "from": ["open-condition"],
        })
        passed, reason = _verify_predicate_proof(expected, stale_reference)
        self.assertFalse(passed, "a closed implication assumption remained referenceable")
        self.assertIn("outside the active assumption scopes", reason)


    def test_sequential_independent_existential_branches_do_not_share_closed_witnesses(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda predicate, *terms: {"atom": {"predicate": predicate, "args": list(terms)}}
        exists_q = {"exists": {"var": "x", "formula": atom("Q", "x")}}
        exists_u = {"exists": {"var": "x", "formula": atom("U", "x")}}
        all_q_to_s = {"forall": {"var": "x", "formula": {
            "implies": [atom("Q", "x"), atom("S", "x")]
        }}}
        all_u_to_t = {"forall": {"var": "x", "formula": {
            "implies": [atom("U", "x"), atom("T", "x")]
        }}}
        exists_s = {"exists": {"var": "x", "formula": atom("S", "x")}}
        exists_t = {"exists": {"var": "x", "formula": atom("T", "x")}}
        conclusion = {"and": [exists_s, exists_t]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"Q": ["a"], "U": ["b"], "S": ["a"], "T": ["b"]},
            "premises": [exists_q, exists_u, all_q_to_s, all_u_to_t],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "exists-q", "formula": exists_q, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "exists-u", "formula": exists_u, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "all-q-s", "formula": all_q_to_s, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "all-u-t", "formula": all_u_to_t, "rule": "premise", "premise_index": 3, "from": []},
            {"id": "open-w", "formula": atom("Q", "w"), "rule": "exists_assumption",
             "witness": "w", "scope": "scope-w", "from": ["exists-q"]},
            {"id": "q-s-instance", "formula": {"implies": [atom("Q", "w"), atom("S", "w")]},
             "rule": "forall_elim", "individual": "w", "from": ["all-q-s"]},
            {"id": "derive-s", "formula": atom("S", "w"), "rule": "modus_ponens",
             "from": ["q-s-instance", "open-w"]},
            {"id": "pack-s", "formula": exists_s, "rule": "exists_intro",
             "individual": "w", "from": ["derive-s"]},
            {"id": "close-w", "formula": exists_s, "rule": "exists_elim",
             "discharge": "scope-w", "from": ["exists-q", "pack-s"]},
            {"id": "open-v", "formula": atom("U", "v"), "rule": "exists_assumption",
             "witness": "v", "scope": "scope-v", "from": ["exists-u"]},
            {"id": "u-t-instance", "formula": {"implies": [atom("U", "v"), atom("T", "v")]},
             "rule": "forall_elim", "individual": "v", "from": ["all-u-t"]},
            {"id": "derive-t", "formula": atom("T", "v"), "rule": "modus_ponens",
             "from": ["u-t-instance", "open-v"]},
            {"id": "pack-t", "formula": exists_t, "rule": "exists_intro",
             "individual": "v", "from": ["derive-t"]},
            {"id": "close-v", "formula": exists_t, "rule": "exists_elim",
             "discharge": "scope-v", "from": ["exists-u", "pack-t"]},
            {"id": "combine", "formula": conclusion, "rule": "and_intro",
             "from": ["close-w", "close-v"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The first branch's witness and local lines must not be visible in branch two.
        stale_witness = {"steps": [dict(step) for step in steps]}
        stale_witness["steps"][9]["from"] = ["exists-u", "open-w"]
        passed, reason = _verify_predicate_proof(expected, stale_witness)
        self.assertFalse(passed, "a discharged witness assumption was reused in a sibling branch")

        stale_branch_line = {"steps": [dict(step) for step in steps]}
        stale_branch_line["steps"][9]["from"] = ["exists-u", "derive-s"]
        passed, reason = _verify_predicate_proof(expected, stale_branch_line)
        self.assertFalse(passed, "a proof line from a closed sibling branch remained accessible")

        # Witness names remain globally unavailable after discharge.
        reused_name = {"steps": [dict(step) for step in steps]}
        reused_name["steps"][9]["witness"] = "w"
        reused_name["steps"][9]["formula"] = atom("U", "w")
        reused_name["steps"][10]["formula"] = {"implies": [atom("U", "w"), atom("T", "w")]}
        reused_name["steps"][10]["individual"] = "w"
        reused_name["steps"][11]["formula"] = atom("T", "w")
        reused_name["steps"][12]["individual"] = "w"
        reused_name["steps"][13]["formula"] = exists_t
        passed, reason = _verify_predicate_proof(expected, reused_name)
        self.assertFalse(passed, "a witness name was reused after its earlier scope had closed")


    def test_nested_disjunction_branches_remerge_inside_existential_witness_scope(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda predicate, *terms: {"atom": {"predicate": predicate, "args": list(terms)}}
        exists_t = {"exists": {"var": "x", "formula": atom("T", "x")}}
        outer_cases = {"or": [atom("A", "a"), atom("B", "a")]}
        inner_cases = {"or": [atom("C", "a"), atom("D", "a")]}
        c_to_r = {"implies": [atom("C", "a"), atom("R", "a")]}
        d_to_r = {"implies": [atom("D", "a"), atom("R", "a")]}
        b_to_r = {"implies": [atom("B", "a"), atom("R", "a")]}
        inner_result = {"implies": [atom("A", "a"), atom("R", "a")]}
        outer_left_result = inner_result
        outer_right_result = b_to_r
        result = atom("R", "a")
        expected = {
            "domain": ["a"],
            "predicates": {"T": ["a"], "A": ["a"], "B": [], "C": ["a"], "D": [], "R": ["a"]},
            "premises": [exists_t, outer_cases, inner_cases, c_to_r, d_to_r, b_to_r],
            "conclusion": result,
        }
        steps = [
            {"id": "exists-premise", "formula": exists_t, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "outer-cases-premise", "formula": outer_cases, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "inner-cases-premise", "formula": inner_cases, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "c-to-r-premise", "formula": c_to_r, "rule": "premise", "premise_index": 3, "from": []},
            {"id": "d-to-r-premise", "formula": d_to_r, "rule": "premise", "premise_index": 4, "from": []},
            {"id": "b-to-r-premise", "formula": b_to_r, "rule": "premise", "premise_index": 5, "from": []},
            {"id": "open-witness", "formula": atom("T", "w"), "rule": "exists_assumption",
             "witness": "w", "scope": "witness-scope", "from": ["exists-premise"]},
            {"id": "assume-a", "formula": atom("A", "a"), "rule": "assumption",
             "scope": "outer-left", "from": []},
            {"id": "assume-c", "formula": atom("C", "a"), "rule": "assumption",
             "scope": "inner-c", "from": []},
            {"id": "derive-r-c", "formula": result, "rule": "modus_ponens",
             "from": ["c-to-r-premise", "assume-c"]},
            {"id": "close-c", "formula": {"implies": [atom("C", "a"), result]},
             "rule": "implication_intro", "discharge": "inner-c", "from": ["assume-c", "derive-r-c"]},
            {"id": "assume-d", "formula": atom("D", "a"), "rule": "assumption",
             "scope": "inner-d", "from": []},
            {"id": "derive-r-d", "formula": result, "rule": "modus_ponens",
             "from": ["d-to-r-premise", "assume-d"]},
            {"id": "close-d", "formula": {"implies": [atom("D", "a"), result]},
             "rule": "implication_intro", "discharge": "inner-d", "from": ["assume-d", "derive-r-d"]},
            {"id": "inner-remerge", "formula": result, "rule": "or_elim",
             "from": ["inner-cases-premise", "close-c", "close-d"]},
            {"id": "close-a", "formula": inner_result, "rule": "implication_intro",
             "discharge": "outer-left", "from": ["assume-a", "inner-remerge"]},
            {"id": "assume-b", "formula": atom("B", "a"), "rule": "assumption",
             "scope": "outer-right", "from": []},
            {"id": "derive-r-b", "formula": result, "rule": "modus_ponens",
             "from": ["b-to-r-premise", "assume-b"]},
            {"id": "close-b", "formula": outer_right_result, "rule": "implication_intro",
             "discharge": "outer-right", "from": ["assume-b", "derive-r-b"]},
            {"id": "outer-remerge", "formula": result, "rule": "or_elim",
             "from": ["outer-cases-premise", "close-a", "close-b"]},
            {"id": "close-witness", "formula": result, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["exists-premise", "outer-remerge"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The inner C/D branches must both close before A can be discharged.
        premature_outer_close = {"steps": [dict(step) for step in steps]}
        premature_outer_close["steps"][15]["from"] = ["assume-a", "derive-r-c"]
        passed, reason = _verify_predicate_proof(expected, premature_outer_close)
        self.assertFalse(passed, "outer A branch closed using a still-scoped inner C branch line")

        # A line from the closed inner case split cannot be reused in the sibling B branch.
        stale_inner_line = {"steps": [dict(step) for step in steps]}
        stale_inner_line["steps"][17]["from"] = ["b-to-r-premise", "derive-r-c"]
        passed, reason = _verify_predicate_proof(expected, stale_inner_line)
        self.assertFalse(passed, "closed inner-branch derivation remained visible in sibling branch")

        # The existential witness scope must remain open until both case splits remerge.
        premature_witness_close = {"steps": [dict(step) for step in steps]}
        premature_witness_close["steps"][20]["from"] = ["exists-premise", "inner-remerge"]
        passed, reason = _verify_predicate_proof(expected, premature_witness_close)
        self.assertFalse(passed, "existential witness closed before outer disjunction remerged")


    def test_reductio_remerges_disjunction_branches_inside_existential_witness_scope(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda predicate, *terms: {"atom": {"predicate": predicate, "args": list(terms)}}
        exists_t = {"exists": {"var": "x", "formula": atom("T", "x")}}
        disjunction = {"or": [atom("A", "a"), atom("B", "a")]}
        a_to_r = {"implies": [atom("A", "a"), atom("R", "a")]}
        b_to_r = {"implies": [atom("B", "a"), atom("R", "a")]}
        result = atom("R", "a")
        negated_result = {"not": result}
        expected = {
            "domain": ["a"],
            "predicates": {"T": ["a"], "A": ["a"], "B": [], "R": ["a"]},
            "premises": [exists_t, disjunction, a_to_r, b_to_r],
            "conclusion": result,
        }
        steps = [
            {"id": "exists-premise", "formula": exists_t, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "or-premise", "formula": disjunction, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "a-imp-premise", "formula": a_to_r, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "b-imp-premise", "formula": b_to_r, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "open-witness", "formula": atom("T", "w"), "rule": "exists_assumption",
             "witness": "w", "scope": "witness-scope", "from": ["exists-premise"]},
            {"id": "assume-not-r", "formula": negated_result, "rule": "assumption",
             "scope": "reductio-scope", "from": []},
            {"id": "assume-a", "formula": atom("A", "a"), "rule": "assumption",
             "scope": "a-branch", "from": []},
            {"id": "derive-r-a", "formula": result, "rule": "modus_ponens",
             "from": ["a-imp-premise", "assume-a"]},
            {"id": "close-a", "formula": a_to_r, "rule": "implication_intro",
             "discharge": "a-branch", "from": ["assume-a", "derive-r-a"]},
            {"id": "assume-b", "formula": atom("B", "a"), "rule": "assumption",
             "scope": "b-branch", "from": []},
            {"id": "derive-r-b", "formula": result, "rule": "modus_ponens",
             "from": ["b-imp-premise", "assume-b"]},
            {"id": "close-b", "formula": b_to_r, "rule": "implication_intro",
             "discharge": "b-branch", "from": ["assume-b", "derive-r-b"]},
            {"id": "remerge-cases", "formula": result, "rule": "or_elim",
             "from": ["or-premise", "close-a", "close-b"]},
            {"id": "derive-contradiction", "formula": {"false": True}, "rule": "contradiction",
             "from": ["remerge-cases", "assume-not-r"]},
            {"id": "close-reductio", "formula": result, "rule": "proof_by_contradiction",
             "discharge": "reductio-scope", "from": ["derive-contradiction"]},
            {"id": "close-witness", "formula": result, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["exists-premise", "close-reductio"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The witness scope cannot be discharged while the reductio assumption is active.
        premature_witness = {"steps": [dict(step) for step in steps]}
        premature_witness["steps"][14]["discharge"] = "witness-scope"
        passed, reason = _verify_predicate_proof(expected, premature_witness)
        self.assertFalse(passed, "existential witness was discharged before the inner reductio")

        # The reductio must close its own assumption, not the enclosing witness.
        wrong_reductio = {"steps": [dict(step) for step in steps]}
        wrong_reductio["steps"][14]["discharge"] = "witness-scope"
        passed, reason = _verify_predicate_proof(expected, wrong_reductio)
        self.assertFalse(passed, "reductio discharged an existential witness scope")

        # The final result cannot expose the existential witness.
        witness_leak = {"steps": [dict(step) for step in steps]}
        witness_leak["steps"][15]["formula"] = atom("R", "w")
        passed, reason = _verify_predicate_proof(expected, witness_leak)
        self.assertFalse(passed, "existential witness leaked through reductio and existential elimination")


    def test_nested_reductio_inside_outer_reductio_under_existential_witness(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda predicate, *terms: {"atom": {"predicate": predicate, "args": list(terms)}}
        exists_t = {"exists": {"var": "x", "formula": atom("T", "x")}}
        fact_r = atom("R", "a")
        fact_s = atom("S", "a")
        not_r = {"not": fact_r}
        not_s = {"not": fact_s}
        expected = {
            "domain": ["a"],
            "predicates": {"T": ["a"], "R": ["a"], "S": ["a"]},
            "premises": [exists_t, fact_r, fact_s],
            "conclusion": fact_r,
        }
        steps = [
            {"id": "exists-premise", "formula": exists_t, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "r-premise", "formula": fact_r, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "s-premise", "formula": fact_s, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "open-witness", "formula": atom("T", "w"), "rule": "exists_assumption",
             "witness": "w", "scope": "witness-scope", "from": ["exists-premise"]},
            {"id": "assume-not-r", "formula": not_r, "rule": "assumption",
             "scope": "outer-reductio", "from": []},
            {"id": "assume-not-s", "formula": not_s, "rule": "assumption",
             "scope": "inner-reductio", "from": []},
            {"id": "inner-contradiction", "formula": {"false": True}, "rule": "contradiction",
             "from": ["s-premise", "assume-not-s"]},
            {"id": "close-inner-reductio", "formula": fact_s,
             "rule": "proof_by_contradiction", "discharge": "inner-reductio",
             "from": ["inner-contradiction"]},
            {"id": "outer-contradiction", "formula": {"false": True}, "rule": "contradiction",
             "from": ["r-premise", "assume-not-r"]},
            {"id": "close-outer-reductio", "formula": fact_r,
             "rule": "proof_by_contradiction", "discharge": "outer-reductio",
             "from": ["outer-contradiction"]},
            {"id": "close-witness", "formula": fact_r, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["exists-premise", "close-outer-reductio"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The outer reductio cannot close while the inner reductio assumption is active.
        premature_outer = {"steps": [dict(step) for step in steps]}
        premature_outer["steps"][7]["discharge"] = "outer-reductio"
        passed, reason = _verify_predicate_proof(expected, premature_outer)
        self.assertFalse(passed, "outer reductio discharged before the inner reductio")

        # A discharged inner assumption must not be referenceable by the outer proof.
        leaked_inner_assumption = {"steps": [dict(step) for step in steps]}
        leaked_inner_assumption["steps"][8]["from"] = ["r-premise", "assume-not-s"]
        passed, reason = _verify_predicate_proof(expected, leaked_inner_assumption)
        self.assertFalse(passed, "closed inner reductio assumption leaked into outer contradiction")
        self.assertIn("outside the active assumption scopes", reason)

        # The enclosing witness remains active until both reductio scopes have closed.
        premature_witness = {"steps": [dict(step) for step in steps]}
        premature_witness["steps"][9]["discharge"] = "witness-scope"
        passed, reason = _verify_predicate_proof(expected, premature_witness)
        self.assertFalse(passed, "existential witness closed before outer reductio")


    def test_nested_existential_introduction_and_elimination_inside_reductio_and_outer_witness(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda predicate, *terms: {"atom": {"predicate": predicate, "args": list(terms)}}
        exists_t = {"exists": {"var": "x", "formula": atom("T", "x")}}
        exists_u = {"exists": {"var": "y", "formula": atom("U", "y")}}
        exists_p = {"exists": {"var": "z", "formula": atom("P", "z")}}
        universal_rule = {"forall": {"var": "y", "formula": {
            "implies": [atom("U", "y"), atom("P", "y")]
        }}}
        negated_goal = {"not": exists_p}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"T": ["a"], "U": ["b"], "P": ["b"]},
            "premises": [exists_t, exists_u, universal_rule],
            "conclusion": exists_p,
        }
        steps = [
            {"id": "exists-t-premise", "formula": exists_t, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "exists-u-premise", "formula": exists_u, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "universal-rule-premise", "formula": universal_rule, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "open-outer-witness", "formula": atom("T", "w1"),
             "rule": "exists_assumption", "witness": "w1", "scope": "outer-witness",
             "from": ["exists-t-premise"]},
            {"id": "assume-not-goal", "formula": negated_goal, "rule": "assumption",
             "scope": "outer-reductio", "from": []},
            {"id": "open-inner-witness", "formula": atom("U", "w2"),
             "rule": "exists_assumption", "witness": "w2", "scope": "inner-witness",
             "from": ["exists-u-premise"]},
            {"id": "instantiate-rule", "formula": {"implies": [
                atom("U", "w2"), atom("P", "w2")
            ]}, "rule": "forall_elim", "individual": "w2",
             "from": ["universal-rule-premise"]},
            {"id": "derive-p-w2", "formula": atom("P", "w2"),
             "rule": "modus_ponens", "from": ["instantiate-rule", "open-inner-witness"]},
            {"id": "introduce-exists-p", "formula": exists_p, "rule": "exists_intro",
             "individual": "w2", "from": ["derive-p-w2"]},
            {"id": "close-inner-witness", "formula": exists_p, "rule": "exists_elim",
             "discharge": "inner-witness", "from": ["exists-u-premise", "introduce-exists-p"]},
            {"id": "derive-contradiction", "formula": {"false": True}, "rule": "contradiction",
             "from": ["close-inner-witness", "assume-not-goal"]},
            {"id": "close-outer-reductio", "formula": exists_p,
             "rule": "proof_by_contradiction", "discharge": "outer-reductio",
             "from": ["derive-contradiction"]},
            {"id": "close-outer-witness", "formula": exists_p, "rule": "exists_elim",
             "discharge": "outer-witness", "from": ["exists-t-premise", "close-outer-reductio"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The inner existential witness must close before the reductio assumption.
        wrong_inner_discharge = {"steps": [dict(step) for step in steps]}
        wrong_inner_discharge["steps"][9]["discharge"] = "outer-reductio"
        passed, reason = _verify_predicate_proof(expected, wrong_inner_discharge)
        self.assertFalse(passed, "inner existential elimination discharged the reductio assumption")
        self.assertIn("invalid 'exists_elim' derivation", reason)

        # Once the inner witness is discharged, its local derivation cannot be reused.
        leaked_inner_witness = {"steps": [dict(step) for step in steps]}
        leaked_inner_witness["steps"][10]["from"] = ["introduce-exists-p", "assume-not-goal"]
        passed, reason = _verify_predicate_proof(expected, leaked_inner_witness)
        self.assertFalse(passed, "inner witness-dependent line leaked into the contradiction")
        self.assertIn("outside the active assumption scopes", reason)

        # The outer witness cannot close while the reductio assumption remains active.
        premature_outer_discharge = {"steps": [dict(step) for step in steps]}
        premature_outer_discharge["steps"][11]["discharge"] = "outer-witness"
        passed, reason = _verify_predicate_proof(expected, premature_outer_discharge)
        self.assertFalse(passed, "outer existential witness closed before reductio")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)

        # The outer witness remains globally unavailable after its scope is closed.
        reused_outer_witness = {"steps": [dict(step) for step in steps]}
        reused_outer_witness["steps"][12]["formula"] = atom("T", "w1")
        passed, reason = _verify_predicate_proof(expected, reused_outer_witness)
        self.assertFalse(passed, "outer witness leaked into the final conclusion")


    def test_two_existential_witnesses_nested_reductio_and_capture_avoiding_equality(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda name, *terms: {
            "atom": {"predicate": name, "args": list(terms)}
        }
        exists_t = {"exists": {"var": "x", "formula": atom("T", "x")}}
        exists_u = {"exists": {"var": "y", "formula": atom("U", "y")}}
        all_equal = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        source_rule = {"forall": {"var": "w2", "formula": {
            "implies": [atom("S", "w2"), atom("R", "a", "w2")]
        }}}
        rewritten_rule = {"forall": {"var": "_origin_alpha_0", "formula": {
            "implies": [
                atom("S", "_origin_alpha_0"),
                atom("R", "w2", "_origin_alpha_0"),
            ]
        }}}
        fact_s = atom("S", "b")
        target = atom("R", "w2", "b")
        goal = {"exists": {"var": "z", "formula": atom("R", "z", "b")}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"T": ["a"], "U": ["b"], "S": ["b"]},
            "relations": {"R": [["a", "b"]]},
            "premises": [exists_t, exists_u, all_equal, source_rule, fact_s],
            "conclusion": goal,
        }
        steps = [
            {"id": "exists-t", "formula": exists_t, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "exists-u", "formula": exists_u, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "all-equal", "formula": all_equal, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "source-rule", "formula": source_rule, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "fact-s", "formula": fact_s, "rule": "premise",
             "premise_index": 4, "from": []},
            {"id": "open-w1", "formula": atom("T", "w1"),
             "rule": "exists_assumption", "witness": "w1",
             "scope": "outer-witness", "from": ["exists-t"]},
            {"id": "open-w2", "formula": atom("U", "w2"),
             "rule": "exists_assumption", "witness": "w2",
             "scope": "inner-witness", "from": ["exists-u"]},
            {"id": "assume-not-goal", "formula": {"not": goal},
             "rule": "assumption", "scope": "outer-reductio", "from": []},
            {"id": "assume-not-target", "formula": {"not": target},
             "rule": "assumption", "scope": "inner-reductio", "from": []},
            {"id": "eq-first", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["a", "v"]}}},
             "rule": "forall_elim", "individual": "a", "from": ["all-equal"]},
            {"id": "eq-witness", "formula": {"equals": ["a", "w2"]},
             "rule": "forall_elim", "individual": "w2", "from": ["eq-first"]},
            {"id": "capture-avoiding-rewrite", "formula": rewritten_rule,
             "rule": "equality_elim", "from": ["eq-witness", "source-rule"]},
            {"id": "instantiate-rewritten", "formula": {
                "implies": [fact_s, target]
            }, "rule": "forall_elim", "individual": "b",
             "from": ["capture-avoiding-rewrite"]},
            {"id": "derive-target", "formula": target, "rule": "modus_ponens",
             "from": ["instantiate-rewritten", "fact-s"]},
            {"id": "inner-contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["derive-target", "assume-not-target"]},
            {"id": "close-inner-reductio", "formula": target,
             "rule": "proof_by_contradiction", "discharge": "inner-reductio",
             "from": ["inner-contradiction"]},
            {"id": "introduce-goal", "formula": goal, "rule": "exists_intro",
             "individual": "w2", "from": ["close-inner-reductio"]},
            {"id": "outer-contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["introduce-goal", "assume-not-goal"]},
            {"id": "close-outer-reductio", "formula": goal,
             "rule": "proof_by_contradiction", "discharge": "outer-reductio",
             "from": ["outer-contradiction"]},
            {"id": "close-w2", "formula": goal, "rule": "exists_elim",
             "discharge": "inner-witness", "from": ["exists-u", "close-outer-reductio"]},
            {"id": "close-w1", "formula": goal, "rule": "exists_elim",
             "discharge": "outer-witness", "from": ["exists-t", "close-w2"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The replacement witness must not be captured by the source's w2 binder.
        captured = {"steps": [dict(step) for step in steps]}
        captured["steps"][11]["formula"] = {"forall": {"var": "w2", "formula": {
            "implies": [atom("S", "w2"), atom("R", "w2", "w2")]
        }}}
        passed, reason = _verify_predicate_proof(expected, captured)
        self.assertFalse(passed, "equality substitution captured the active existential witness")
        self.assertIn("invalid 'equality_elim' derivation", reason)

        # The inner reductio cannot discharge the enclosing witness instead.
        wrong_nested_discharge = {"steps": [dict(step) for step in steps]}
        wrong_nested_discharge["steps"][15]["discharge"] = "inner-witness"
        passed, reason = _verify_predicate_proof(expected, wrong_nested_discharge)
        self.assertFalse(passed, "inner reductio discharged an existential witness")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)

        # A closed witness-dependent derivation cannot be reused by the outer branch.
        stale_witness_line = {"steps": [dict(step) for step in steps]}
        stale_witness_line["steps"][20]["from"] = ["exists-t", "derive-target"]
        passed, reason = _verify_predicate_proof(expected, stale_witness_line)
        self.assertFalse(passed, "inner witness-dependent line survived existential discharge")
        self.assertIn("outside the active assumption scopes", reason)

        # The final existential result must not expose either temporary witness.
        leaked_witness = {"steps": [dict(step) for step in steps]}
        leaked_witness["steps"][19]["formula"] = {
            "exists": {"var": "z", "formula": atom("R", "z", "w2")}
        }
        passed, reason = _verify_predicate_proof(expected, leaked_witness)
        self.assertFalse(passed, "temporary witness leaked into the existential result")


    def test_chained_equalities_inside_nested_witness_reductio_reserve_alpha_names(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda name, *terms: {
            "atom": {"predicate": name, "args": list(terms)}
        }
        exists_t = {"exists": {"var": "x", "formula": atom("T", "x")}}
        exists_u = {"exists": {"var": "y", "formula": atom("U", "y")}}
        all_equal = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        source_rule = {"forall": {"var": "w2", "formula": {
            "implies": [atom("S", "w2"), atom("R", "a", "w2")]
        }}}
        after_first = {"forall": {"var": "w2", "formula": {
            "implies": [atom("S", "w2"), atom("R", "b", "w2")]
        }}}
        after_second = {"forall": {"var": "_origin_alpha_0", "formula": {
            "implies": [
                atom("S", "_origin_alpha_0"),
                atom("R", "w2", "_origin_alpha_0"),
            ]
        }}}
        fact_s = atom("S", "b")
        target = atom("R", "w2", "b")
        goal = {"exists": {"var": "z", "formula": atom("R", "z", "b")}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"T": ["a"], "U": ["b"], "S": ["b"]},
            "relations": {"R": [["a", "b"]]},
            "premises": [exists_t, exists_u, all_equal, source_rule, fact_s],
            "conclusion": goal,
        }
        steps = [
            {"id": "exists-t", "formula": exists_t, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "exists-u", "formula": exists_u, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "all-equal", "formula": all_equal, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "source-rule", "formula": source_rule, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "fact-s", "formula": fact_s, "rule": "premise",
             "premise_index": 4, "from": []},
            {"id": "open-w1", "formula": atom("T", "w1"),
             "rule": "exists_assumption", "witness": "w1",
             "scope": "outer-witness", "from": ["exists-t"]},
            {"id": "open-w2", "formula": atom("U", "w2"),
             "rule": "exists_assumption", "witness": "w2",
             "scope": "inner-witness", "from": ["exists-u"]},
            {"id": "assume-not-goal", "formula": {"not": goal},
             "rule": "assumption", "scope": "outer-reductio", "from": []},
            {"id": "assume-not-target", "formula": {"not": target},
             "rule": "assumption", "scope": "inner-reductio", "from": []},
            {"id": "eq-a-first", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["a", "v"]}}},
             "rule": "forall_elim", "individual": "a", "from": ["all-equal"]},
            {"id": "eq-a-b", "formula": {"equals": ["a", "b"]},
             "rule": "forall_elim", "individual": "b", "from": ["eq-a-first"]},
            {"id": "rewrite-a-to-b", "formula": after_first,
             "rule": "equality_elim", "from": ["eq-a-b", "source-rule"]},
            {"id": "eq-b-first", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["b", "v"]}}},
             "rule": "forall_elim", "individual": "b", "from": ["all-equal"]},
            {"id": "eq-b-w2", "formula": {"equals": ["b", "w2"]},
             "rule": "forall_elim", "individual": "w2", "from": ["eq-b-first"]},
            {"id": "rewrite-b-to-w2", "formula": after_second,
             "rule": "equality_elim", "from": ["eq-b-w2", "rewrite-a-to-b"]},
            {"id": "instantiate-rewritten", "formula": {
                "implies": [fact_s, target]
            }, "rule": "forall_elim", "individual": "b",
             "from": ["rewrite-b-to-w2"]},
            {"id": "derive-target", "formula": target, "rule": "modus_ponens",
             "from": ["instantiate-rewritten", "fact-s"]},
            {"id": "inner-contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["derive-target", "assume-not-target"]},
            {"id": "close-inner-reductio", "formula": target,
             "rule": "proof_by_contradiction", "discharge": "inner-reductio",
             "from": ["inner-contradiction"]},
            {"id": "introduce-goal", "formula": goal, "rule": "exists_intro",
             "individual": "w2", "from": ["close-inner-reductio"]},
            {"id": "outer-contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["introduce-goal", "assume-not-goal"]},
            {"id": "close-outer-reductio", "formula": goal,
             "rule": "proof_by_contradiction", "discharge": "outer-reductio",
             "from": ["outer-contradiction"]},
            {"id": "close-w2", "formula": goal, "rule": "exists_elim",
             "discharge": "inner-witness", "from": ["exists-u", "close-outer-reductio"]},
            {"id": "close-w1", "formula": goal, "rule": "exists_elim",
             "discharge": "outer-witness", "from": ["exists-t", "close-w2"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The second substitution must alpha-rename the w2 binder. Without
        # that rename, the free witness inserted by b = w2 becomes captured.
        captured = {"steps": [dict(step) for step in steps]}
        captured["steps"][14]["formula"] = {"forall": {"var": "w2", "formula": {
            "implies": [atom("S", "w2"), atom("R", "w2", "w2")]
        }}}
        passed, reason = _verify_predicate_proof(expected, captured)
        self.assertFalse(passed, "second equality substitution captured the active witness")
        self.assertIn("invalid 'equality_elim' derivation", reason)

        # Skipping the second equality stage must not prove the requested target.
        skipped_stage = {"steps": [dict(step) for step in steps]}
        skipped_stage["steps"][15]["from"] = ["rewrite-a-to-b"]
        passed, reason = _verify_predicate_proof(expected, skipped_stage)
        self.assertFalse(passed, "proof skipped the equality stage needed to replace b by w2")
        self.assertIn("invalid 'forall_elim' derivation", reason)

        # Neither nested reductio may close an existential witness scope.
        wrong_discharge = {"steps": [dict(step) for step in steps]}
        wrong_discharge["steps"][18]["discharge"] = "inner-witness"
        passed, reason = _verify_predicate_proof(expected, wrong_discharge)
        self.assertFalse(passed, "inner reductio discharged the existential witness")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)

        # The final theorem cannot retain either temporary witness.
        leaked = {"steps": [dict(step) for step in steps]}
        leaked["steps"][22]["formula"] = {
            "exists": {"var": "z", "formula": atom("R", "z", "w2")}
        }
        passed, reason = _verify_predicate_proof(expected, leaked)
        self.assertFalse(passed, "temporary witness leaked into the final theorem")



    def test_equality_symmetry_and_transitivity_are_branch_local_until_disjunction_remerge(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda predicate, *terms: {
            "atom": {"predicate": predicate, "args": list(terms)}
        }
        ab = {"equals": ["a", "b"]}
        bc = {"equals": ["b", "c"]}
        cases = {"or": [atom("X", "a"), atom("Y", "a")]}
        x_to_rb = {"implies": [atom("X", "a"), atom("R", "b")]}
        y_to_rc = {"implies": [atom("Y", "a"), atom("R", "c")]}
        ra, rb, rc = atom("R", "a"), atom("R", "b"), atom("R", "c")
        ac = {"equals": ["a", "c"]}
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {"X": ["a"], "Y": ["a"], "R": ["c"]},
            "relations": {},
            "premises": [ab, bc, cases, x_to_rb, y_to_rc],
            "conclusion": rc,
        }
        steps = [
            {"id": "ab-premise", "formula": ab, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "bc-premise", "formula": bc, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "cases-premise", "formula": cases, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "x-to-rb-premise", "formula": x_to_rb, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "y-to-rc-premise", "formula": y_to_rc, "rule": "premise",
             "premise_index": 4, "from": []},
            {"id": "assume-x", "formula": atom("X", "a"), "rule": "assumption",
             "scope": "x-branch", "from": []},
            {"id": "derive-rb", "formula": rb, "rule": "modus_ponens",
             "from": ["x-to-rb-premise", "assume-x"]},
            # Equality substitution is bidirectional: from a=b and R(b), infer R(a).
            {"id": "derive-ra-by-symmetry", "formula": ra, "rule": "equality_elim",
             "from": ["ab-premise", "derive-rb"]},
            # Replace b by c in a=b, using b=c, to establish transitivity a=c.
            {"id": "derive-transitivity", "formula": ac, "rule": "equality_elim",
             "from": ["bc-premise", "ab-premise"]},
            {"id": "rewrite-ra-to-rc", "formula": rc, "rule": "equality_elim",
             "from": ["derive-transitivity", "derive-ra-by-symmetry"]},
            {"id": "close-x", "formula": {"implies": [atom("X", "a"), rc]},
             "rule": "implication_intro", "discharge": "x-branch",
             "from": ["assume-x", "rewrite-ra-to-rc"]},
            {"id": "assume-y", "formula": atom("Y", "a"), "rule": "assumption",
             "scope": "y-branch", "from": []},
            {"id": "derive-rc-y", "formula": rc, "rule": "modus_ponens",
             "from": ["y-to-rc-premise", "assume-y"]},
            {"id": "close-y", "formula": {"implies": [atom("Y", "a"), rc]},
             "rule": "implication_intro", "discharge": "y-branch",
             "from": ["assume-y", "derive-rc-y"]},
            {"id": "remerge", "formula": rc, "rule": "or_elim",
             "from": ["cases-premise", "close-x", "close-y"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # Equality-derived facts and rewritten formulas from X cannot cross
        # into the sibling Y branch before the disjunction is remerged.
        cross_branch_leak = {"steps": [dict(step) for step in steps]}
        cross_branch_leak["steps"][12]["from"] = ["y-to-rc-premise", "rewrite-ra-to-rc"]
        passed, reason = _verify_predicate_proof(expected, cross_branch_leak)
        self.assertFalse(passed, "an equality rewrite from the closed X branch leaked into Y")
        self.assertIn("outside the active assumption scopes", reason)

        # Transitivity must use the second equality as the replacement license;
        # an unrelated equality cannot manufacture a=c.
        wrong_transitivity = {"steps": [dict(step) for step in steps]}
        wrong_transitivity["steps"][8]["from"] = ["ab-premise", "derive-ra-by-symmetry"]
        passed, reason = _verify_predicate_proof(expected, wrong_transitivity)
        self.assertFalse(passed, "equality elimination accepted a non-transitive rewrite")
        self.assertIn("invalid 'equality_elim' derivation", reason)



    def test_existential_disjunction_branches_generalize_after_equality_removes_witness(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda predicate, *terms: {
            "atom": {"predicate": predicate, "args": list(terms)}
        }
        disjunctive_existential = {"exists": {"var": "x", "formula": {
            "or": [atom("P", "x"), atom("Q", "x")]
        }}}
        p_implies_r = {"forall": {"var": "x", "formula": {
            "implies": [atom("P", "x"), atom("R", "x")]
        }}}
        q_implies_r = {"forall": {"var": "x", "formula": {
            "implies": [atom("Q", "x"), atom("R", "x")]
        }}}
        universal_equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        witness_disjunction = {"or": [atom("P", "w"), atom("Q", "w")]}
        witness_equality = {"equals": ["w", "c"]}
        rw, rc = atom("R", "w"), atom("R", "c")
        universal_r = {"forall": {"var": "y", "formula": atom("R", "y")}}
        expected = {
            "domain": ["a", "c"],
            "predicates": {"P": ["a"], "Q": ["a"], "R": ["a", "c"]},
            "premises": [disjunctive_existential, p_implies_r, q_implies_r, universal_equality],
            "conclusion": universal_r,
        }
        steps = [
            {"id": "exists-premise", "formula": disjunctive_existential,
             "rule": "premise", "premise_index": 0, "from": []},
            {"id": "p-universal", "formula": p_implies_r,
             "rule": "premise", "premise_index": 1, "from": []},
            {"id": "q-universal", "formula": q_implies_r,
             "rule": "premise", "premise_index": 2, "from": []},
            {"id": "all-equal", "formula": universal_equality,
             "rule": "premise", "premise_index": 3, "from": []},
            {"id": "open-witness", "formula": witness_disjunction,
             "rule": "exists_assumption", "witness": "w", "scope": "witness-scope",
             "from": ["exists-premise"]},
            {"id": "eq-first", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["w", "v"]}}},
             "rule": "forall_elim", "individual": "w", "from": ["all-equal"]},
            {"id": "w-equals-c", "formula": witness_equality,
             "rule": "forall_elim", "individual": "c", "from": ["eq-first"]},
            {"id": "assume-p", "formula": atom("P", "w"), "rule": "assumption",
             "scope": "p-branch", "from": []},
            {"id": "p-imp-at-w", "formula": {"implies": [atom("P", "w"), rw]},
             "rule": "forall_elim", "individual": "w", "from": ["p-universal"]},
            {"id": "derive-rw-p", "formula": rw, "rule": "modus_ponens",
             "from": ["p-imp-at-w", "assume-p"]},
            {"id": "rewrite-r-c-p", "formula": rc, "rule": "equality_elim",
             "from": ["w-equals-c", "derive-rw-p"]},
            {"id": "generalize-p", "formula": universal_r, "rule": "forall_intro",
             "individual": "c", "variable": "y", "from": ["rewrite-r-c-p"]},
            {"id": "close-p", "formula": {"implies": [atom("P", "w"), universal_r]},
             "rule": "implication_intro", "discharge": "p-branch",
             "from": ["assume-p", "generalize-p"]},
            {"id": "assume-q", "formula": atom("Q", "w"), "rule": "assumption",
             "scope": "q-branch", "from": []},
            {"id": "q-imp-at-w", "formula": {"implies": [atom("Q", "w"), rw]},
             "rule": "forall_elim", "individual": "w", "from": ["q-universal"]},
            {"id": "derive-rw-q", "formula": rw, "rule": "modus_ponens",
             "from": ["q-imp-at-w", "assume-q"]},
            {"id": "rewrite-r-c-q", "formula": rc, "rule": "equality_elim",
             "from": ["w-equals-c", "derive-rw-q"]},
            {"id": "generalize-q", "formula": universal_r, "rule": "forall_intro",
             "individual": "c", "variable": "y", "from": ["rewrite-r-c-q"]},
            {"id": "close-q", "formula": {"implies": [atom("Q", "w"), universal_r]},
             "rule": "implication_intro", "discharge": "q-branch",
             "from": ["assume-q", "generalize-q"]},
            {"id": "remerge", "formula": universal_r, "rule": "or_elim",
             "from": ["open-witness", "close-p", "close-q"]},
            {"id": "close-witness", "formula": universal_r, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["exists-premise", "remerge"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # A universal generalization over the temporary witness itself is forbidden.
        witness_generalization = {"steps": [dict(step) for step in steps]}
        witness_generalization["steps"][11] = {
            "id": "generalize-p", "formula": universal_r, "rule": "forall_intro",
            "individual": "w", "variable": "y", "from": ["derive-rw-p"]
        }
        passed, reason = _verify_predicate_proof(expected, witness_generalization)
        self.assertFalse(passed, "forall_intro generalized an active existential witness")
        self.assertIn("invalid 'forall_intro' derivation", reason)

        # A result established in the P branch cannot be reused in the Q branch.
        cross_branch_reuse = {"steps": [dict(step) for step in steps]}
        cross_branch_reuse["steps"][16]["from"] = ["w-equals-c", "derive-rw-p"]
        passed, reason = _verify_predicate_proof(expected, cross_branch_reuse)
        self.assertFalse(passed, "P-branch derivation leaked into the Q branch")
        self.assertIn("outside the active assumption scopes", reason)


    def test_nested_existential_introduction_alpha_renames_witness_binder_before_discharge(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda predicate, *terms: {
            "atom": {"predicate": predicate, "args": list(terms)}
        }
        existential_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        universal_rule = {"forall": {"var": "x", "formula": {
            "forall": {"var": "y", "formula": {
                "implies": [atom("P", "x"), atom("R", "x", "y")]
            }}
        }}}
        witness_p = atom("P", "w")
        implication_at_w = {"forall": {"var": "y", "formula": {
            "implies": [atom("P", "w"), atom("R", "w", "y")]
        }}}
        implication_at_c = {"implies": [witness_p, atom("R", "w", "c")]}
        inner_existential = {"exists": {"var": "_origin_alpha_0", "formula": atom("R", "w", "_origin_alpha_0")}}
        # The inner binder deliberately has the same spelling as the outer
        # existential witness. Substituting z := w must alpha-rename it.
        nested_conclusion = {"exists": {"var": "z", "formula": {
            "exists": {"var": "w", "formula": atom("R", "z", "w")}
        }}}
        expected = {
            "domain": ["a", "c"],
            "predicates": {"P": ["a"]},
            "relations": {"R": [["a", "c"]]},
            "premises": [existential_p, universal_rule],
            "conclusion": nested_conclusion,
        }
        steps = [
            {"id": "exists-premise", "formula": existential_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "universal-premise", "formula": universal_rule, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "open-witness", "formula": witness_p, "rule": "exists_assumption",
             "witness": "w", "scope": "outer-witness", "from": ["exists-premise"]},
            {"id": "instantiate-x", "formula": implication_at_w, "rule": "forall_elim",
             "individual": "w", "from": ["universal-premise"]},
            {"id": "instantiate-y", "formula": implication_at_c, "rule": "forall_elim",
             "individual": "c", "from": ["instantiate-x"]},
            {"id": "derive-r", "formula": atom("R", "w", "c"), "rule": "modus_ponens",
             "from": ["instantiate-y", "open-witness"]},
            {"id": "introduce-inner-exists", "formula": inner_existential,
             "rule": "exists_intro", "individual": "c", "from": ["derive-r"]},
            {"id": "introduce-outer-exists", "formula": nested_conclusion,
             "rule": "exists_intro", "individual": "w", "from": ["introduce-inner-exists"]},
            {"id": "discharge-witness", "formula": nested_conclusion,
             "rule": "exists_elim", "discharge": "outer-witness",
             "from": ["exists-premise", "introduce-outer-exists"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The outer existential introduction must not capture the free witness
        # in its inner existential binder; an unrenamed target is rejected.
        captured = {"steps": [dict(step) for step in steps]}
        captured["steps"][7]["formula"] = {
            "exists": {"var": "z", "formula": {
                "exists": {"var": "w", "formula": atom("R", "z", "w")}
            }}
        }
        # The same shape is the intended alpha-safe target; instead mutate the
        # source to a formula whose inner binder is incorrectly instantiated.
        captured["steps"][6]["formula"] = {
            "exists": {"var": "y", "formula": atom("R", "y", "y")}
        }
        passed, reason = _verify_predicate_proof(expected, captured)
        self.assertFalse(passed, "exists_intro accepted an inner existential with the wrong witness position")
        self.assertIn("invalid 'exists_intro' derivation", reason)

        leaked = {"steps": [dict(step) for step in steps]}
        leaked["steps"][-1]["formula"] = {
            "exists": {"var": "z", "formula": {
                "exists": {"var": "y", "formula": atom("R", "w", "y")}
            }}
        }
        passed, reason = _verify_predicate_proof(expected, leaked)
        self.assertFalse(passed, "nested existential elimination allowed the outer witness to escape")
        self.assertIn("invalid 'exists_elim' derivation", reason)

    def test_formula_key_recognizes_alpha_equivalence_and_preserves_free_variables(self):
        from examples.evaluate_architect_taskbench import _predicate_formula_key

        def atom(*terms):
            return {"atom": {"predicate": "R", "args": list(terms)}}

        left = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": atom("x", "y")}
        }}}
        renamed = {"forall": {"var": "a", "formula": {
            "exists": {"var": "b", "formula": atom("a", "b")}
        }}}
        self.assertEqual(_predicate_formula_key(left), _predicate_formula_key(renamed))

        # A same-named inner binder shadows the outer binder at both occurrences.
        shadowed_left = {"forall": {"var": "x", "formula": {
            "exists": {"var": "x", "formula": atom("x", "x")}
        }}}
        shadowed_right = {"forall": {"var": "z", "formula": {
            "exists": {"var": "y", "formula": atom("y", "y")}
        }}}
        self.assertEqual(_predicate_formula_key(shadowed_left),
                         _predicate_formula_key(shadowed_right))

        # Swapping the binding levels changes meaning and must remain distinct.
        swapped = {"forall": {"var": "a", "formula": {
            "exists": {"var": "b", "formula": atom("b", "a")}
        }}}
        self.assertNotEqual(_predicate_formula_key(left), _predicate_formula_key(swapped))

        # Free individual names are not alpha-renamed.
        free_z = {"forall": {"var": "x", "formula": atom("x", "z")}}
        free_q = {"forall": {"var": "y", "formula": atom("y", "q")}}
        self.assertNotEqual(_predicate_formula_key(free_z), _predicate_formula_key(free_q))


    def test_alpha_equivalence_covers_boolean_and_equality_operators(self):
        from examples.evaluate_architect_taskbench import _predicate_formula_key

        def atom(*terms):
            return {"atom": {"predicate": "R", "args": list(terms)}}

        left = {"forall": {"var": "x", "formula": {"exists": {"var": "y", "formula": {
            "and": [
                {"not": atom("x", "y")},
                {"or": [
                    {"equals": ["x", "y"]},
                    {"implies": [atom("y", "x"), {"not_equals": ["x", "outside"]}]}
                ]},
                {"false": True}
            ]
        }}}}}
        renamed = {"forall": {"var": "outer", "formula": {"exists": {"var": "inner", "formula": {
            "and": [
                {"not": atom("outer", "inner")},
                {"or": [
                    {"equals": ["outer", "inner"]},
                    {"implies": [atom("inner", "outer"), {"not_equals": ["outer", "outside"]}]}
                ]},
                {"false": True}
            ]
        }}}}}
        self.assertEqual(_predicate_formula_key(left), _predicate_formula_key(renamed))

        # Moving one occurrence from the inner binder to the outer binder is
        # not alpha-renaming: it changes the binding structure.
        changed = {"forall": {"var": "outer", "formula": {"exists": {"var": "inner", "formula": {
            "and": [
                {"not": atom("outer", "outer")},
                {"or": [
                    {"equals": ["outer", "inner"]},
                    {"implies": [atom("inner", "outer"), {"not_equals": ["outer", "outside"]}]}
                ]},
                {"false": True}
            ]
        }}}}}
        self.assertNotEqual(_predicate_formula_key(left), _predicate_formula_key(changed))

    def test_alpha_equivalence_is_stable_across_quantifier_patterns_and_relation_arities(self):
        from examples.evaluate_architect_taskbench import _predicate_formula_key

        # Exercise every forall/exists pattern up to four nested binders.
        for depth in range(1, 5):
            for mask in range(1 << depth):
                original_names = [f"x{index}" for index in range(depth)]
                renamed_names = [f"renamed{index}" for index in range(depth)]
                body = {"atom": {"predicate": "Rel", "args": original_names + ["free"]}}
                renamed_body = {"atom": {"predicate": "Rel", "args": renamed_names + ["free"]}}
                for index in reversed(range(depth)):
                    operator = "exists" if mask & (1 << index) else "forall"
                    body = {operator: {"var": original_names[index], "formula": body}}
                    renamed_body = {operator: {"var": renamed_names[index], "formula": renamed_body}}
                self.assertEqual(
                    _predicate_formula_key(body),
                    _predicate_formula_key(renamed_body),
                    f"alpha-renaming mismatch at depth={depth}, mask={mask}",
                )

    def test_alpha_equivalence_does_not_conflate_free_names_or_binding_depths(self):
        from examples.evaluate_architect_taskbench import _predicate_formula_key

        outer_inner = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "atom": {"predicate": "Ternary", "args": ["x", "y", "free_a"]}
            }}
        }}}
        same_binding_structure = {"forall": {"var": "a", "formula": {
            "exists": {"var": "b", "formula": {
                "atom": {"predicate": "Ternary", "args": ["a", "b", "free_a"]}
            }}
        }}}
        different_free_name = {"forall": {"var": "a", "formula": {
            "exists": {"var": "b", "formula": {
                "atom": {"predicate": "Ternary", "args": ["a", "b", "free_b"]}
            }}
        }}}
        swapped_binding = {"forall": {"var": "a", "formula": {
            "exists": {"var": "b", "formula": {
                "atom": {"predicate": "Ternary", "args": ["b", "a", "free_a"]}
            }}
        }}}
        key = _predicate_formula_key(outer_inner)
        self.assertEqual(key, _predicate_formula_key(same_binding_structure))
        self.assertNotEqual(key, _predicate_formula_key(different_free_name))
        self.assertNotEqual(key, _predicate_formula_key(swapped_binding))


    def test_alpha_equivalence_proof_matching_preserves_quantifier_order(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_key, _verify_predicate_proof,
        )

        relation = lambda left, right: {
            "atom": {"predicate": "R", "args": [left, right]}
        }
        source = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": relation("x", "y")}
        }}}
        alpha_renamed = {"forall": {"var": "a", "formula": {
            "exists": {"var": "b", "formula": relation("a", "b")}
        }}}
        quantifier_order_changed = {"exists": {"var": "b", "formula": {
            "forall": {"var": "a", "formula": relation("a", "b")}
        }}}

        # Renaming bound variables is allowed; changing quantifier order is not.
        self.assertEqual(
            _predicate_formula_key(source),
            _predicate_formula_key(alpha_renamed),
        )
        self.assertNotEqual(
            _predicate_formula_key(source),
            _predicate_formula_key(quantifier_order_changed),
        )

        expected = {
            "domain": ["A", "B"],
            "predicates": {},
            "relations": {"R": [
                ["A", "A"], ["A", "B"], ["B", "A"], ["B", "B"],
            ]},
            "premises": [source],
            "conclusion": source,
        }
        accepted = {"steps": [
            {"id": "p", "formula": alpha_renamed, "rule": "premise",
             "premise_index": 0, "from": []},
        ]}
        rejected = {"steps": [
            {"id": "p", "formula": quantifier_order_changed, "rule": "premise",
             "premise_index": 0, "from": []},
        ]}
        self.assertTrue(_verify_predicate_proof(expected, accepted)[0])
        self.assertFalse(_verify_predicate_proof(expected, rejected)[0])

        # The same alpha-equivalent source must remain usable by forall_elim.
        instantiated = {"exists": {"var": "z", "formula": relation("A", "z")}}
        expected_elim = {**expected, "conclusion": instantiated}
        elimination = {"steps": [
            {"id": "p", "formula": alpha_renamed, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "i", "formula": instantiated, "rule": "forall_elim",
             "individual": "A", "from": ["p"]},
        ]}
        wrong_instance = {"steps": [
            {"id": "p", "formula": alpha_renamed, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "i", "formula": {"exists": {"var": "z",
                 "formula": relation("B", "z")}}, "rule": "forall_elim",
             "individual": "A", "from": ["p"]},
        ]}
        self.assertTrue(_verify_predicate_proof(expected_elim, elimination)[0])
        self.assertFalse(_verify_predicate_proof(expected_elim, wrong_instance)[0])


    def test_alpha_equivalence_survives_existential_and_scope_discharges(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda predicate, term: {
            "atom": {"predicate": predicate, "args": [term]}
        }
        exists_source = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_renamed = {"exists": {"var": "u", "formula": atom("P", "u")}}
        target = atom("Q", "A")
        expected_exists = {
            "domain": ["A", "B"],
            "predicates": {"P": ["A"], "Q": ["A"]},
            "premises": [exists_source, target],
            "conclusion": target,
        }
        existential_discharge = {"steps": [
            {"id": "e", "formula": exists_renamed, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "w", "formula": atom("P", "fresh"), "rule": "exists_assumption",
             "witness": "fresh", "scope": "witness", "from": ["e"]},
            {"id": "q", "formula": target, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "out", "formula": target, "rule": "exists_elim",
             "discharge": "witness", "from": ["e", "q"]},
        ]}
        self.assertTrue(
            _verify_predicate_proof(expected_exists, existential_discharge)[0]
        )

        # Alpha-renaming must also be respected at both ends of implication
        # introduction, without weakening the discharged-assumption check.
        antecedent = {"forall": {"var": "x", "formula": atom("P", "x")}}
        antecedent_renamed = {"forall": {"var": "a", "formula": atom("P", "a")}}
        consequent = {"forall": {"var": "y", "formula": atom("Q", "y")}}
        consequent_renamed = {"forall": {"var": "b", "formula": atom("Q", "b")}}
        implication = {"implies": [antecedent, consequent]}
        expected_implication = {
            "domain": ["A", "B"],
            "predicates": {"P": ["A", "B"], "Q": ["A", "B"]},
            "premises": [antecedent, consequent],
            "conclusion": implication,
        }
        implication_proof = {"steps": [
            {"id": "assume", "formula": antecedent_renamed,
             "rule": "assumption", "scope": "assumption", "from": []},
            {"id": "branch", "formula": consequent_renamed, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "out", "formula": implication, "rule": "implication_intro",
             "discharge": "assumption", "from": ["assume", "branch"]},
        ]}
        self.assertTrue(
            _verify_predicate_proof(expected_implication, implication_proof)[0]
        )

        wrong_antecedent = {"forall": {"var": "a", "formula": atom("P", "B")}}
        invalid_implication = {"steps": [
            {"id": "assume", "formula": wrong_antecedent,
             "rule": "assumption", "scope": "assumption", "from": []},
            {"id": "branch", "formula": consequent_renamed, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "out", "formula": implication, "rule": "implication_intro",
             "discharge": "assumption", "from": ["assume", "branch"]},
        ]}
        self.assertFalse(
            _verify_predicate_proof(expected_implication, invalid_implication)[0]
        )

    def test_alpha_equivalence_is_used_in_reductio_discharge_without_scope_leak(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda term: {"atom": {"predicate": "Human", "args": [term]}}
        premise = {"forall": {"var": "x", "formula": atom("x")}}
        conclusion = {"forall": {"var": "z", "formula": atom("z")}}
        negated_alpha = {"not": {"forall": {"var": "a", "formula": atom("a")}}}
        expected = {
            "domain": ["A", "B"],
            "predicates": {"Human": ["A", "B"]},
            "premises": [premise],
            "conclusion": conclusion,
        }
        valid = {"steps": [
            {"id": "p", "formula": premise, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "n", "formula": negated_alpha, "rule": "assumption",
             "scope": "reductio", "from": []},
            {"id": "c", "formula": {"false": True}, "rule": "contradiction",
             "from": ["p", "n"]},
            {"id": "out", "formula": conclusion, "rule": "proof_by_contradiction",
             "discharge": "reductio", "from": ["c"]},
        ]}
        self.assertTrue(_verify_predicate_proof(expected, valid)[0])

        leaked = {"steps": [
            {"id": "p", "formula": premise, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "n", "formula": negated_alpha, "rule": "assumption",
             "scope": "reductio", "from": []},
            {"id": "c", "formula": {"false": True}, "rule": "contradiction",
             "from": ["p", "n"]},
            {"id": "out", "formula": {"not": {"forall": {
                "var": "a", "formula": atom("a")}}},
             "rule": "proof_by_contradiction", "discharge": "reductio", "from": ["c"]},
        ]}
        self.assertFalse(_verify_predicate_proof(expected, leaked)[0])


    def test_alpha_renamed_equality_rewrite_inside_existential_reductio_scope(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda predicate, *terms: {
            "atom": {"predicate": predicate, "args": list(terms)}
        }
        existential_source = {
            "exists": {"var": "x", "formula": atom("P", "x")}
        }
        equality = {"equals": ["A", "B"]}
        universal_source = {
            "forall": {"var": "x", "formula": atom("R", "A", "x")}
        }
        # The proof cites an alpha-renamed universal premise. The equality
        # rewrite happens only after instantiating that premise at the active
        # existential witness.
        universal_alpha = {
            "forall": {"var": "q", "formula": atom("R", "A", "q")}
        }
        target = {"exists": {"var": "z", "formula": atom("R", "B", "z")}}
        expected = {
            "domain": ["A", "B"],
            "predicates": {"P": ["A"]},
            "relations": {
                "R": [["A", "A"], ["A", "B"], ["B", "A"], ["B", "B"]]
            },
            "premises": [existential_source, equality, universal_source],
            "conclusion": target,
        }
        steps = [
            {"id": "exists-premise", "formula": existential_source,
             "rule": "premise", "premise_index": 0, "from": []},
            {"id": "equality-premise", "formula": equality,
             "rule": "premise", "premise_index": 1, "from": []},
            {"id": "universal-premise", "formula": universal_alpha,
             "rule": "premise", "premise_index": 2, "from": []},
            {"id": "open-witness", "formula": atom("P", "w"),
             "rule": "exists_assumption", "witness": "w",
             "scope": "witness-scope", "from": ["exists-premise"]},
            {"id": "instantiate", "formula": atom("R", "A", "w"),
             "rule": "forall_elim", "individual": "w",
             "from": ["universal-premise"]},
            {"id": "rewrite", "formula": atom("R", "B", "w"),
             "rule": "equality_elim",
             "from": ["equality-premise", "instantiate"]},
            {"id": "assume-negated", "formula": {"not": atom("R", "B", "w")},
             "rule": "assumption", "scope": "reductio-scope", "from": []},
            {"id": "contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["rewrite", "assume-negated"]},
            {"id": "restore", "formula": atom("R", "B", "w"),
             "rule": "proof_by_contradiction",
             "discharge": "reductio-scope", "from": ["contradiction"]},
            {"id": "repack", "formula": target, "rule": "exists_intro",
             "individual": "w", "from": ["restore"]},
            {"id": "close-witness", "formula": target, "rule": "exists_elim",
             "discharge": "witness-scope",
             "from": ["exists-premise", "repack"]},
        ]

        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # A rewrite that leaves A unchanged cannot close the contradiction
        # against the explicitly negated R(B,w) assumption.
        skipped_rewrite = {"steps": [dict(step) for step in steps]}
        skipped_rewrite["steps"][5]["formula"] = atom("R", "B", "A")
        passed, reason = _verify_predicate_proof(expected, skipped_rewrite)
        self.assertFalse(passed, "reductio accepted a proof with the equality rewrite skipped")
        self.assertIn("invalid 'equality_elim' derivation", reason)

        # The eigen-witness must not escape merely because the reductio scope
        # has been discharged successfully.
        leaked_witness = {"steps": [dict(step) for step in steps]}
        leaked_witness["steps"][-1]["formula"] = atom("R", "B", "w")
        passed, reason = _verify_predicate_proof(expected, leaked_witness)
        self.assertFalse(passed, "existential elimination allowed its witness to escape")
        self.assertIn("invalid 'exists_elim' derivation", reason)

        # Alpha-renaming the bound variable is allowed, but changing the free
        # individual A in the cited universal premise is not.
        changed_free_term = {"steps": [dict(step) for step in steps]}
        changed_free_term["steps"][2]["formula"] = {
            "forall": {"var": "renamed", "formula": atom("R", "B", "renamed")}
        }
        passed, reason = _verify_predicate_proof(expected, changed_free_term)
        self.assertFalse(passed, "alpha-equivalence conflated a changed free individual")
        self.assertIn("invalid 'premise' derivation", reason)


    def test_equality_rewrite_avoids_capture_across_shadowed_same_name_binders(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_key,
            _predicate_replace_term,
            _verify_predicate_proof,
        )

        atom = lambda predicate, *terms: {
            "atom": {"predicate": predicate, "args": list(terms)}
        }
        source = {
            "forall": {
                "var": "x",
                "formula": {
                    "and": [
                        atom("P", "a"),
                        {"exists": {
                            "var": "x",
                            "formula": atom("R", "a", "x"),
                        }},
                    ],
                },
            },
        }
        expected_rewrite = {
            "forall": {
                "var": "_origin_alpha_0",
                "formula": {
                    "and": [
                        atom("P", "x"),
                        {"exists": {
                            "var": "_origin_alpha_1",
                            "formula": atom("R", "x", "_origin_alpha_1"),
                        }},
                    ],
                },
            },
        }

        rewritten = _predicate_replace_term(source, "a", "x")
        self.assertEqual(rewritten, expected_rewrite)
        self.assertEqual(
            _predicate_formula_key(rewritten),
            _predicate_formula_key(expected_rewrite),
        )

        # Exercise the same capture-avoiding rewrite through the proof rule.
        equality = {"equals": ["a", "x"]}
        expected = {
            "domain": ["a", "x"],
            "predicates": {"P": ["a", "x"]},
            "relations": {"R": [["a", "a"], ["a", "x"], ["x", "a"], ["x", "x"]]},
            "premises": [equality, source],
            "conclusion": expected_rewrite,
        }
        valid = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "src", "formula": source, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "rewrite", "formula": expected_rewrite, "rule": "equality_elim",
             "from": ["eq", "src"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, valid)
        self.assertTrue(passed, reason)

        # Leaving either colliding binder named x captures the replacement
        # term, so that structurally different result must not be accepted.
        captured = {
            "forall": {
                "var": "x",
                "formula": {
                    "and": [
                        atom("P", "x"),
                        {"exists": {
                            "var": "x",
                            "formula": atom("R", "x", "x"),
                        }},
                    ],
                },
            },
        }
        invalid = {"steps": [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "src", "formula": source, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "rewrite", "formula": captured, "rule": "equality_elim",
             "from": ["eq", "src"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, invalid)
        self.assertFalse(passed, "equality elimination accepted a captured replacement")
        self.assertIn("invalid 'equality_elim' derivation", reason)


    def test_chained_equality_rewrites_preserve_fresh_names_under_shadowed_binders(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_replace_term,
            _verify_predicate_proof,
        )

        atom = lambda predicate, *terms: {
            "atom": {"predicate": predicate, "args": list(terms)}
        }
        # The alpha-like identifiers are genuine free terms inside the inner
        # binder's scope. Both must remain free after the second rewrite.
        source = {
            "forall": {"var": "x", "formula": {
                "and": [
                    atom("P", "a", "_origin_alpha_0"),
                    {"exists": {"var": "x", "formula":
                        atom("R", "a", "x", "_origin_alpha_0", "_origin_alpha_1")}},
                ],
            }},
        }
        after_first = _predicate_replace_term(source, "a", "b")
        expected_after_first = {
            "forall": {"var": "x", "formula": {
                "and": [
                    atom("P", "b", "_origin_alpha_0"),
                    {"exists": {"var": "x", "formula":
                        atom("R", "b", "x", "_origin_alpha_0", "_origin_alpha_1")}},
                ],
            }},
        }
        self.assertEqual(after_first, expected_after_first)

        # The second substitution b -> x collides with both shadowing binders.
        # Fresh-name allocation must skip the two existing free identifiers
        # and must not reuse the outer binder's generated name.
        expected_after_second = {
            "forall": {"var": "_origin_alpha_2", "formula": {
                "and": [
                    atom("P", "x", "_origin_alpha_0"),
                    {"exists": {"var": "_origin_alpha_3", "formula":
                        atom("R", "x", "_origin_alpha_3", "_origin_alpha_0", "_origin_alpha_1")}},
                ],
            }},
        }
        after_second = _predicate_replace_term(after_first, "b", "x")
        self.assertEqual(after_second, expected_after_second)

        equality_ab = {"equals": ["a", "b"]}
        equality_bx = {"equals": ["b", "x"]}
        expected = {
            "domain": ["a", "b", "x", "_origin_alpha_0", "_origin_alpha_1"],
            "predicates": {},
            "relations": {
                "P": [["b", "_origin_alpha_0"], ["x", "_origin_alpha_0"]],
                "R": [["b", "x", "_origin_alpha_0", "_origin_alpha_1"]],
            },
            "premises": [equality_ab, equality_bx, source],
            "conclusion": expected_after_second,
        }
        proof = {"steps": [
            {"id": "eq-ab", "formula": equality_ab, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "eq-bx", "formula": equality_bx, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "source", "formula": source, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "rewrite-ab", "formula": expected_after_first,
             "rule": "equality_elim", "from": ["eq-ab", "source"]},
            {"id": "rewrite-bx", "formula": expected_after_second,
             "rule": "equality_elim", "from": ["eq-bx", "rewrite-ab"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

        captured = {
            "forall": {"var": "x", "formula": {
                "and": [
                    atom("P", "x", "_origin_alpha_0"),
                    {"exists": {"var": "x", "formula":
                        atom("R", "x", "x", "_origin_alpha_0", "_origin_alpha_1")}},
                ],
            }},
        }
        invalid = {"steps": [dict(step) for step in proof["steps"]]}
        invalid["steps"][-1] = {
            "id": "rewrite-bx", "formula": captured,
            "rule": "equality_elim", "from": ["eq-bx", "rewrite-ab"],
        }
        passed, reason = _verify_predicate_proof(expected, invalid)
        self.assertFalse(passed, "chained equality rewrite accepted captured binders")
        self.assertIn("invalid 'equality_elim' derivation", reason)

    def test_predicate_proof_rejects_extra_fields_in_formula_nodes(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        valid_atom = {"atom": {"predicate": "P", "args": ["A"]}}
        malformed_formulas = [
            {"atom": {"predicate": "P", "args": ["A"], "metadata": "ignored"}},
            {"atom": {"predicate": "P", "args": ["A"], "args_alias": ["A"]}},
            {"forall": {"var": "x", "formula": valid_atom, "metadata": "ignored"}},
            {"exists": {"var": "x", "formula": valid_atom, "witness": "A"}},
        ]
        base = {
            "domain": ["A"], "predicates": {"P": ["A"]},
            "premises": [valid_atom], "conclusion": valid_atom,
        }
        for malformed in malformed_formulas:
            with self.subTest(formula=malformed):
                expected = dict(base, conclusion=malformed)
                passed, reason = _verify_predicate_proof(expected, {"steps": [
                    {"id": "p", "formula": valid_atom, "rule": "premise",
                     "premise_index": 0, "from": []},
                ]})
                self.assertFalse(passed)
                self.assertIn("invalid predicate proof formula", reason)

        expected = dict(base, conclusion={"forall": {"var": "x", "formula": valid_atom}})
        proof = {"steps": [
            {"id": "p", "formula": valid_atom, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "bad", "formula": malformed_formulas[2], "rule": "reiteration",
             "from": ["p"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid formula in step bad", reason)


    def test_alpha_formula_key_rejects_malformed_formula_trees(self):
        from examples.evaluate_architect_taskbench import _predicate_formula_key

        malformed = [
            None,
            "atom",
            [],
            7,
            {},
            {"atom": {"predicate": "P", "args": ["A"], "metadata": 1}},
            {"atom": {"predicate": "P", "args": "A"}},
            {"atom": {"predicate": "not-valid!", "args": ["A"]}},
            {"equals": ["A"]},
            {"false": False},
            {"not": None},
            {"and": []},
            {"or": [{"atom": {"predicate": "P", "args": ["A"]}}, None]},
            {"implies": [{"false": True}]},
            {"forall": {"var": "x"}},
            {"exists": {"var": "x", "formula": {"false": True}, "extra": 1}},
            {"mystery": {"anything": "goes"}},
            {"forall": {"var": 3, "formula": {"false": True}}},
            {"atom": {"predicate": "P", "args": [3]}},
        ]
        for formula in malformed:
            with self.subTest(formula=formula):
                with self.assertRaises(ValueError):
                    _predicate_formula_key(formula)

    def test_alpha_formula_key_distinguishes_free_terms_and_binder_depth(self):
        from examples.evaluate_architect_taskbench import _predicate_formula_key

        atom = lambda *terms: {"atom": {"predicate": "R", "args": list(terms)}}
        first = {"forall": {"var": "x", "formula": atom("x", "free")}}
        renamed = {"forall": {"var": "a", "formula": atom("a", "free")}}
        changed_free = {"forall": {"var": "a", "formula": atom("a", "other")}}
        shadowed = {"forall": {"var": "x", "formula": {
            "exists": {"var": "x", "formula": atom("x", "x")}
        }}}
        distinct_binders = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": atom("y", "x")}
        }}}

        self.assertEqual(_predicate_formula_key(first), _predicate_formula_key(renamed))
        self.assertNotEqual(_predicate_formula_key(first), _predicate_formula_key(changed_free))
        self.assertNotEqual(
            _predicate_formula_key(shadowed),
            _predicate_formula_key(distinct_binders),
        )


    def test_three_level_shadowed_capture_avoidance_preserves_alpha_structure_and_semantics(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_key,
            _predicate_formula_value,
            _predicate_replace_term,
        )

        original = {"forall": {"var": "y", "formula": {
            "exists": {"var": "y", "formula": {
                "forall": {"var": "y", "formula": {
                    "atom": {"predicate": "R", "args": ["A", "y", "y", "y"]}
                }}
            }}
        }}}
        replaced = _predicate_replace_term(original, "A", "y")
        outer = replaced["forall"]["var"]
        middle = replaced["forall"]["formula"]["exists"]["var"]
        inner = replaced["forall"]["formula"]["exists"]["formula"]["forall"]["var"]
        self.assertEqual((outer, middle, inner), (
            "_origin_alpha_0", "_origin_alpha_1", "_origin_alpha_2"
        ))
        self.assertEqual(
            replaced["forall"]["formula"]["exists"]["formula"]["forall"]["formula"]
            ["atom"]["args"],
            ["y", inner, inner, inner],
        )

        # The transformed tree must be alpha-equivalent to the explicitly
        # written capture-avoiding result, not to a tree that captures y.
        expected = {"forall": {"var": "p", "formula": {
            "exists": {"var": "q", "formula": {
                "forall": {"var": "r", "formula": {
                    "atom": {"predicate": "R", "args": ["y", "r", "r", "r"]}
                }}
            }}
        }}}
        self.assertEqual(_predicate_formula_key(replaced), _predicate_formula_key(expected))
        captured = {"forall": {"var": "y", "formula": {
            "exists": {"var": "y", "formula": {
                "forall": {"var": "y", "formula": {
                    "atom": {"predicate": "R", "args": ["y", "y", "y", "y"]}
                }}
            }}
        }}}
        self.assertNotEqual(_predicate_formula_key(replaced), _predicate_formula_key(captured))

        # Exhaust all 4-ary relation extensions over a two-element domain.
        # The equality condition A=y is represented by assigning free y to A.
        domain = ["A", "B"]
        tuples = [
            (a, b, c, d)
            for a in domain for b in domain for c in domain for d in domain
        ]
        for mask in range(1 << len(tuples)):
            extension = {
                item for bit, item in enumerate(tuples) if mask & (1 << bit)
            }
            relations = {"R": extension}
            before = _predicate_formula_value(
                original, {}, domain, {"y": "A"}, relations, {"R": 4}
            )
            after = _predicate_formula_value(
                replaced, {}, domain, {"y": "A"}, relations, {"R": 4}
            )
            self.assertEqual(
                before, after,
                f"capture-avoiding replacement changed truth for relation mask {mask}",
            )


    def test_alternating_quantifiers_capture_avoidance_preserves_finite_semantics(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_key,
            _predicate_formula_value,
            _predicate_replace_term,
        )

        atom = lambda *terms: {"atom": {"predicate": "R", "args": list(terms)}}
        original = {"forall": {"var": "x", "formula": {
            "exists": {"var": "z", "formula": {
                "forall": {"var": "z", "formula": atom("A", "x", "z")}
            }}
        }}}
        replaced = _predicate_replace_term(original, "A", "z")
        self.assertEqual(
            replaced,
            {"forall": {"var": "x", "formula": {
                "exists": {"var": "_origin_alpha_0", "formula": {
                    "forall": {"var": "_origin_alpha_1", "formula":
                        atom("z", "x", "_origin_alpha_1")}
                }}
            }}},
        )
        alpha_equivalent = {"forall": {"var": "u", "formula": {
            "exists": {"var": "v", "formula": {
                "forall": {"var": "w", "formula": atom("z", "u", "w")}
            }}
        }}}
        self.assertEqual(
            _predicate_formula_key(replaced),
            _predicate_formula_key(alpha_equivalent),
        )
        captured = {"forall": {"var": "x", "formula": {
            "exists": {"var": "z", "formula": {
                "forall": {"var": "z", "formula": atom("z", "x", "z")}
            }}
        }}}
        self.assertNotEqual(
            _predicate_formula_key(replaced),
            _predicate_formula_key(captured),
        )

        # Exhaust every ternary relation over a two-individual domain.
        domain = ["A", "B"]
        tuples = [(a, b, c) for a in domain for b in domain for c in domain]
        for mask in range(1 << len(tuples)):
            extension = {item for bit, item in enumerate(tuples) if mask & (1 << bit)}
            relations = {"R": extension}
            before = _predicate_formula_value(
                original, {}, domain, {"z": "A"}, relations, {"R": 3}
            )
            after = _predicate_formula_value(
                replaced, {}, domain, {"z": "A"}, relations, {"R": 3}
            )
            self.assertEqual(
                before, after,
                f"alternating-quantifier replacement changed truth for relation mask {mask}",
            )



    def test_chained_replacement_inside_implication_and_existential_scope_preserves_semantics(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_key,
            _predicate_formula_value,
            _predicate_replace_term,
        )

        original = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "forall": {"var": "z", "formula": {
                    "implies": [
                        {"atom": {"predicate": "P", "args": ["x"]}},
                        {"exists": {"var": "w", "formula": {
                            "atom": {"predicate": "R", "args": ["y", "z", "A"]}
                        }}},
                    ]
                }}
            }}
        }}}

        first = _predicate_replace_term(original, "A", "w")
        chained = _predicate_replace_term(first, "w", "z")
        self.assertEqual(chained["forall"]["formula"]["exists"]["var"], "y")
        inner = chained["forall"]["formula"]["exists"]["formula"]["forall"]
        self.assertNotEqual(inner["var"], "z")
        implication = inner["formula"]["implies"]
        existential = implication[1]["exists"]
        self.assertNotEqual(existential["var"], "w")
        self.assertEqual(
            implication[1]["exists"]["formula"]["atom"]["args"],
            ["y", inner["var"], "z"],
        )

        alpha_equivalent = {"forall": {"var": "a", "formula": {
            "exists": {"var": "b", "formula": {
                "forall": {"var": "c", "formula": {
                    "implies": [
                        {"atom": {"predicate": "P", "args": ["a"]}},
                        {"exists": {"var": "d", "formula": {
                            "atom": {"predicate": "R", "args": ["b", "c", "z"]}
                        }}},
                    ]
                }}
            }}
        }}}
        self.assertEqual(
            _predicate_formula_key(chained),
            _predicate_formula_key(alpha_equivalent),
        )

        domain = ["A", "B"]
        unary_extensions = [
            {item for bit, item in enumerate(domain) if mask & (1 << bit)}
            for mask in range(1 << len(domain))
        ]
        triples = [(a, b, c) for a in domain for b in domain for c in domain]
        for p_extension in unary_extensions:
            for mask in range(1 << len(triples)):
                r_extension = {
                    item for bit, item in enumerate(triples) if mask & (1 << bit)
                }
                relations = {"R": r_extension}
                predicates = {"P": p_extension}
                before = _predicate_formula_value(
                    original, predicates, domain, {}, relations, {"R": 3}
                )
                after = _predicate_formula_value(
                    chained, predicates, domain, {"z": "A"}, relations, {"R": 3}
                )
                self.assertEqual(
                    before, after,
                    "chained capture-avoiding replacement changed finite semantics",
                )


    def test_chained_replacement_through_negation_and_connectives_preserves_semantics(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_key,
            _predicate_formula_value,
            _predicate_replace_term,
        )

        atom = lambda name, *terms: {"atom": {"predicate": name, "args": list(terms)}}
        original = {"forall": {"var": "z", "formula": {
            "exists": {"var": "x", "formula": {
                "or": [
                    {"not": {"and": [atom("P", "A"), atom("Q", "z")]}},
                    {"exists": {"var": "y", "formula": atom("R", "x", "A", "y")}},
                ]
            }}
        }}}

        first = _predicate_replace_term(original, "A", "x")
        chained = _predicate_replace_term(first, "x", "z")
        outer = chained["forall"]
        existential = outer["formula"]["exists"]
        self.assertNotEqual(existential["var"], "x")
        disjunction = existential["formula"]["or"]
        negated_conjunction = disjunction[0]["not"]["and"]
        self.assertEqual(negated_conjunction[0]["atom"]["args"], ["z"])
        self.assertNotEqual(outer["var"], "z")
        inner_exists = disjunction[1]["exists"]
        self.assertEqual(
            inner_exists["formula"]["atom"]["args"],
            [existential["var"], "z", "y"],
        )

        expected = {"forall": {"var": "u", "formula": {
            "exists": {"var": "v", "formula": {
                "or": [
                    {"not": {"and": [atom("P", "z"), atom("Q", "u")]}},
                    {"exists": {"var": "w", "formula": atom("R", "v", "z", "w")}},
                ]
            }}
        }}}
        self.assertEqual(
            _predicate_formula_key(chained),
            _predicate_formula_key(expected),
        )

        # A→x and then x→z are equality substitutions; all three names
        # A, x, and z therefore share a denotation during semantic comparison.
        domain = ["A", "B"]
        unary_extensions = [
            {item for bit, item in enumerate(domain) if mask & (1 << bit)}
            for mask in range(1 << len(domain))
        ]
        triples = [(a, b, c) for a in domain for b in domain for c in domain]
        for p_extension in unary_extensions:
            for q_extension in unary_extensions:
                for mask in range(1 << len(triples)):
                    r_extension = {
                        item for bit, item in enumerate(triples) if mask & (1 << bit)
                    }
                    predicates = {"P": p_extension, "Q": q_extension}
                    relations = {"R": r_extension}
                    before = _predicate_formula_value(
                        original, predicates, domain,
                        {"x": "A", "z": "A"}, relations, {"R": 3}
                    )
                    after = _predicate_formula_value(
                        chained, predicates, domain,
                        {"z": "A"}, relations, {"R": 3}
                    )
                    self.assertEqual(
                        before, after,
                        "chained substitution through negation/connectives changed finite semantics",
                    )



    def test_equality_rewrite_removes_existential_witness_before_post_discharge_use(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, *terms: {
            "atom": {"predicate": relation, "args": list(terms)}
        }
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        p_implies_q = {"forall": {"var": "x", "formula": {
            "implies": [atom("P", "x"), atom("Q", "x")]
        }}}
        q_implies_r = {"forall": {"var": "x", "formula": {
            "implies": [atom("Q", "x"), atom("R", "x")]
        }}}
        universal_equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        q_w, q_c, r_c = atom("Q", "w"), atom("Q", "c"), atom("R", "c")
        expected = {
            "domain": ["a", "c"],
            "predicates": {"P": ["a"], "Q": ["a"], "R": ["a"]},
            "relations": {},
            "premises": [exists_p, p_implies_q, q_implies_r, universal_equality],
            "conclusion": r_c,
        }
        steps = [
            {"id": "exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "p-to-q", "formula": p_implies_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "q-to-r", "formula": q_implies_r, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "equality", "formula": universal_equality, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "open-witness", "formula": atom("P", "w"),
             "rule": "exists_assumption", "witness": "w",
             "scope": "existential-w", "from": ["exists-p"]},
            {"id": "p-to-q-at-w", "formula": {"implies": [atom("P", "w"), q_w]},
             "rule": "forall_elim", "individual": "w", "from": ["p-to-q"]},
            {"id": "derive-q-w", "formula": q_w, "rule": "modus_ponens",
             "from": ["p-to-q-at-w", "open-witness"]},
            {"id": "eq-first", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["w", "v"]}}},
             "rule": "forall_elim", "individual": "w", "from": ["equality"]},
            {"id": "w-equals-c", "formula": {"equals": ["w", "c"]},
             "rule": "forall_elim", "individual": "c", "from": ["eq-first"]},
            {"id": "rewrite-q-to-c", "formula": q_c, "rule": "equality_elim",
             "from": ["w-equals-c", "derive-q-w"]},
            {"id": "close-existential", "formula": q_c, "rule": "exists_elim",
             "discharge": "existential-w", "from": ["exists-p", "rewrite-q-to-c"]},
            {"id": "q-to-r-at-c", "formula": {"implies": [q_c, r_c]},
             "rule": "forall_elim", "individual": "c", "from": ["q-to-r"]},
            {"id": "derive-r-c", "formula": r_c, "rule": "modus_ponens",
             "from": ["q-to-r-at-c", "close-existential"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The pre-rewrite witness-dependent line must not become visible
        # after its existential scope has been discharged.
        leaked_line = {"steps": [dict(step) for step in steps]}
        leaked_line["steps"][-1]["from"] = ["q-to-r-at-c", "derive-q-w"]
        passed, reason = _verify_predicate_proof(expected, leaked_line)
        self.assertFalse(passed, "a witness-dependent derivation was reused after exists_elim")
        self.assertIn("outside the active assumption scopes", reason)

        # exists_elim itself must reject a result that still contains w.
        leaked_conclusion = {"steps": [dict(step) for step in steps]}
        leaked_conclusion["steps"][10]["formula"] = q_w
        leaked_conclusion["steps"][10]["rule"] = "exists_elim"
        leaked_conclusion["steps"][10]["discharge"] = "existential-w"
        leaked_conclusion["steps"][10]["from"] = ["exists-p", "derive-q-w"]
        passed, reason = _verify_predicate_proof(expected, leaked_conclusion)
        self.assertFalse(passed, "exists_elim allowed the temporary witness into its result")
        self.assertIn("exists_elim", reason)

        # A closed scope identifier cannot be used to reopen the same witness.
        reopened = {"steps": [*steps, {
            "id": "reopen-witness", "formula": atom("P", "w"),
            "rule": "exists_assumption", "witness": "w",
            "scope": "existential-w", "from": ["exists-p"],
        }]}
        passed, reason = _verify_predicate_proof(expected, reopened)
        self.assertFalse(passed, "a discharged existential witness scope was reopened")
        self.assertIn("exists_assumption", reason)




    def test_nested_existential_equality_rewrite_discharges_inner_then_outer_without_leaks(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, term: {
            "atom": {"predicate": relation, "args": [term]}
        }
        p, q = lambda term: atom("P", term), lambda term: atom("Q", term)
        exists_p = {"exists": {"var": "x", "formula": p("x")}}
        exists_q = {"exists": {"var": "y", "formula": q("y")}}
        all_equal = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a", "b"], "Q": ["a", "b"]},
            "premises": [exists_p, exists_q, all_equal],
            "conclusion": exists_q,
        }
        steps = [
            {"id": "exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "exists-q", "formula": exists_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "all-equal", "formula": all_equal, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "outer-witness", "formula": p("w1"),
             "rule": "exists_assumption", "witness": "w1",
             "scope": "outer-w", "from": ["exists-p"]},
            {"id": "inner-witness", "formula": q("w2"),
             "rule": "exists_assumption", "witness": "w2",
             "scope": "inner-w", "from": ["exists-q"]},
            {"id": "eq-first", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["w1", "v"]}}},
             "rule": "forall_elim", "individual": "w1", "from": ["all-equal"]},
            {"id": "w1-equals-w2", "formula": {"equals": ["w1", "w2"]},
             "rule": "forall_elim", "individual": "w2", "from": ["eq-first"]},
            {"id": "rewrite-inner-q", "formula": q("w1"),
             "rule": "equality_elim", "from": ["w1-equals-w2", "inner-witness"]},
            {"id": "close-inner", "formula": q("w1"), "rule": "exists_elim",
             "discharge": "inner-w", "from": ["exists-q", "rewrite-inner-q"]},
            {"id": "repack-after-inner", "formula": exists_q,
             "rule": "exists_intro", "individual": "w1", "from": ["close-inner"]},
            {"id": "close-outer", "formula": exists_q, "rule": "exists_elim",
             "discharge": "outer-w", "from": ["exists-p", "repack-after-inner"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The inner witness cannot be used after its own scope has closed.
        inner_leak = {"steps": [*steps, {
            "id": "repack-from-closed-inner-line", "formula": exists_q,
            "rule": "exists_intro", "individual": "w1", "from": ["rewrite-inner-q"],
        }]}
        passed, reason = _verify_predicate_proof(expected, inner_leak)
        self.assertFalse(passed, "a line derived inside the closed inner scope remained reusable")
        self.assertIn("outside the active assumption scopes", reason)

        # A branch result containing w2 is not a valid inner exists_elim result.
        inner_result_leak = {"steps": [*steps[:8], {
            "id": "bad-close-inner", "formula": q("w2"), "rule": "exists_elim",
            "discharge": "inner-w", "from": ["exists-q", "inner-witness"],
        }]}
        passed, reason = _verify_predicate_proof(expected, inner_result_leak)
        self.assertFalse(passed, "inner exists_elim leaked its own witness")
        self.assertIn("invalid 'exists_elim'", reason)

        # The outer witness must also be eliminated before the final result.
        outer_result_leak = {"steps": [*steps[:9], {
            "id": "bad-close-outer", "formula": q("w1"), "rule": "exists_elim",
            "discharge": "outer-w", "from": ["exists-p", "close-inner"],
        }]}
        passed, reason = _verify_predicate_proof(expected, outer_result_leak)
        self.assertFalse(passed, "outer exists_elim leaked its witness")
        self.assertIn("invalid 'exists_elim'", reason)

        # The outer scope cannot close while the inner witness scope is active.
        wrong_order = {"steps": [
            *steps[:8],
            {"id": "repack-before-inner", "formula": exists_q,
             "rule": "exists_intro", "individual": "w1", "from": ["rewrite-inner-q"]},
            {"id": "close-outer-first", "formula": exists_q, "rule": "exists_elim",
             "discharge": "outer-w", "from": ["exists-p", "repack-before-inner"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, wrong_order)
        self.assertFalse(passed, "outer existential scope closed before nested inner scope")
        self.assertIn("invalid 'exists_elim'", reason)


    def test_three_nested_existential_witnesses_discharge_inner_to_outer_after_equality_rewrite(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, term: {
            "atom": {"predicate": relation, "args": [term]}
        }
        p, q, r = (lambda term: atom(name, term) for name in ("P", "Q", "R"))
        exists_p = {"exists": {"var": "x", "formula": p("x")}}
        exists_q = {"exists": {"var": "y", "formula": q("y")}}
        exists_r = {"exists": {"var": "z", "formula": r("z")}}
        all_equal = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {
                "P": ["a", "b"], "Q": ["a", "b"], "R": ["a", "b"]
            },
            "premises": [exists_p, exists_q, exists_r, all_equal],
            "conclusion": exists_r,
        }
        steps = [
            {"id": "exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "exists-q", "formula": exists_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "exists-r", "formula": exists_r, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "all-equal", "formula": all_equal, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "outer-w1", "formula": p("w1"),
             "rule": "exists_assumption", "witness": "w1",
             "scope": "scope-w1", "from": ["exists-p"]},
            {"id": "middle-w2", "formula": q("w2"),
             "rule": "exists_assumption", "witness": "w2",
             "scope": "scope-w2", "from": ["exists-q"]},
            {"id": "inner-w3", "formula": r("w3"),
             "rule": "exists_assumption", "witness": "w3",
             "scope": "scope-w3", "from": ["exists-r"]},
            {"id": "eq-first", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["w1", "v"]}}},
             "rule": "forall_elim", "individual": "w1", "from": ["all-equal"]},
            {"id": "w1-equals-w3", "formula": {"equals": ["w1", "w3"]},
             "rule": "forall_elim", "individual": "w3", "from": ["eq-first"]},
            {"id": "rewrite-r-to-w1", "formula": r("w1"),
             "rule": "equality_elim", "from": ["w1-equals-w3", "inner-w3"]},
            {"id": "close-w3", "formula": r("w1"), "rule": "exists_elim",
             "discharge": "scope-w3", "from": ["exists-r", "rewrite-r-to-w1"]},
            {"id": "package-r", "formula": exists_r, "rule": "exists_intro",
             "individual": "w1", "from": ["close-w3"]},
            {"id": "close-w2", "formula": exists_r, "rule": "exists_elim",
             "discharge": "scope-w2", "from": ["exists-q", "package-r"]},
            {"id": "close-w1", "formula": exists_r, "rule": "exists_elim",
             "discharge": "scope-w1", "from": ["exists-p", "close-w2"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # Each discharged scope invalidates every line that depended on it.
        for line_id, label in [
            ("inner-w3", "inner witness"),
            ("middle-w2", "middle witness"),
            ("outer-w1", "outer witness"),
        ]:
            mutated = {"steps": [*steps, {
                "id": "reuse-" + line_id, "formula": exists_r,
                "rule": "exists_intro", "individual": "w1", "from": [line_id],
            }]}
            passed, reason = _verify_predicate_proof(expected, mutated)
            self.assertFalse(passed, label + " line remained visible after discharge")
            self.assertIn("outside the active assumption scopes", reason)

        # The innermost witness must not escape through its own discharge.
        inner_leak = {"steps": [*steps[:10], {
            "id": "bad-close-w3", "formula": r("w3"), "rule": "exists_elim",
            "discharge": "scope-w3", "from": ["exists-r", "inner-w3"],
        }]}
        passed, reason = _verify_predicate_proof(expected, inner_leak)
        self.assertFalse(passed, "the innermost witness escaped exists_elim")
        self.assertIn("invalid 'exists_elim'", reason)

        # The middle scope cannot close while the innermost scope is active.
        wrong_order = {"steps": [
            *steps[:10],
            {"id": "package-r-before-inner-close", "formula": exists_r,
             "rule": "exists_intro", "individual": "w1",
             "from": ["rewrite-r-to-w1"]},
            {"id": "close-w2-too-early", "formula": exists_r,
             "rule": "exists_elim", "discharge": "scope-w2",
             "from": ["exists-q", "package-r-before-inner-close"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, wrong_order)
        self.assertFalse(passed, "middle existential scope closed before inner scope")
        self.assertIn("invalid 'exists_elim'", reason)


    def test_three_nested_witnesses_chain_two_equalities_before_ordered_discharge(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, term: {
            "atom": {"predicate": relation, "args": [term]}
        }
        p, q, r = (lambda term: atom(name, term) for name in ("P", "Q", "R"))
        exists_p = {"exists": {"var": "x", "formula": p("x")}}
        exists_q = {"exists": {"var": "y", "formula": q("y")}}
        exists_r = {"exists": {"var": "z", "formula": r("z")}}
        all_equal = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {
                "P": ["a", "b"], "Q": ["a", "b"], "R": ["a", "b"]
            },
            "premises": [exists_p, exists_q, exists_r, all_equal],
            "conclusion": exists_r,
        }
        steps = [
            {"id": "prem-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "prem-q", "formula": exists_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "prem-r", "formula": exists_r, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "prem-eq", "formula": all_equal, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "w1", "formula": p("w1"), "rule": "exists_assumption",
             "witness": "w1", "scope": "s1", "from": ["prem-p"]},
            {"id": "w2", "formula": q("w2"), "rule": "exists_assumption",
             "witness": "w2", "scope": "s2", "from": ["prem-q"]},
            {"id": "w3", "formula": r("w3"), "rule": "exists_assumption",
             "witness": "w3", "scope": "s3", "from": ["prem-r"]},
            {"id": "eq-u-w1", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["w1", "v"]}}},
             "rule": "forall_elim", "individual": "w1", "from": ["prem-eq"]},
            {"id": "w1-eq-w2", "formula": {"equals": ["w1", "w2"]},
             "rule": "forall_elim", "individual": "w2", "from": ["eq-u-w1"]},
            {"id": "eq-u-w2", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["w2", "v"]}}},
             "rule": "forall_elim", "individual": "w2", "from": ["prem-eq"]},
            {"id": "w2-eq-w3", "formula": {"equals": ["w2", "w3"]},
             "rule": "forall_elim", "individual": "w3", "from": ["eq-u-w2"]},
            {"id": "rewrite-w3-to-w2", "formula": r("w2"),
             "rule": "equality_elim", "from": ["w2-eq-w3", "w3"]},
            {"id": "rewrite-w2-to-w1", "formula": r("w1"),
             "rule": "equality_elim", "from": ["w1-eq-w2", "rewrite-w3-to-w2"]},
            {"id": "close-s3", "formula": r("w1"), "rule": "exists_elim",
             "discharge": "s3", "from": ["prem-r", "rewrite-w2-to-w1"]},
            {"id": "package-exists-r", "formula": exists_r,
             "rule": "exists_intro", "individual": "w1", "from": ["close-s3"]},
            {"id": "close-s2", "formula": exists_r, "rule": "exists_elim",
             "discharge": "s2", "from": ["prem-q", "package-exists-r"]},
            {"id": "close-s1", "formula": exists_r, "rule": "exists_elim",
             "discharge": "s1", "from": ["prem-p", "close-s2"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # Both equality links are necessary: bypassing the second rewrite
        # cannot justify the asserted R(w1) branch result.
        skipped_link = [dict(step) for step in steps]
        skipped_link[12] = {
            "id": "rewrite-w2-to-w1", "formula": r("w1"),
            "rule": "equality_elim", "from": ["w1-eq-w2", "w3"],
        }
        passed, reason = _verify_predicate_proof(expected, {"steps": skipped_link})
        self.assertFalse(passed, "the proof accepted a rewrite that skipped the intermediate term")
        self.assertIn("invalid 'equality_elim'", reason)

        # The middle witness cannot be discharged while the innermost scope is open.
        wrong_order = {"steps": [
            *steps[:13],
            {"id": "package-before-inner-close", "formula": exists_r,
             "rule": "exists_intro", "individual": "w1",
             "from": ["rewrite-w2-to-w1"]},
            {"id": "close-s2-early", "formula": exists_r, "rule": "exists_elim",
             "discharge": "s2", "from": ["prem-q", "package-before-inner-close"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, wrong_order)
        self.assertFalse(passed, "middle witness closed before innermost witness")
        self.assertIn("invalid 'exists_elim'", reason)


    def test_three_witness_two_equality_chain_reductio_then_implication_discharge(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, *terms: {
            "atom": {"predicate": relation, "args": list(terms)}
        }
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "x", "formula": atom("Q", "x")}}
        exists_u = {"exists": {"var": "x", "formula": atom("U", "x")}}
        equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        source = {"forall": {"var": "t", "formula": {
            "implies": [atom("S", "t"), atom("R", "a", "t")]
        }}}
        rewrite_once = {"forall": {"var": "t", "formula": {
            "implies": [atom("S", "t"), atom("R", "w2", "t")]
        }}}
        rewrite_twice = {"forall": {"var": "t", "formula": {
            "implies": [atom("S", "t"), atom("R", "w3", "t")]
        }}}
        condition = atom("S", "b")
        result = {"exists": {"var": "z", "formula": atom("R", "z", "b")}}
        negated_result = {"not": result}
        conclusion = {"implies": [condition, result]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {
                "P": ["a"], "Q": ["a"], "U": ["a"], "S": ["b"]
            },
            "relations": {"R": [["a", "b"]]},
            "premises": [exists_p, exists_q, exists_u, equality, source],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "prem-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "prem-q", "formula": exists_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "prem-u", "formula": exists_u, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "prem-eq", "formula": equality, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "prem-source", "formula": source, "rule": "premise",
             "premise_index": 4, "from": []},
            {"id": "open-condition", "formula": condition, "rule": "assumption",
             "scope": "condition-scope", "from": []},
            {"id": "open-w1", "formula": atom("P", "w1"),
             "rule": "exists_assumption", "witness": "w1",
             "scope": "scope-w1", "from": ["prem-p"]},
            {"id": "open-w2", "formula": atom("Q", "w2"),
             "rule": "exists_assumption", "witness": "w2",
             "scope": "scope-w2", "from": ["prem-q"]},
            {"id": "open-w3", "formula": atom("U", "w3"),
             "rule": "exists_assumption", "witness": "w3",
             "scope": "scope-w3", "from": ["prem-u"]},
            {"id": "assume-not-result", "formula": negated_result,
             "rule": "assumption", "scope": "reductio-scope", "from": []},
            {"id": "eq-a-prefix", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["a", "v"]}}},
             "rule": "forall_elim", "individual": "a", "from": ["prem-eq"]},
            {"id": "a-eq-w2", "formula": {"equals": ["a", "w2"]},
             "rule": "forall_elim", "individual": "w2", "from": ["eq-a-prefix"]},
            {"id": "eq-w2-prefix", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["w2", "v"]}}},
             "rule": "forall_elim", "individual": "w2", "from": ["prem-eq"]},
            {"id": "w2-eq-w3", "formula": {"equals": ["w2", "w3"]},
             "rule": "forall_elim", "individual": "w3", "from": ["eq-w2-prefix"]},
            {"id": "rewrite-a-to-w2", "formula": rewrite_once,
             "rule": "equality_elim", "from": ["a-eq-w2", "prem-source"]},
            {"id": "rewrite-w2-to-w3", "formula": rewrite_twice,
             "rule": "equality_elim", "from": ["w2-eq-w3", "rewrite-a-to-w2"]},
            {"id": "instantiate-source", "formula": {
                "implies": [condition, atom("R", "w3", "b")]
            }, "rule": "forall_elim", "individual": "b",
             "from": ["rewrite-w2-to-w3"]},
            {"id": "derive-relation", "formula": atom("R", "w3", "b"),
             "rule": "modus_ponens", "from": ["instantiate-source", "open-condition"]},
            {"id": "package-result", "formula": result, "rule": "exists_intro",
             "individual": "w3", "from": ["derive-relation"]},
            {"id": "contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["package-result", "assume-not-result"]},
            {"id": "close-reductio", "formula": result,
             "rule": "proof_by_contradiction", "discharge": "reductio-scope",
             "from": ["contradiction"]},
            {"id": "close-w3", "formula": result, "rule": "exists_elim",
             "discharge": "scope-w3", "from": ["prem-u", "close-reductio"]},
            {"id": "close-w2", "formula": result, "rule": "exists_elim",
             "discharge": "scope-w2", "from": ["prem-q", "close-w3"]},
            {"id": "close-w1", "formula": result, "rule": "exists_elim",
             "discharge": "scope-w1", "from": ["prem-p", "close-w2"]},
            {"id": "close-condition", "formula": conclusion,
             "rule": "implication_intro", "discharge": "condition-scope",
             "from": ["open-condition", "close-w1"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # Both equality links must be applied in sequence.
        skipped_rewrite = [dict(step) for step in steps]
        skipped_rewrite[15] = {
            "id": "rewrite-w2-to-w3", "formula": rewrite_twice,
            "rule": "equality_elim", "from": ["w2-eq-w3", "prem-source"],
        }
        passed, reason = _verify_predicate_proof(expected, {"steps": skipped_rewrite})
        self.assertFalse(passed, "the second equality rewrite skipped its intermediate source")
        self.assertIn("invalid 'equality_elim' derivation", reason)

        # Reductio must close before any existential witness can be discharged.
        premature_witness = [dict(step) for step in steps]
        premature_witness[20] = dict(premature_witness[20], discharge="scope-w3")
        passed, reason = _verify_predicate_proof(expected, {"steps": premature_witness})
        self.assertFalse(passed, "the innermost witness closed before reductio")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)

        # The ordinary implication assumption must outlive all three witnesses.
        premature_condition = [dict(step) for step in steps]
        premature_condition[22] = dict(premature_condition[22], discharge="condition-scope")
        passed, reason = _verify_predicate_proof(expected, {"steps": premature_condition})
        self.assertFalse(passed, "the implication assumption closed as an existential scope")
        self.assertIn("invalid 'exists_elim' derivation", reason)

        # The innermost witness must not leak through reductio or exists_elim.
        witness_leak = [dict(step) for step in steps]
        witness_leak[20] = dict(witness_leak[20], formula={
            "exists": {"var": "z", "formula": atom("R", "z", "w3")}
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": witness_leak})
        self.assertFalse(passed, "the innermost witness leaked from reductio")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)


    def test_three_existential_witnesses_two_equalities_nested_reductio_scopes(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, *terms: {
            "atom": {"predicate": relation, "args": list(terms)}
        }
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "x", "formula": atom("Q", "x")}}
        exists_u = {"exists": {"var": "x", "formula": atom("U", "x")}}
        equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        source = {"forall": {"var": "t", "formula": {
            "implies": [atom("S", "t"), atom("R", "a", "t")]
        }}}
        rewrite_once = {"forall": {"var": "t", "formula": {
            "implies": [atom("S", "t"), atom("R", "w2", "t")]
        }}}
        rewrite_twice = {"forall": {"var": "t", "formula": {
            "implies": [atom("S", "t"), atom("R", "w3", "t")]
        }}}
        condition = atom("S", "b")
        relation_result = atom("R", "w3", "b")
        negated_relation = {"not": relation_result}
        result = {"exists": {"var": "z", "formula": atom("R", "z", "b")}}
        negated_result = {"not": result}
        conclusion = {"implies": [condition, result]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {
                "P": ["a"], "Q": ["a"], "U": ["a"], "S": ["b"]
            },
            "relations": {"R": [["a", "b"]]},
            "premises": [exists_p, exists_q, exists_u, equality, source],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "prem-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "prem-q", "formula": exists_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "prem-u", "formula": exists_u, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "prem-eq", "formula": equality, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "prem-source", "formula": source, "rule": "premise",
             "premise_index": 4, "from": []},
            {"id": "open-condition", "formula": condition, "rule": "assumption",
             "scope": "condition-scope", "from": []},
            {"id": "open-w1", "formula": atom("P", "w1"),
             "rule": "exists_assumption", "witness": "w1",
             "scope": "scope-w1", "from": ["prem-p"]},
            {"id": "open-w2", "formula": atom("Q", "w2"),
             "rule": "exists_assumption", "witness": "w2",
             "scope": "scope-w2", "from": ["prem-q"]},
            {"id": "open-w3", "formula": atom("U", "w3"),
             "rule": "exists_assumption", "witness": "w3",
             "scope": "scope-w3", "from": ["prem-u"]},
            {"id": "assume-not-exists", "formula": negated_result,
             "rule": "assumption", "scope": "outer-reductio", "from": []},
            {"id": "eq-a-prefix", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["a", "v"]}}},
             "rule": "forall_elim", "individual": "a", "from": ["prem-eq"]},
            {"id": "a-eq-w2", "formula": {"equals": ["a", "w2"]},
             "rule": "forall_elim", "individual": "w2", "from": ["eq-a-prefix"]},
            {"id": "eq-w2-prefix", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["w2", "v"]}}},
             "rule": "forall_elim", "individual": "w2", "from": ["prem-eq"]},
            {"id": "w2-eq-w3", "formula": {"equals": ["w2", "w3"]},
             "rule": "forall_elim", "individual": "w3", "from": ["eq-w2-prefix"]},
            {"id": "rewrite-a-w2", "formula": rewrite_once,
             "rule": "equality_elim", "from": ["a-eq-w2", "prem-source"]},
            {"id": "rewrite-w2-w3", "formula": rewrite_twice,
             "rule": "equality_elim", "from": ["w2-eq-w3", "rewrite-a-w2"]},
            {"id": "instantiate-source", "formula": {
                "implies": [condition, relation_result]
            }, "rule": "forall_elim", "individual": "b",
             "from": ["rewrite-w2-w3"]},
            {"id": "derive-relation", "formula": relation_result,
             "rule": "modus_ponens", "from": ["instantiate-source", "open-condition"]},
            {"id": "assume-not-relation", "formula": negated_relation,
             "rule": "assumption", "scope": "inner-reductio", "from": []},
            {"id": "inner-contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["derive-relation", "assume-not-relation"]},
            {"id": "close-inner-reductio", "formula": relation_result,
             "rule": "proof_by_contradiction", "discharge": "inner-reductio",
             "from": ["inner-contradiction"]},
            {"id": "package-result", "formula": result, "rule": "exists_intro",
             "individual": "w3", "from": ["close-inner-reductio"]},
            {"id": "outer-contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["package-result", "assume-not-exists"]},
            {"id": "close-outer-reductio", "formula": result,
             "rule": "proof_by_contradiction", "discharge": "outer-reductio",
             "from": ["outer-contradiction"]},
            {"id": "close-w3", "formula": result, "rule": "exists_elim",
             "discharge": "scope-w3", "from": ["prem-u", "close-outer-reductio"]},
            {"id": "close-w2", "formula": result, "rule": "exists_elim",
             "discharge": "scope-w2", "from": ["prem-q", "close-w3"]},
            {"id": "close-w1", "formula": result, "rule": "exists_elim",
             "discharge": "scope-w1", "from": ["prem-p", "close-w2"]},
            {"id": "close-condition", "formula": conclusion,
             "rule": "implication_intro", "discharge": "condition-scope",
             "from": ["open-condition", "close-w1"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The inner reductio may close only its own assumption, not the outer
        # reductio or an enclosing existential witness.
        wrong_inner_discharge = [dict(step) for step in steps]
        wrong_inner_discharge[20] = dict(
            wrong_inner_discharge[20], discharge="outer-reductio"
        )
        passed, reason = _verify_predicate_proof(expected, {"steps": wrong_inner_discharge})
        self.assertFalse(passed, "inner reductio discharged the outer negated-result scope")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)

        wrong_outer_discharge = [dict(step) for step in steps]
        wrong_outer_discharge[23] = dict(
            wrong_outer_discharge[23], discharge="scope-w3"
        )
        passed, reason = _verify_predicate_proof(expected, {"steps": wrong_outer_discharge})
        self.assertFalse(passed, "outer reductio discharged an existential witness scope")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)

        # The outer reductio cannot close before its inner reductio has closed.
        outer_before_inner = [dict(step) for step in steps[:20]]
        outer_before_inner.extend([
            {"id": "premature-outer", "formula": result,
             "rule": "proof_by_contradiction", "discharge": "outer-reductio",
             "from": ["inner-contradiction"]},
        ])
        passed, reason = _verify_predicate_proof(expected, {"steps": outer_before_inner})
        self.assertFalse(passed, "outer reductio closed while the inner reductio remained active")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)

        # Neither reductio may export a temporary witness in its result.
        leaked = [dict(step) for step in steps]
        leaked[23] = dict(leaked[23], formula=atom("R", "w3", "b"))
        passed, reason = _verify_predicate_proof(expected, {"steps": leaked})
        self.assertFalse(passed, "outer reductio exported the innermost existential witness")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)

        # A line depending on the inner reductio assumption is unavailable
        # after that assumption has been discharged.
        stale_inner_line = [dict(step) for step in steps]
        stale_inner_line.append({
            "id": "reuse-inner-assumption", "formula": result,
            "rule": "exists_intro", "individual": "w3",
            "from": ["inner-contradiction"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": stale_inner_line})
        self.assertFalse(passed, "closed inner reductio dependency remained visible")
        self.assertIn("outside the active assumption scopes", reason)


    def test_existential_witness_nested_inside_reductio_with_equality_rewrite(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, *terms: {
            "atom": {"predicate": relation, "args": list(terms)}
        }
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "y", "formula": atom("Q", "y")}}
        equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        witness_q = atom("Q", "w1")
        witness_q_inner = atom("Q", "w2")
        result = {"exists": {"var": "z", "formula": atom("Q", "z")}}
        negated_result = {"not": result}
        negated_witness_q = {"not": witness_q}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["a"]},
            "premises": [exists_p, exists_q, equality],
            "conclusion": result,
        }
        steps = [
            {"id": "prem-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "prem-q", "formula": exists_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "prem-eq", "formula": equality, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "open-w1", "formula": atom("P", "w1"),
             "rule": "exists_assumption", "witness": "w1",
             "scope": "scope-w1", "from": ["prem-p"]},
            {"id": "assume-not-result", "formula": negated_result,
             "rule": "assumption", "scope": "outer-reductio", "from": []},
            {"id": "assume-not-qw1", "formula": negated_witness_q,
             "rule": "assumption", "scope": "inner-reductio", "from": []},
            {"id": "open-w2", "formula": witness_q_inner,
             "rule": "exists_assumption", "witness": "w2",
             "scope": "scope-w2", "from": ["prem-q"]},
            {"id": "eq-prefix", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["w1", "v"]}}},
             "rule": "forall_elim", "individual": "w1", "from": ["prem-eq"]},
            {"id": "w1-eq-w2", "formula": {"equals": ["w1", "w2"]},
             "rule": "forall_elim", "individual": "w2", "from": ["eq-prefix"]},
            {"id": "rewrite-w2-to-w1", "formula": witness_q,
             "rule": "equality_elim", "from": ["w1-eq-w2", "open-w2"]},
            {"id": "close-w2", "formula": witness_q,
             "rule": "exists_elim", "discharge": "scope-w2",
             "from": ["prem-q", "rewrite-w2-to-w1"]},
            {"id": "inner-contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["close-w2", "assume-not-qw1"]},
            {"id": "close-inner-reductio", "formula": witness_q,
             "rule": "proof_by_contradiction", "discharge": "inner-reductio",
             "from": ["inner-contradiction"]},
            {"id": "package-result", "formula": result, "rule": "exists_intro",
             "individual": "w1", "from": ["close-inner-reductio"]},
            {"id": "outer-contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["package-result", "assume-not-result"]},
            {"id": "close-outer-reductio", "formula": result,
             "rule": "proof_by_contradiction", "discharge": "outer-reductio",
             "from": ["outer-contradiction"]},
            {"id": "close-w1", "formula": result, "rule": "exists_elim",
             "discharge": "scope-w1", "from": ["prem-p", "close-outer-reductio"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The inner reductio cannot close while the existential witness
        # introduced inside it is still active.
        premature_inner_close = [dict(step) for step in steps[:10]]
        premature_inner_close.extend([
            {"id": "premature-contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["rewrite-w2-to-w1", "assume-not-qw1"]},
            {"id": "premature-inner-close", "formula": witness_q,
             "rule": "proof_by_contradiction", "discharge": "inner-reductio",
             "from": ["premature-contradiction"]},
        ])
        passed, reason = _verify_predicate_proof(
            expected, {"steps": premature_inner_close}
        )
        self.assertFalse(passed, "inner reductio closed before its nested witness")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)

        # exists_elim must not export the local w2 witness.
        leaked_witness = [dict(step) for step in steps]
        leaked_witness[10] = dict(leaked_witness[10], formula=witness_q_inner)
        passed, reason = _verify_predicate_proof(expected, {"steps": leaked_witness})
        self.assertFalse(passed, "nested witness escaped through exists_elim")
        self.assertIn("invalid 'exists_elim' derivation", reason)

        # A line derived from w2 is unavailable after its existential scope closes.
        stale_nested_line = [dict(step) for step in steps]
        stale_nested_line.append({
            "id": "reuse-closed-w2", "formula": result,
            "rule": "exists_intro", "individual": "w2",
            "from": ["rewrite-w2-to-w1"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": stale_nested_line})
        self.assertFalse(passed, "a line depending on closed w2 remained reusable")
        self.assertIn("outside the active assumption scopes", reason)


    def test_two_reductio_scopes_with_witnesses_at_distinct_depths_and_equality_chain(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, *terms: {
            "atom": {"predicate": relation, "args": list(terms)}
        }
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "y", "formula": atom("Q", "y")}}
        equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        result = {"exists": {"var": "z", "formula": atom("Q", "z")}}
        negated_result = {"not": result}
        q_w1 = atom("Q", "w1")
        q_w2 = atom("Q", "w2")
        q_w3 = atom("Q", "w3")
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["a"]},
            "premises": [exists_p, exists_q, equality],
            "conclusion": result,
        }
        steps = [
            {"id": "prem-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "prem-q", "formula": exists_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "prem-eq", "formula": equality, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "open-w1", "formula": atom("P", "w1"),
             "rule": "exists_assumption", "witness": "w1",
             "scope": "scope-w1", "from": ["prem-p"]},
            {"id": "assume-not-result", "formula": negated_result,
             "rule": "assumption", "scope": "outer-reductio", "from": []},
            {"id": "open-w2", "formula": q_w2,
             "rule": "exists_assumption", "witness": "w2",
             "scope": "scope-w2", "from": ["prem-q"]},
            {"id": "assume-not-qw1", "formula": {"not": q_w1},
             "rule": "assumption", "scope": "inner-reductio", "from": []},
            {"id": "open-w3", "formula": q_w3,
             "rule": "exists_assumption", "witness": "w3",
             "scope": "scope-w3", "from": ["prem-q"]},
            {"id": "eq-u-w1", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["w1", "v"]}}},
             "rule": "forall_elim", "individual": "w1", "from": ["prem-eq"]},
            {"id": "eq-w1-w2", "formula": {"equals": ["w1", "w2"]},
             "rule": "forall_elim", "individual": "w2", "from": ["eq-u-w1"]},
            {"id": "eq-u-w2", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["w2", "v"]}}},
             "rule": "forall_elim", "individual": "w2", "from": ["prem-eq"]},
            {"id": "eq-w2-w3", "formula": {"equals": ["w2", "w3"]},
             "rule": "forall_elim", "individual": "w3", "from": ["eq-u-w2"]},
            {"id": "rewrite-w3-to-w2", "formula": q_w2,
             "rule": "equality_elim", "from": ["eq-w2-w3", "open-w3"]},
            {"id": "rewrite-w2-to-w1", "formula": q_w1,
             "rule": "equality_elim", "from": ["eq-w1-w2", "rewrite-w3-to-w2"]},
            {"id": "close-w3", "formula": q_w1, "rule": "exists_elim",
             "discharge": "scope-w3", "from": ["prem-q", "rewrite-w2-to-w1"]},
            {"id": "inner-contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["close-w3", "assume-not-qw1"]},
            {"id": "close-inner-reductio", "formula": q_w1,
             "rule": "proof_by_contradiction", "discharge": "inner-reductio",
             "from": ["inner-contradiction"]},
            {"id": "package-result", "formula": result, "rule": "exists_intro",
             "individual": "w1", "from": ["close-inner-reductio"]},
            {"id": "close-w2", "formula": result, "rule": "exists_elim",
             "discharge": "scope-w2", "from": ["prem-q", "package-result"]},
            {"id": "outer-contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["close-w2", "assume-not-result"]},
            {"id": "close-outer-reductio", "formula": result,
             "rule": "proof_by_contradiction", "discharge": "outer-reductio",
             "from": ["outer-contradiction"]},
            {"id": "close-w1", "formula": result, "rule": "exists_elim",
             "discharge": "scope-w1", "from": ["prem-p", "close-outer-reductio"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The outer reductio cannot close while the witness opened between
        # the two reductio scopes remains active.
        premature_outer = [dict(step) for step in steps[:18]]
        premature_outer.extend([
            {"id": "premature-outer-contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["package-result", "assume-not-result"]},
            {"id": "premature-outer-close", "formula": result,
             "rule": "proof_by_contradiction", "discharge": "outer-reductio",
             "from": ["premature-outer-contradiction"]},
        ])
        passed, reason = _verify_predicate_proof(expected, {"steps": premature_outer})
        self.assertFalse(passed, "outer reductio closed while w2 remained active")
        self.assertIn("invalid 'proof_by_contradiction' derivation", reason)

        # A derivation depending on the innermost witness cannot be reused
        # after that witness scope has been discharged.
        stale_w3 = [dict(step) for step in steps]
        stale_w3.append({
            "id": "reuse-closed-w3", "formula": result,
            "rule": "exists_intro", "individual": "w3",
            "from": ["open-w3"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": stale_w3})
        self.assertFalse(passed, "a line depending on closed w3 remained reusable")
        self.assertIn("outside the active assumption scopes", reason)



    def test_forall_intro_ignores_bound_eigenname_in_active_assumption_but_rejects_free_use(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, *terms: {
            "atom": {"predicate": relation, "args": list(terms)}
        }
        universal_p = {"forall": {"var": "x", "formula": atom("P", "x")}}
        bound_assumption = {"forall": {"var": "a", "formula": atom("Q", "a")}}
        generalized_p = {"forall": {"var": "y", "formula": atom("P", "y")}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a", "b"], "Q": ["a", "b"]},
            "premises": [universal_p],
            "conclusion": {"implies": [bound_assumption, generalized_p]},
        }
        steps = [
            {"id": "universal-premise", "formula": universal_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "open-bound-assumption", "formula": bound_assumption,
             "rule": "assumption", "scope": "bound-assumption", "from": []},
            {"id": "instantiate-at-a", "formula": atom("P", "a"),
             "rule": "forall_elim", "individual": "a", "from": ["universal-premise"]},
            {"id": "generalize-a", "formula": generalized_p,
             "rule": "forall_intro", "individual": "a", "variable": "y",
             "from": ["instantiate-at-a"]},
            {"id": "close-assumption", "formula": expected["conclusion"],
             "rule": "implication_intro", "discharge": "bound-assumption",
             "from": ["open-bound-assumption", "generalize-a"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The same spelling is no longer protected when it occurs freely in
        # an active assumption: generalization must then be rejected.
        free_assumption = atom("Q", "a")
        negative = [dict(step) for step in steps[:3]]
        negative[1]["formula"] = free_assumption
        negative[1]["scope"] = "free-assumption"
        negative.append({
            "id": "invalid-generalize-a", "formula": generalized_p,
            "rule": "forall_intro", "individual": "a", "variable": "y",
            "from": ["instantiate-at-a"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": negative})
        self.assertFalse(passed, "forall_intro generalized an individual used freely by an active assumption")
        self.assertIn("invalid 'forall_intro' derivation", reason)


    def test_forall_intro_alpha_renames_inner_binder_when_generalizing_to_its_name(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        relation = lambda *terms: {"atom": {"predicate": "R", "args": list(terms)}}
        premise = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": relation("x", "y")}
        }}}
        instantiated = {"exists": {"var": "y", "formula": relation("a", "y")}}
        expected_conclusion = {"forall": {"var": "y", "formula": {
            "exists": {"var": "z", "formula": relation("y", "z")}
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {},
            "relations": {"R": [["a", "a"], ["a", "b"], ["b", "a"], ["b", "b"]]},
            "premises": [premise],
            "conclusion": expected_conclusion,
        }
        steps = [
            {"id": "universal-premise", "formula": premise, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "instantiate-a", "formula": instantiated, "rule": "forall_elim",
             "individual": "a", "from": ["universal-premise"]},
            {"id": "generalize-a-to-y", "formula": expected_conclusion,
             "rule": "forall_intro", "individual": "a", "variable": "y",
             "from": ["instantiate-a"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # A formula that captures the newly introduced free y under the old
        # existential binder is not alpha-equivalent to the intended result.
        captured = {"forall": {"var": "y", "formula": {
            "exists": {"var": "y", "formula": relation("y", "y")}
        }}}
        invalid = [dict(step) for step in steps]
        invalid[-1]["formula"] = captured
        passed, reason = _verify_predicate_proof(expected, {"steps": invalid})
        self.assertFalse(passed, "forall_intro accepted a capture-producing generalization")
        self.assertIn("invalid 'forall_intro' derivation", reason)


    def test_forall_intro_alpha_renames_repeated_shadowed_binders_across_connectives(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        unary = lambda term: {"atom": {"predicate": "P", "args": [term]}}
        binary = lambda left, right: {"atom": {"predicate": "Q", "args": [left, right]}}
        premise = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "and": [unary("x"), {"forall": {"var": "y", "formula": binary("x", "y")}}]
            }}
        }}}
        instantiated = {"exists": {"var": "y", "formula": {
            "and": [unary("a"), {"forall": {"var": "y", "formula": binary("a", "y")}}]
        }}}
        expected_conclusion = {"forall": {"var": "y", "formula": {
            "exists": {"var": "z", "formula": {
                "and": [unary("y"), {"forall": {"var": "x", "formula": binary("y", "x")}}]
            }}
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a", "b"]},
            "relations": {"Q": [["a", "a"], ["a", "b"], ["b", "a"], ["b", "b"]]},
            "premises": [premise],
            "conclusion": expected_conclusion,
        }
        steps = [
            {"id": "universal-premise", "formula": premise, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "instantiate-a", "formula": instantiated, "rule": "forall_elim",
             "individual": "a", "from": ["universal-premise"]},
            {"id": "generalize-a-to-y", "formula": expected_conclusion,
             "rule": "forall_intro", "individual": "a", "variable": "y",
             "from": ["instantiate-a"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        captured = {"forall": {"var": "y", "formula": {
            "exists": {"var": "y", "formula": {
                "and": [unary("y"), {"forall": {"var": "y", "formula": binary("y", "y")}}]
            }}
        }}}
        invalid = [dict(step) for step in steps]
        invalid[-1]["formula"] = captured
        passed, reason = _verify_predicate_proof(expected, {"steps": invalid})
        self.assertFalse(passed, "forall_intro accepted repeated binder capture across connectives")
        self.assertIn("invalid 'forall_intro' derivation", reason)


    def test_forall_intro_inside_existential_elimination_scope(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, term: {"atom": {"predicate": relation, "args": [term]}}
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        p_implies_q = {"forall": {"var": "x", "formula": {
            "implies": [atom("P", "x"), atom("Q", "x")]
        }}}
        universal_equality = {"forall": {"var": "u", "formula": {
            "forall": {"var": "v", "formula": {"equals": ["u", "v"]}}
        }}}
        universal_q = {"forall": {"var": "y", "formula": atom("Q", "y")}}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"]},
            "premises": [exists_p, p_implies_q, universal_equality],
            "conclusion": universal_q,
        }
        steps = [
            {"id": "exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "p-to-q", "formula": p_implies_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "all-equal", "formula": universal_equality, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "open-witness", "formula": atom("P", "w"),
             "rule": "exists_assumption", "witness": "w",
             "scope": "existential-w", "from": ["exists-p"]},
            {"id": "instantiate-p-to-q", "formula": {
                "implies": [atom("P", "w"), atom("Q", "w")]
            }, "rule": "forall_elim", "individual": "w", "from": ["p-to-q"]},
            {"id": "derive-q-w", "formula": atom("Q", "w"),
             "rule": "modus_ponens", "from": ["instantiate-p-to-q", "open-witness"]},
            {"id": "equality-prefix", "formula": {"forall": {"var": "v",
                "formula": {"equals": ["w", "v"]}}},
             "rule": "forall_elim", "individual": "w", "from": ["all-equal"]},
            {"id": "w-equals-a", "formula": {"equals": ["w", "a"]},
             "rule": "forall_elim", "individual": "a", "from": ["equality-prefix"]},
            {"id": "derive-q-a", "formula": atom("Q", "a"),
             "rule": "equality_elim", "from": ["w-equals-a", "derive-q-w"]},
            # a is arbitrary: it occurs neither in the premises nor in the
            # active existential assumption P(w). Generalization is valid
            # even before the temporary witness scope is discharged.
            {"id": "generalize-a", "formula": universal_q,
             "rule": "forall_intro", "individual": "a", "variable": "y",
             "from": ["derive-q-a"]},
            {"id": "close-existential", "formula": universal_q,
             "rule": "exists_elim", "discharge": "existential-w",
             "from": ["exists-p", "generalize-a"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The existential witness itself is not arbitrary: the active
        # witness assumption contains w, so forall_intro must reject it.
        invalid = [dict(step) for step in steps[:6]]
        invalid.append({
            "id": "generalize-witness",
            "formula": universal_q,
            "rule": "forall_intro",
            "individual": "w",
            "variable": "y",
            "from": ["derive-q-w"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": invalid})
        self.assertFalse(passed, "forall_intro generalized an active existential witness")
        self.assertIn("invalid 'forall_intro' derivation", reason)


    def test_forall_exists_does_not_entail_exists_forall_in_countermodel(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_value,
            _predicate_interpretation,
            _verify_predicate_proof,
        )

        atom = lambda *terms: {"atom": {"predicate": "R", "args": list(terms)}}
        premise = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": atom("x", "y")}
        }}}
        invalid_conclusion = {"exists": {"var": "y", "formula": {
            "forall": {"var": "x", "formula": atom("x", "y")}
        }}}

        # A two-element diagonal relation satisfies forall x exists y R(x,y),
        # but has no single y related to every x.
        domain = ["a", "b"]
        predicates, relations, arities = _predicate_interpretation(
            {}, {"R": [["a", "a"], ["b", "b"]]}, domain
        )
        self.assertTrue(_predicate_formula_value(
            premise, predicates, domain, {}, relations, arities
        ))
        self.assertFalse(_predicate_formula_value(
            invalid_conclusion, predicates, domain, {}, relations, arities
        ))

        expected = {
            "domain": domain,
            "predicates": {},
            "relations": {"R": [["a", "a"], ["b", "b"]]},
            "premises": [premise],
            "conclusion": invalid_conclusion,
        }
        # Attempt to turn the witness selected for x=a into a universal
        # witness. The free individual a remains in the open branch
        # assumption, so forall_intro must reject this quantifier-order swap.
        steps = [
            {"id": "premise", "formula": premise, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "instantiate-a", "formula": {
                "exists": {"var": "y", "formula": atom("a", "y")}
            }, "rule": "forall_elim", "individual": "a", "from": ["premise"]},
            {"id": "open-y", "formula": atom("a", "w"),
             "rule": "exists_assumption", "witness": "w",
             "scope": "w-for-a", "from": ["instantiate-a"]},
            {"id": "invalid-generalization", "formula": {
                "forall": {"var": "x", "formula": atom("x", "w")}
            }, "rule": "forall_intro", "individual": "a", "variable": "x",
             "from": ["open-y"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed, "forall-exists premise incorrectly yielded exists-forall conclusion")
        self.assertIn("invalid 'forall_intro' derivation", reason)


    def test_alternating_existential_witness_discharge_then_universal_generalization(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, *terms: {
            "atom": {"predicate": relation, "args": list(terms)}
        }
        forall_exists_r = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": atom("R", "x", "y")}
        }}}
        transform = {"forall": {"var": "x", "formula": {
            "forall": {"var": "y", "formula": {
                "implies": [atom("R", "x", "y"), atom("S", "x", "y")]
            }}
        }}}
        exists_s_a = {"exists": {"var": "y", "formula": atom("S", "a", "y")}}
        conclusion = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": atom("S", "x", "y")}
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {},
            "relations": {"R": [["a", "a"], ["b", "b"]],
                          "S": [["a", "a"], ["b", "b"]]},
            "premises": [forall_exists_r, transform],
            "conclusion": conclusion,
        }
        steps = [
            {"id": "premise-r", "formula": forall_exists_r, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "premise-transform", "formula": transform, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "select-a", "formula": {"exists": {"var": "y",
                "formula": atom("R", "a", "y")}},
             "rule": "forall_elim", "individual": "a", "from": ["premise-r"]},
            {"id": "open-witness", "formula": atom("R", "a", "w"),
             "rule": "exists_assumption", "witness": "w",
             "scope": "w-for-a", "from": ["select-a"]},
            {"id": "transform-at-a", "formula": {"forall": {"var": "y",
                "formula": {"implies": [atom("R", "a", "y"), atom("S", "a", "y")]}}},
             "rule": "forall_elim", "individual": "a", "from": ["premise-transform"]},
            {"id": "transform-at-w", "formula": {
                "implies": [atom("R", "a", "w"), atom("S", "a", "w")]
            }, "rule": "forall_elim", "individual": "w", "from": ["transform-at-a"]},
            {"id": "derive-s", "formula": atom("S", "a", "w"),
             "rule": "modus_ponens", "from": ["transform-at-w", "open-witness"]},
            {"id": "package-exists-s", "formula": exists_s_a,
             "rule": "exists_intro", "individual": "w", "from": ["derive-s"]},
            {"id": "close-witness", "formula": exists_s_a,
             "rule": "exists_elim", "discharge": "w-for-a",
             "from": ["select-a", "package-exists-s"]},
            {"id": "generalize-a", "formula": conclusion,
             "rule": "forall_intro", "individual": "a", "variable": "x",
             "from": ["close-witness"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # Generalizing a while the witness branch R(a,w) remains open is
        # invalid: the arbitrary individual occurs freely in that assumption.
        invalid = [dict(step) for step in steps[:7]]
        invalid.append({
            "id": "premature-generalization",
            "formula": {"forall": {"var": "x", "formula": atom("S", "x", "w")}},
            "rule": "forall_intro",
            "individual": "a",
            "variable": "x",
            "from": ["derive-s"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": invalid})
        self.assertFalse(passed, "forall_intro generalized an individual still present in an open existential branch")
        self.assertIn("invalid 'forall_intro' derivation", reason)


# Audit #309: two independent existential witnesses must close inner-to-outer before generalization.
    def test_two_independent_existential_witnesses_close_before_universal_generalization(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, *terms: {
            "atom": {"predicate": relation, "args": list(terms)}
        }
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "y", "formula": atom("Q", "y")}}
        joint_rule = {"forall": {"var": "x", "formula": {
            "forall": {"var": "y", "formula": {
                "implies": [
                    {"and": [atom("P", "x"), atom("Q", "y")]},
                    atom("G", "x", "y"),
                ]
            }}
        }}}
        arbitrary_rule = {"forall": {"var": "x", "formula": {
            "forall": {"var": "y", "formula": {
                "forall": {"var": "z", "formula": {
                    "implies": [atom("G", "x", "y"), atom("S", "z")]
                }}
            }}
        }}}
        conjunction = {"and": [atom("P", "w1"), atom("Q", "w2")]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["b"], "S": ["a", "b"]},
            "relations": {"G": [["a", "b"]]},
            "premises": [exists_p, exists_q, joint_rule, arbitrary_rule],
            "conclusion": {"forall": {"var": "z", "formula": atom("S", "z")}},
        }
        s_a = atom("S", "a")
        universal_s = expected["conclusion"]
        steps = [
            {"id": "prem-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "prem-q", "formula": exists_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "prem-joint", "formula": joint_rule, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "prem-arbitrary", "formula": arbitrary_rule, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "open-w1", "formula": atom("P", "w1"),
             "rule": "exists_assumption", "witness": "w1",
             "scope": "outer-w1", "from": ["prem-p"]},
            {"id": "open-w2", "formula": atom("Q", "w2"),
             "rule": "exists_assumption", "witness": "w2",
             "scope": "inner-w2", "from": ["prem-q"]},
            {"id": "combine-witnesses", "formula": conjunction,
             "rule": "and_intro", "from": ["open-w1", "open-w2"]},
            {"id": "joint-at-w1", "formula": {"forall": {"var": "y", "formula": {
                "implies": [{"and": [atom("P", "w1"), atom("Q", "y")]},
                            atom("G", "w1", "y")]
            }}}, "rule": "forall_elim", "individual": "w1",
             "from": ["prem-joint"]},
            {"id": "joint-at-both", "formula": {
                "implies": [conjunction, atom("G", "w1", "w2")]
            }, "rule": "forall_elim", "individual": "w2",
             "from": ["joint-at-w1"]},
            {"id": "derive-g", "formula": atom("G", "w1", "w2"),
             "rule": "modus_ponens", "from": ["joint-at-both", "combine-witnesses"]},
            {"id": "arbitrary-at-w1", "formula": {"forall": {"var": "y", "formula": {
                "forall": {"var": "z", "formula": {
                    "implies": [atom("G", "w1", "y"), atom("S", "z")]
                }}
            }}}, "rule": "forall_elim", "individual": "w1",
             "from": ["prem-arbitrary"]},
            {"id": "arbitrary-at-w2", "formula": {"forall": {"var": "z", "formula": {
                "implies": [atom("G", "w1", "w2"), atom("S", "z")]
            }}}, "rule": "forall_elim", "individual": "w2",
             "from": ["arbitrary-at-w1"]},
            {"id": "arbitrary-at-a", "formula": {
                "implies": [atom("G", "w1", "w2"), s_a]
            }, "rule": "forall_elim", "individual": "a",
             "from": ["arbitrary-at-w2"]},
            {"id": "derive-s-a", "formula": s_a, "rule": "modus_ponens",
             "from": ["arbitrary-at-a", "derive-g"]},
            {"id": "close-w2", "formula": s_a, "rule": "exists_elim",
             "discharge": "inner-w2", "from": ["prem-q", "derive-s-a"]},
            {"id": "close-w1", "formula": s_a, "rule": "exists_elim",
             "discharge": "outer-w1", "from": ["prem-p", "close-w2"]},
            {"id": "generalize-a", "formula": universal_s,
             "rule": "forall_intro", "individual": "a", "variable": "z",
             "from": ["close-w1"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The outer witness cannot be discharged while the inner witness
        # scope is still active, even when the branch result is witness-free.
        wrong_order = [dict(step) for step in steps]
        wrong_order[14] = dict(wrong_order[14], discharge="outer-w1",
                               **{"from": ["prem-p", "derive-s-a"]})
        passed, reason = _verify_predicate_proof(expected, {"steps": wrong_order})
        self.assertFalse(passed, "outer existential witness was discharged before inner witness")
        self.assertIn("invalid 'exists_elim' derivation", reason)

        # A derivation that still depends on the inner witness cannot be
        # reused after its scope closes, even when its result S(a) is closed.
        stale_inner = [dict(step) for step in steps]
        stale_inner.insert(15, {
            "id": "reuse-closed-w2",
            "formula": s_a,
            "rule": "modus_ponens",
            "from": ["arbitrary-at-a", "derive-g"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": stale_inner})
        self.assertFalse(passed, "a derivation depending on the closed inner witness was reused")
        self.assertIn("outside the active assumption scopes", reason)


    def test_three_existential_witnesses_partial_discharge_preserves_only_outer_dependencies(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, *terms: {
            "atom": {"predicate": relation, "args": list(terms)}
        }
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "y", "formula": atom("Q", "y")}}
        exists_u = {"exists": {"var": "z", "formula": atom("U", "z")}}
        joint_rule = {"forall": {"var": "x", "formula": {
            "forall": {"var": "y", "formula": {
                "implies": [
                    {"and": [atom("P", "x"), atom("Q", "y")]},
                    atom("G", "x", "y"),
                ]
            }}
        }}}
        h_rule = {"forall": {"var": "x", "formula": {
            "forall": {"var": "y", "formula": {
                "implies": [atom("G", "x", "y"), atom("H", "a")]
            }}
        }}}
        all_s = {"forall": {"var": "z", "formula": atom("S", "z")}}
        conjunction = {"and": [atom("P", "w1"), atom("Q", "w2")]}
        g_witnesses = atom("G", "w1", "w2")
        h_a = atom("H", "a")
        s_a = atom("S", "a")
        expected = {
            "domain": ["a", "b"],
            "predicates": {
                "P": ["a"], "Q": ["b"], "U": ["a"],
                "H": ["a"], "S": ["a", "b"],
            },
            "relations": {"G": [["a", "b"]]},
            "premises": [exists_p, exists_q, exists_u, joint_rule, h_rule, all_s],
            "conclusion": s_a,
        }
        steps = [
            {"id": "prem-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "prem-q", "formula": exists_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "prem-u", "formula": exists_u, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "prem-joint", "formula": joint_rule, "rule": "premise",
             "premise_index": 3, "from": []},
            {"id": "prem-h", "formula": h_rule, "rule": "premise",
             "premise_index": 4, "from": []},
            {"id": "prem-all-s", "formula": all_s, "rule": "premise",
             "premise_index": 5, "from": []},
            {"id": "open-w1", "formula": atom("P", "w1"),
             "rule": "exists_assumption", "witness": "w1",
             "scope": "outer-w1", "from": ["prem-p"]},
            {"id": "open-w2", "formula": atom("Q", "w2"),
             "rule": "exists_assumption", "witness": "w2",
             "scope": "middle-w2", "from": ["prem-q"]},
            {"id": "open-w3", "formula": atom("U", "w3"),
             "rule": "exists_assumption", "witness": "w3",
             "scope": "inner-w3", "from": ["prem-u"]},
            {"id": "combine-w1-w2", "formula": conjunction,
             "rule": "and_intro", "from": ["open-w1", "open-w2"]},
            {"id": "joint-at-w1", "formula": {"forall": {"var": "y", "formula": {
                "implies": [{"and": [atom("P", "w1"), atom("Q", "y")]},
                            atom("G", "w1", "y")]
            }}}, "rule": "forall_elim", "individual": "w1",
             "from": ["prem-joint"]},
            {"id": "joint-at-both", "formula": {
                "implies": [conjunction, g_witnesses]
            }, "rule": "forall_elim", "individual": "w2",
             "from": ["joint-at-w1"]},
            {"id": "derive-g", "formula": g_witnesses, "rule": "modus_ponens",
             "from": ["joint-at-both", "combine-w1-w2"]},
            {"id": "h-at-w1", "formula": {"forall": {"var": "y", "formula": {
                "implies": [atom("G", "w1", "y"), h_a]
            }}}, "rule": "forall_elim", "individual": "w1",
             "from": ["prem-h"]},
            {"id": "h-at-both", "formula": {
                "implies": [g_witnesses, h_a]
            }, "rule": "forall_elim", "individual": "w2",
             "from": ["h-at-w1"]},
            {"id": "derive-h", "formula": h_a, "rule": "modus_ponens",
             "from": ["h-at-both", "derive-g"]},
            # w3 is irrelevant to H(a), so this discharge preserves the
            # derivation's dependencies on w1 and w2 only.
            {"id": "close-w3", "formula": h_a, "rule": "exists_elim",
             "discharge": "inner-w3", "from": ["prem-u", "derive-h"]},
            {"id": "s-at-a", "formula": s_a, "rule": "forall_elim",
             "individual": "a", "from": ["prem-all-s"]},
            # w2 can now be discharged with S(a), while w1 remains active.
            {"id": "close-w2", "formula": s_a, "rule": "exists_elim",
             "discharge": "middle-w2", "from": ["prem-q", "s-at-a"]},
            {"id": "close-w1", "formula": s_a, "rule": "exists_elim",
             "discharge": "outer-w1", "from": ["prem-p", "close-w2"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The middle witness cannot be discharged while the inner witness
        # scope is still active, even though the chosen result omits both.
        wrong_order = [dict(step) for step in steps]
        wrong_order[16] = dict(
            wrong_order[16], discharge="middle-w2",
            **{"from": ["prem-q", "derive-h"]}
        )
        passed, reason = _verify_predicate_proof(expected, {"steps": wrong_order})
        self.assertFalse(passed, "middle existential witness was discharged before inner witness")
        self.assertIn("invalid 'exists_elim' derivation", reason)

        # After w2 closes, the old H(a) derivation is still textually
        # witness-free, but its proof dependency on w2 must make it unusable.
        stale_middle = [dict(step) for step in steps]
        stale_middle.insert(19, {
            "id": "reuse-after-w2-close",
            "formula": h_a,
            "rule": "modus_ponens",
            "from": ["h-at-both", "derive-g"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": stale_middle})
        self.assertFalse(passed, "a derivation depending on closed w2 was reused")
        self.assertIn("outside the active assumption scopes", reason)


    def test_exists_elim_accepts_alpha_renamed_branch_result_but_not_quantifier_swap(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda relation, *terms: {
            "atom": {"predicate": relation, "args": list(terms)}
        }
        existential = {"exists": {"var": "x", "formula": atom("P", "x")}}
        target = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": atom("R", "x", "y")}
        }}}
        alpha_branch = {"forall": {"var": "a", "formula": {
            "exists": {"var": "b", "formula": atom("R", "a", "b")}
        }}}
        swapped = {"exists": {"var": "b", "formula": {
            "forall": {"var": "a", "formula": atom("R", "a", "b")}
        }}}

        expected = {
            "domain": ["A", "B"],
            "predicates": {"P": ["A"]},
            "relations": {"R": [
                ["A", "A"], ["A", "B"], ["B", "A"], ["B", "B"],
            ]},
            "premises": [existential, target],
            "conclusion": target,
        }
        valid = {"steps": [
            {"id": "exists", "formula": existential, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "open", "formula": atom("P", "w"), "rule": "exists_assumption",
             "witness": "w", "scope": "witness", "from": ["exists"]},
            {"id": "branch", "formula": alpha_branch, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "close", "formula": target, "rule": "exists_elim",
             "discharge": "witness", "from": ["exists", "branch"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, valid)
        self.assertTrue(passed, reason)

        # Even if the swapped formula is itself a valid premise, it cannot
        # replace forall-exists as the branch result of existential elimination.
        swapped_expected = {
            **expected,
            "premises": [existential, swapped],
        }
        invalid = {"steps": [
            {"id": "exists", "formula": existential, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "open", "formula": atom("P", "w"), "rule": "exists_assumption",
             "witness": "w", "scope": "witness", "from": ["exists"]},
            {"id": "branch", "formula": swapped, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "close", "formula": target, "rule": "exists_elim",
             "discharge": "witness", "from": ["exists", "branch"]},
        ]}
        passed, reason = _verify_predicate_proof(swapped_expected, invalid)
        self.assertFalse(passed, "exists_elim accepted a branch with reversed quantifier order")
        self.assertIn("invalid 'exists_elim' derivation", reason)


    def test_exists_elim_composes_implication_and_nested_proof_by_contradiction(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda name: {"atom": {"predicate": name, "args": ["a"]}}
        exists_p = {"exists": {"var": "x", "formula": {
            "atom": {"predicate": "P", "args": ["x"]}
        }}}
        q, t = atom("Q"), atom("T")
        q_to_t = {"implies": [q, t]}
        not_t = {"not": t}
        false = {"false": True}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["a"], "T": ["a"]},
            "premises": [exists_p, q, q_to_t],
            "conclusion": t,
        }
        steps = [
            {"id": "exists", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "q-premise", "formula": q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "imp-premise", "formula": q_to_t, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "witness", "formula": {"atom": {"predicate": "P", "args": ["w"]}},
             "rule": "exists_assumption", "witness": "w",
             "scope": "witness-scope", "from": ["exists"]},
            {"id": "assume-q", "formula": q, "rule": "assumption",
             "scope": "implication-scope", "from": []},
            {"id": "derive-t-in-q", "formula": t, "rule": "modus_ponens",
             "from": ["imp-premise", "q-premise"]},
            {"id": "introduce-implication", "formula": q_to_t,
             "rule": "implication_intro", "discharge": "implication-scope",
             "from": ["assume-q", "derive-t-in-q"]},
            {"id": "derive-t", "formula": t, "rule": "modus_ponens",
             "from": ["introduce-implication", "q-premise"]},
            {"id": "assume-not-t", "formula": not_t, "rule": "assumption",
             "scope": "negation-scope", "from": []},
            {"id": "contradiction", "formula": false, "rule": "contradiction",
             "from": ["derive-t", "assume-not-t"]},
            {"id": "pbc", "formula": t, "rule": "proof_by_contradiction",
             "discharge": "negation-scope", "from": ["contradiction"]},
            {"id": "close-exists", "formula": t, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["exists", "pbc"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The existential witness scope cannot close while the inner
        # negation assumption is still active, even with a witness-free target.
        premature = [dict(step) for step in steps[:10]]
        premature.append({
            "id": "premature-close", "formula": t, "rule": "exists_elim",
            "discharge": "witness-scope", "from": ["exists", "contradiction"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": premature})
        self.assertFalse(passed, "exists_elim closed an outer witness before inner PBC")
        self.assertIn("invalid 'exists_elim' derivation", reason)

        # A contradiction line from the discharged negation scope cannot be
        # used as a fresh result after that scope has been closed.
        stale = [dict(step) for step in steps]
        stale.insert(11, {
            "id": "stale-contradiction", "formula": false,
            "rule": "contradiction", "from": ["derive-t", "assume-not-t"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": stale})
        self.assertFalse(passed, "a discharged negation-scope line was reused")


    def test_existential_scope_composes_implication_reductio_and_universal_generalization(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda predicate, term: {
            "atom": {"predicate": predicate, "args": [term]}
        }
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        all_q = {"forall": {"var": "x", "formula": atom("Q", "x")}}
        all_q_implies_t = {"forall": {"var": "x", "formula": {
            "implies": [atom("Q", "x"), atom("T", "x")]
        }}}
        q_a, t_a = atom("Q", "a"), atom("T", "a")
        q_to_t_a = {"implies": [q_a, t_a]}
        not_t_a = {"not": t_a}
        all_t = {"forall": {"var": "y", "formula": atom("T", "y")}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["a", "b"], "T": ["a", "b"]},
            "premises": [exists_p, all_q, all_q_implies_t],
            "conclusion": all_t,
        }
        steps = [
            {"id": "exists-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "all-q", "formula": all_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "all-imp", "formula": all_q_implies_t, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "witness", "formula": atom("P", "w"),
             "rule": "exists_assumption", "witness": "w",
             "scope": "witness-scope", "from": ["exists-p"]},
            {"id": "q-a", "formula": q_a, "rule": "forall_elim",
             "individual": "a", "from": ["all-q"]},
            {"id": "imp-a", "formula": q_to_t_a, "rule": "forall_elim",
             "individual": "a", "from": ["all-imp"]},
            {"id": "assume-q-a", "formula": q_a, "rule": "assumption",
             "scope": "implication-scope", "from": []},
            {"id": "t-a-in-q", "formula": t_a, "rule": "modus_ponens",
             "from": ["imp-a", "q-a"]},
            {"id": "introduce-implication", "formula": q_to_t_a,
             "rule": "implication_intro", "discharge": "implication-scope",
             "from": ["assume-q-a", "t-a-in-q"]},
            {"id": "derive-t-a", "formula": t_a, "rule": "modus_ponens",
             "from": ["introduce-implication", "q-a"]},
            {"id": "assume-not-t-a", "formula": not_t_a, "rule": "assumption",
             "scope": "negation-scope", "from": []},
            {"id": "contradiction", "formula": {"false": True},
             "rule": "contradiction", "from": ["derive-t-a", "assume-not-t-a"]},
            {"id": "pbc", "formula": t_a, "rule": "proof_by_contradiction",
             "discharge": "negation-scope", "from": ["contradiction"]},
            {"id": "generalize-a", "formula": all_t, "rule": "forall_intro",
             "individual": "a", "variable": "y", "from": ["pbc"]},
            {"id": "close-existential", "formula": all_t, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["exists-p", "generalize-a"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The arbitrary individual cannot be generalized while the
        # negated target assumption that mentions it is still open.
        premature = [dict(step) for step in steps[:11]]
        premature.append({
            "id": "premature-generalize", "formula": all_t,
            "rule": "forall_intro", "individual": "a", "variable": "y",
            "from": ["derive-t-a"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": premature})
        self.assertFalse(passed, "forall_intro generalized an individual used by an open reductio assumption")
        self.assertIn("invalid 'forall_intro' derivation", reason)

        # The witness is not an arbitrary individual either, even though
        # the universal conclusion itself is witness-free.
        witness_generalization = [dict(step) for step in steps[:5]]
        witness_generalization.append({
            "id": "generalize-witness", "formula": all_t,
            "rule": "forall_intro", "individual": "w", "variable": "y",
            "from": ["q-a"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": witness_generalization})
        self.assertFalse(passed, "forall_intro generalized an active existential witness")
        self.assertIn("invalid 'forall_intro' derivation", reason)


class PredicateFormulaKeyAdversarialTests(unittest.TestCase):
    def test_alpha_keys_preserve_shadowing_depth_and_free_names(self):
        original = {"forall": {"var": "x", "formula": {
            "exists": {"var": "x", "formula": {
                "and": [
                    {"atom": {"predicate": "P", "args": ["x"]}},
                    {"equals": ["x", "free_name"]},
                ]
            }}
        }}}
        renamed = {"forall": {"var": "outer", "formula": {
            "exists": {"var": "inner", "formula": {
                "and": [
                    {"atom": {"predicate": "P", "args": ["inner"]}},
                    {"equals": ["inner", "free_name"]},
                ]
            }}
        }}}
        self.assertEqual(_predicate_formula_key(original), _predicate_formula_key(renamed))

        changed_free_name = {"forall": {"var": "outer", "formula": {
            "exists": {"var": "inner", "formula": {
                "and": [
                    {"atom": {"predicate": "P", "args": ["inner"]}},
                    {"equals": ["inner", "different_free_name"]},
                ]
            }}
        }}}
        self.assertNotEqual(
            _predicate_formula_key(original),
            _predicate_formula_key(changed_free_name),
        )

        changed_binding_depth = {"forall": {"var": "outer", "formula": {
            "exists": {"var": "inner", "formula": {
                "atom": {"predicate": "P", "args": ["outer"]}
            }}
        }}}
        nearest_binding = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "atom": {"predicate": "P", "args": ["y"]}
            }}
        }}}
        self.assertNotEqual(
            _predicate_formula_key(changed_binding_depth),
            _predicate_formula_key(nearest_binding),
        )

    def test_alpha_keys_do_not_commute_quantifier_order_or_free_bound_status(self):
        forall_exists = {"forall": {"var": "x", "formula": {
            "exists": {"var": "y", "formula": {
                "atom": {"predicate": "R", "args": ["x", "y"]}
            }}
        }}}
        exists_forall = {"exists": {"var": "y", "formula": {
            "forall": {"var": "x", "formula": {
                "atom": {"predicate": "R", "args": ["x", "y"]}
            }}
        }}}
        self.assertNotEqual(
            _predicate_formula_key(forall_exists),
            _predicate_formula_key(exists_forall),
        )

        free_z = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "P", "args": ["x", "z"]}
        }}}
        free_x = {"forall": {"var": "renamed", "formula": {
            "atom": {"predicate": "P", "args": ["renamed", "x"]}
        }}}
        self.assertNotEqual(_predicate_formula_key(free_z), _predicate_formula_key(free_x))

    def test_alpha_key_validates_every_supported_operator_shape(self):
        original = {"forall": {"var": "x", "formula": {
            "implies": [
                {"not": {"atom": {"predicate": "P", "args": ["x"]}}},
                {"and": [
                    {"equals": ["x", "a"]},
                    {"not_equals": ["x", "b"]},
                    {"or": [
                        {"false": True},
                        {"atom": {"predicate": "Q", "args": ["x"]}},
                    ]},
                ]},
            ]
        }}}
        renamed = {"forall": {"var": "renamed", "formula": {
            "implies": [
                {"not": {"atom": {"predicate": "P", "args": ["renamed"]}}},
                {"and": [
                    {"equals": ["renamed", "a"]},
                    {"not_equals": ["renamed", "b"]},
                    {"or": [
                        {"false": True},
                        {"atom": {"predicate": "Q", "args": ["renamed"]}},
                    ]},
                ]},
            ]
        }}}
        self.assertEqual(_predicate_formula_key(original), _predicate_formula_key(renamed))

        malformed = [
            {"atom": {"predicate": "P", "args": []}},
            {"atom": {"predicate": "P", "args": ["x"], "extra": True}},
            {"equals": ["a"]},
            {"not_equals": ["a", "b", "c"]},
            {"false": False},
            {"and": []},
            {"or": []},
            {"implies": [{"false": True}]},
            {"forall": {"var": "not-an-identifier", "formula": {"false": True}}},
            {"exists": {"var": "x", "formula": {"false": True}, "extra": True}},
            {"unknown_operator": {"false": True}},
        ]
        for formula in malformed:
            with self.subTest(formula=formula):
                with self.assertRaises(ValueError):
                    _predicate_formula_key(formula)


class PredicateFormulaSemanticCrossChecks(unittest.TestCase):
    def test_nested_shadowing_alpha_renaming_preserves_all_small_interpretations(self):
        domain = ["a", "b"]
        pairs = [(left, right) for left in domain for right in domain]
        formula = {"forall": {"var": "x", "formula": {
            "and": [
                {"atom": {"predicate": "P", "args": ["x"]}},
                {"exists": {"var": "x", "formula": {
                    "and": [
                        {"atom": {"predicate": "Q", "args": ["x"]}},
                        {"atom": {"predicate": "R", "args": ["x", "z"]}},
                    ]
                }}},
            ]
        }}}
        renamed_body = _predicate_rename_bound_variable(
            formula["forall"]["formula"], "x", "outer"
        )
        renamed = {"forall": {"var": "outer", "formula": renamed_body}}
        self.assertEqual(_predicate_formula_key(formula), _predicate_formula_key(renamed))

        # Exhaust all unary P/Q extensions and binary R extensions. The free
        # constant z is deliberately fixed to a, while the inner x shadows
        # the outer x only in the existential branch.
        for p_mask in range(4):
            p = {domain[i] for i in range(2) if p_mask & (1 << i)}
            for q_mask in range(4):
                q = {domain[i] for i in range(2) if q_mask & (1 << i)}
                for r_mask in range(16):
                    r = {
                        pair for index, pair in enumerate(pairs)
                        if r_mask & (1 << index)
                    }
                    interpretation = {"P": p, "Q": q}
                    relations = {"R": r}
                    original_value = _predicate_formula_value(
                        formula, interpretation, domain, {"z": "a"}, relations, {"R": 2}
                    )
                    renamed_value = _predicate_formula_value(
                        renamed, interpretation, domain, {"z": "a"}, relations, {"R": 2}
                    )
                    self.assertEqual(original_value, renamed_value)

    def test_free_constant_is_not_captured_by_alpha_renaming(self):
        domain = ["a", "b"]
        relation = {"R": {("a", "a"), ("b", "a")}}
        formula_a = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "R", "args": ["x", "a"]}
        }}}
        formula_b = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "R", "args": ["x", "b"]}
        }}}
        self.assertNotEqual(
            _predicate_formula_key(formula_a),
            _predicate_formula_key(formula_b),
        )
        self.assertTrue(_predicate_formula_value(
            formula_a, {}, domain, {}, relation, {"R": 2}
        ))
        self.assertFalse(_predicate_formula_value(
            formula_b, {}, domain, {}, relation, {"R": 2}
        ))

        # Renaming the binder to the free constant's spelling changes
        # binding structure and therefore must not count as alpha-equivalence.
        captured = {"forall": {"var": "a", "formula": {
            "atom": {"predicate": "R", "args": ["a", "b"]}
        }}}
        self.assertNotEqual(
            _predicate_formula_key(formula_a),
            _predicate_formula_key(captured),
        )

    def test_semantic_evaluator_rejects_malformed_subformulas_even_in_inactive_branches(self):
        domain = ["a", "b"]
        malformed = [
            {"atom": {"predicate": "P", "args": ["a", "b", "a", "b", "a"]}},
            {"atom": {"predicate": "not-valid!", "args": ["a"]}},
            {"equals": ["a"]},
            {"not_equals": ["a", "b", "a"]},
            {"false": False},
            {"and": []},
            {"or": []},
            {"implies": [{"false": True}]},
            {"forall": {"var": "x", "formula": {"unknown": True}}},
            {"exists": {"var": "not-valid!", "formula": {"false": True}}},
            {"unknown": {"false": True}},
        ]
        for formula in malformed:
            with self.subTest(formula=formula):
                with self.assertRaises(ValueError):
                    _predicate_formula_value(formula, {}, domain, {})

        # A false antecedent must not hide malformed syntax in the consequent.
        hidden_malformed = {"implies": [{"false": True}, malformed[0]]}
        with self.assertRaises(ValueError):
            _predicate_formula_value(hidden_malformed, {}, domain, {})

    def test_formula_key_and_semantic_evaluator_agree_on_alpha_equivalence(self):
        domain = ["a", "b"]
        source = {"forall": {"var": "x", "formula": {
            "implies": [
                {"atom": {"predicate": "P", "args": ["x"]}},
                {"exists": {"var": "y", "formula": {
                    "and": [
                        {"atom": {"predicate": "Q", "args": ["y"]}},
                        {"equals": ["x", "y"]},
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
                        {"equals": ["u", "v"]},
                    ]
                }}},
            ]
        }}}
        self.assertEqual(_predicate_formula_key(source), _predicate_formula_key(renamed))
        for p_mask in range(4):
            p = {domain[i] for i in range(2) if p_mask & (1 << i)}
            for q_mask in range(4):
                q = {domain[i] for i in range(2) if q_mask & (1 << i)}
                self.assertEqual(
                    _predicate_formula_value(source, {"P": p, "Q": q}, domain, {}),
                    _predicate_formula_value(renamed, {"P": p, "Q": q}, domain, {}),
                )


if __name__ == "__main__":
    unittest.main()


class PropositionalNegationIntroductionTests(unittest.TestCase):
    @staticmethod
    def _fixture(negate_wrong_formula=False):
        expected = {"premises": ["not p"], "conclusion": "not p"}
        steps = [
            {"id": "premise-not-p", "formula": "not p", "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "assume-p", "formula": "p", "rule": "assumption",
             "scope": "assume-p-scope", "from": []},
            {"id": "derive-false", "formula": "False", "rule": "contradiction",
             "from": ["assume-p", "premise-not-p"]},
            {"id": "introduce-negation", "formula": (
                "not q" if negate_wrong_formula else "not p"
            ), "rule": "not_intro", "discharge": "assume-p", "from": ["derive-false"]},
        ]
        return expected, {"steps": steps}

    def test_logic_proof_negation_introduction_discharges_matching_assumption(self):
        expected, proof = self._fixture()
        passed, reason = _verify_logic_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_logic_proof_negation_introduction_rejects_mismatched_formula(self):
        expected, proof = self._fixture(negate_wrong_formula=True)
        passed, reason = _verify_logic_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("not_intro", reason)

    def test_logic_proof_negation_introduction_rejects_outer_contradiction(self):
        expected = {"premises": ["p", "not p"], "conclusion": "not p"}
        proof = {"steps": [
            {"id": "p", "formula": "p", "rule": "premise", "premise_index": 0, "from": []},
            {"id": "not-p", "formula": "not p", "rule": "premise", "premise_index": 1, "from": []},
            {"id": "outer-false", "formula": "False", "rule": "contradiction",
             "from": ["p", "not-p"]},
            {"id": "assume-p", "formula": "p", "rule": "assumption",
             "scope": "assume-p-scope", "from": []},
            {"id": "not-p-result", "formula": "not p", "rule": "not_intro",
             "discharge": "assume-p", "from": ["outer-false"]},
        ]}
        passed, reason = _verify_logic_proof(expected, proof)
        self.assertFalse(passed, "not_intro accepted a contradiction from outside its scope")
        self.assertIn("not_intro", reason)

    def test_logic_proof_reductio_rejects_outer_contradiction(self):
        expected = {"premises": ["p", "not p"], "conclusion": "p"}
        proof = {"steps": [
            {"id": "p", "formula": "p", "rule": "premise", "premise_index": 0, "from": []},
            {"id": "not-p", "formula": "not p", "rule": "premise", "premise_index": 1, "from": []},
            {"id": "outer-false", "formula": "False", "rule": "contradiction",
             "from": ["p", "not-p"]},
            {"id": "assume-not-p", "formula": "not p", "rule": "assumption",
             "scope": "assume-not-p-scope", "from": []},
            {"id": "p-result", "formula": "p", "rule": "proof_by_contradiction",
             "discharge": "assume-not-p", "from": ["outer-false"]},
        ]}
        passed, reason = _verify_logic_proof(expected, proof)
        self.assertFalse(passed, "proof_by_contradiction accepted a contradiction from outside its scope")
        self.assertIn("proof_by_contradiction", reason)


class PropositionalExplosionRuleTests(unittest.TestCase):
    @staticmethod
    def _fixture(use_non_contradiction=False):
        expected={"premises":["p","not p"],"conclusion":"q"}
        steps=[
            {"id":"p","formula":"p","rule":"premise","premise_index":0,"from":[]},
            {"id":"not-p","formula":"not p","rule":"premise","premise_index":1,"from":[]},
            {"id":"false","formula":"False","rule":"contradiction","from":["p","not-p"]},
            {"id":"explode","formula":"q","rule":"false_elim",
             "from":["p" if use_non_contradiction else "false"]},
        ]
        return expected,{"steps":steps}

    def test_false_elimination_derives_arbitrary_formula_from_contradiction(self):
        expected,proof=self._fixture()
        passed,reason=_verify_logic_proof(expected,proof)
        self.assertTrue(passed,reason)

    def test_false_elimination_rejects_non_false_source(self):
        expected,proof=self._fixture(use_non_contradiction=True)
        passed,reason=_verify_logic_proof(expected,proof)
        self.assertFalse(passed)
        self.assertIn("false_elim",reason)


class PropositionalDisjunctionIntroductionTests(unittest.TestCase):
    @staticmethod
    def _fixture(include_source=True):
        expected={"premises":["p"],"conclusion":"p or q"}
        steps=[
            {"id":"premise-p","formula":"p","rule":"premise","premise_index":0,"from":[]},
            {"id":"introduce-or","formula":"p or q" if include_source else "q or r",
             "rule":"or_intro","from":["premise-p"]},
        ]
        return expected,{"steps":steps}

    def test_or_introduction_accepts_a_disjunct_matching_the_source(self):
        expected,proof=self._fixture()
        passed,reason=_verify_logic_proof(expected,proof)
        self.assertTrue(passed,reason)

    def test_or_introduction_rejects_a_disjunction_without_the_source(self):
        expected,proof=self._fixture(include_source=False)
        passed,reason=_verify_logic_proof(expected,proof)
        self.assertFalse(passed)
        self.assertIn("or_intro",reason)


    def test_disjunction_introduction_composes_with_both_case_branches(self):
        expected={"premises":["p","not p or r","not q or r"],"conclusion":"r"}
        steps=[
            {"id":"prem-p","formula":"p","rule":"premise","premise_index":0,"from":[]},
            {"id":"prem-p-r","formula":"not p or r","rule":"premise","premise_index":1,"from":[]},
            {"id":"prem-q-r","formula":"not q or r","rule":"premise","premise_index":2,"from":[]},
            {"id":"make-disjunction","formula":"p or q","rule":"or_intro","from":["prem-p"]},
            {"id":"assume-p","formula":"p","rule":"assumption","scope":"p-case","from":[]},
            {"id":"derive-r-from-p","formula":"r","rule":"modus_ponens","from":["prem-p-r","assume-p"]},
            {"id":"close-p-case","formula":"not p or r","rule":"implication_intro",
             "discharge":"assume-p","from":["derive-r-from-p"]},
            {"id":"assume-q","formula":"q","rule":"assumption","scope":"q-case","from":[]},
            {"id":"derive-r-from-q","formula":"r","rule":"modus_ponens","from":["prem-q-r","assume-q"]},
            {"id":"close-q-case","formula":"not q or r","rule":"implication_intro",
             "discharge":"assume-q","from":["derive-r-from-q"]},
            {"id":"merge-cases","formula":"r","rule":"or_elim",
             "from":["make-disjunction","close-p-case","close-q-case"]},
        ]
        passed,reason=_verify_logic_proof(expected,{"steps":steps})
        self.assertTrue(passed,reason)

    def test_case_elimination_rejects_branch_implication_with_wrong_consequent(self):
        expected={"premises":["p","not p or r","not q or r","not q or s"],"conclusion":"r"}
        steps=[
            {"id":"prem-p","formula":"p","rule":"premise","premise_index":0,"from":[]},
            {"id":"prem-p-r","formula":"not p or r","rule":"premise","premise_index":1,"from":[]},
            {"id":"prem-q-r","formula":"not q or r","rule":"premise","premise_index":2,"from":[]},
            {"id":"prem-q-s","formula":"not q or s","rule":"premise","premise_index":3,"from":[]},
            {"id":"make-disjunction","formula":"p or q","rule":"or_intro","from":["prem-p"]},
            {"id":"assume-p","formula":"p","rule":"assumption","scope":"p-case","from":[]},
            {"id":"derive-r-from-p","formula":"r","rule":"modus_ponens","from":["prem-p-r","assume-p"]},
            {"id":"close-p-case","formula":"not p or r","rule":"implication_intro",
             "discharge":"assume-p","from":["derive-r-from-p"]},
            {"id":"assume-q","formula":"q","rule":"assumption","scope":"q-case","from":[]},
            {"id":"derive-s-from-q","formula":"s","rule":"modus_ponens","from":["prem-q-s","assume-q"]},
            {"id":"close-q-case","formula":"not q or s","rule":"implication_intro",
             "discharge":"assume-q","from":["derive-s-from-q"]},
            {"id":"merge-cases","formula":"r","rule":"or_elim",
             "from":["make-disjunction","close-p-case","close-q-case"]},
        ]
        passed,reason=_verify_logic_proof(expected,{"steps":steps})
        self.assertFalse(passed)
        self.assertIn("or_elim",reason)


class PropositionalNaryDisjunctionEliminationTests(unittest.TestCase):
    @staticmethod
    def _fixture(include_third_branch=True):
        expected = {
            "premises": ["p", "not p or s", "not q or s", "not r or s"],
            "conclusion": "s",
        }
        steps = [
            {"id": "prem-p", "formula": "p", "rule": "premise", "premise_index": 0, "from": []},
            {"id": "prem-p-s", "formula": "not p or s", "rule": "premise", "premise_index": 1, "from": []},
            {"id": "prem-q-s", "formula": "not q or s", "rule": "premise", "premise_index": 2, "from": []},
            {"id": "prem-r-s", "formula": "not r or s", "rule": "premise", "premise_index": 3, "from": []},
            {"id": "make-three-way", "formula": "p or q or r", "rule": "or_intro", "from": ["prem-p"]},
        ]
        for name in ("p", "q", "r"):
            steps.extend([
                {"id": f"assume-{name}", "formula": name, "rule": "assumption",
                 "scope": f"{name}-case", "from": []},
                {"id": f"derive-s-{name}", "formula": "s", "rule": "modus_ponens",
                 "from": [f"prem-{name}-s", f"assume-{name}"]},
                {"id": f"close-{name}", "formula": f"not {name} or s",
                 "rule": "implication_intro", "discharge": f"assume-{name}",
                 "from": [f"derive-s-{name}"]},
            ])
        branch_refs = ["close-p", "close-q"]
        if include_third_branch:
            branch_refs.append("close-r")
        steps.append({
            "id": "merge-three-way", "formula": "s", "rule": "or_elim",
            "from": ["make-three-way", *branch_refs],
        })
        return expected, {"steps": steps}

    def test_or_elimination_accepts_one_branch_for_each_of_three_disjuncts(self):
        expected, proof = self._fixture()
        passed, reason = _verify_logic_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_or_elimination_rejects_a_missing_disjunct_branch(self):
        expected, proof = self._fixture(include_third_branch=False)
        passed, reason = _verify_logic_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("or_elim", reason)


class PredicateBiconditionalEliminationTests(unittest.TestCase):
    @staticmethod
    def _fixture(reverse=False, mismatched_source=False):
        atom = lambda name: {"atom": {"predicate": name, "args": ["a"]}}
        p, q, r = atom("P"), atom("Q"), atom("R")
        equivalence = {"iff": [p, q]}
        source = r if mismatched_source else (q if reverse else p)
        conclusion = q if mismatched_source or not reverse else p
        expected = {
            "premises": [equivalence, source],
            "conclusion": conclusion,
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"], "R": ["a"]},
        }
        proof = {"steps": [
            {"id": "prem-iff", "formula": equivalence, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "prem-source", "formula": source, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "derive", "formula": conclusion, "rule": "iff_elim",
             "from": ["prem-iff", "prem-source"]},
        ]}
        return expected, proof

    def test_predicate_iff_elimination_derives_right_side_from_left(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_predicate_iff_elimination_derives_left_side_from_right(self):
        expected, proof = self._fixture(reverse=True)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_predicate_iff_elimination_accepts_reversed_reference_order(self):
        expected, proof = self._fixture()
        proof = {"steps": [dict(step) for step in proof["steps"]]}
        proof["steps"][-1]["from"] = ["prem-source", "prem-iff"]
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, f"reversed iff/source references: {reason}")

    def test_predicate_iff_elimination_rejects_unrelated_source(self):
        expected, proof = self._fixture(mismatched_source=True)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("iff_elim", reason)


    def test_predicate_iff_elimination_respects_quantifier_alpha_equivalence(self):
        universal_p = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "P", "args": ["x"]}
        }}}
        universal_q = {"forall": {"var": "y", "formula": {
            "atom": {"predicate": "Q", "args": ["y"]}
        }}}
        source = {"forall": {"var": "z", "formula": {
            "atom": {"predicate": "P", "args": ["z"]}
        }}}
        conclusion = {"forall": {"var": "w", "formula": {
            "atom": {"predicate": "Q", "args": ["w"]}
        }}}
        equivalence = {"iff": [universal_p, universal_q]}
        expected = {
            "premises": [equivalence, source],
            "conclusion": conclusion,
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"]},
        }
        proof = {"steps": [
            {"id": "prem-iff", "formula": equivalence, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "prem-source", "formula": source, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "derive", "formula": conclusion, "rule": "iff_elim",
             "from": ["prem-iff", "prem-source"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)


class PredicateNaryConjunctionTests(unittest.TestCase):
    @staticmethod
    def _fixture(include_all_sources=True):
        atom = lambda name: {"atom": {"predicate": name, "args": ["a"]}}
        p, q, r = atom("P"), atom("Q"), atom("R")
        conjunction = {"and": [p, q, r]}
        expected = {
            "premises": [p, q, r],
            "conclusion": r if include_all_sources else conjunction,
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"], "R": ["a"]},
        }
        steps = [
            {"id": "prem-p", "formula": p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "prem-q", "formula": q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "prem-r", "formula": r, "rule": "premise",
             "premise_index": 2, "from": []},
        ]
        sources = ["prem-r", "prem-p", "prem-q"] if include_all_sources else ["prem-r", "prem-p"]
        steps.append({"id": "combine", "formula": conjunction, "rule": "and_intro",
                      "from": sources})
        if include_all_sources:
            steps.extend([
                {"id": "extract-p", "formula": p, "rule": "and_elim", "from": ["combine"]},
                {"id": "extract-q", "formula": q, "rule": "and_elim", "from": ["combine"]},
                {"id": "extract-r", "formula": r, "rule": "and_elim", "from": ["combine"]},
            ])
        return expected, {"steps": steps}

    def test_predicate_conjunction_introduction_and_elimination_support_three_parts(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_predicate_conjunction_introduction_rejects_a_missing_part(self):
        expected, proof = self._fixture(include_all_sources=False)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("and_intro", reason)


class PredicateNaryDisjunctionEliminationTests(unittest.TestCase):
    @staticmethod
    def _fixture(include_third_branch=True):
        atom = lambda name: {"atom": {"predicate": name, "args": ["a"]}}
        p, q, r, result = atom("P"), atom("Q"), atom("S"), atom("R")
        disjunction = {"or": [p, q, r]}
        implications = [
            {"implies": [p, result]},
            {"implies": [q, result]},
            {"implies": [r, result]},
        ]
        expected = {
            "premises": [disjunction, *implications],
            "conclusion": result,
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"], "S": ["a"], "R": ["a"]},
        }
        steps = [
            {"id": "prem-disjunction", "formula": disjunction, "rule": "premise",
             "premise_index": 0, "from": []},
        ]
        for index, name in enumerate(("p", "q", "r"), start=1):
            steps.extend([
                {"id": f"premise-{name}-to-result", "formula": implications[index - 1],
                 "rule": "premise", "premise_index": index, "from": []},
                {"id": f"assume-{name}", "formula": (p, q, r)[index - 1],
                 "rule": "assumption", "scope": f"{name}-case", "from": []},
                {"id": f"derive-result-{name}", "formula": result,
                 "rule": "modus_ponens",
                 "from": [f"premise-{name}-to-result", f"assume-{name}"]},
                {"id": f"close-{name}", "formula": implications[index - 1],
                 "rule": "implication_intro", "discharge": f"{name}-case",
                 "from": [f"assume-{name}", f"derive-result-{name}"]},
            ])
        branches = ["close-p", "close-q"]
        if include_third_branch:
            branches.append("close-r")
        steps.append({"id": "merge", "formula": result, "rule": "or_elim",
                      "from": ["prem-disjunction", *branches]})
        return expected, {"steps": steps}

    def test_predicate_or_elimination_accepts_three_disjunct_branches(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_predicate_or_elimination_rejects_missing_disjunct_branch(self):
        expected, proof = self._fixture(include_third_branch=False)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("or_elim", reason)


class PredicateBiconditionalIntroductionScopeTests(unittest.TestCase):
    @staticmethod
    def _fixture(use_unproven_implications=False):
        atom = lambda name: {"atom": {"predicate": name, "args": ["a"]}}
        p, q = atom("P"), atom("Q")
        p_to_q = {"implies": [p, q]}
        q_to_p = {"implies": [q, p]}
        equivalence = {"iff": [p, q]}
        expected = {
            "premises": [p_to_q, q_to_p],
            "conclusion": equivalence,
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"]},
        }
        if use_unproven_implications:
            steps = [
                {"id": "premise-pq", "formula": p_to_q, "rule": "premise",
                 "premise_index": 0, "from": []},
                {"id": "premise-qp", "formula": q_to_p, "rule": "premise",
                 "premise_index": 1, "from": []},
                {"id": "iff", "formula": equivalence, "rule": "iff_intro",
                 "from": ["premise-pq", "premise-qp"]},
            ]
        else:
            steps = [
                {"id": "premise-pq", "formula": p_to_q, "rule": "premise",
                 "premise_index": 0, "from": []},
                {"id": "premise-qp", "formula": q_to_p, "rule": "premise",
                 "premise_index": 1, "from": []},
                {"id": "assume-p", "formula": p, "rule": "assumption",
                 "scope": "p-case", "from": []},
                {"id": "derive-q", "formula": q, "rule": "modus_ponens",
                 "from": ["premise-pq", "assume-p"]},
                {"id": "close-p", "formula": p_to_q, "rule": "implication_intro",
                 "discharge": "p-case", "from": ["assume-p", "derive-q"]},
                {"id": "assume-q", "formula": q, "rule": "assumption",
                 "scope": "q-case", "from": []},
                {"id": "derive-p", "formula": p, "rule": "modus_ponens",
                 "from": ["premise-qp", "assume-q"]},
                {"id": "close-q", "formula": q_to_p, "rule": "implication_intro",
                 "discharge": "q-case", "from": ["assume-q", "derive-p"]},
                {"id": "iff", "formula": equivalence, "rule": "iff_intro",
                 "from": ["close-p", "close-q"]},
            ]
        return expected, {"steps": steps}

    def test_iff_introduction_accepts_two_discharged_implication_branches(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_iff_introduction_accepts_both_directions_as_explicit_premises(self):
        expected, proof = self._fixture(use_unproven_implications=True)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_iff_introduction_accepts_reversed_reference_order(self):
        expected, proof = self._fixture(use_unproven_implications=True)
        proof["steps"][-1]["from"] = ["premise-qp", "premise-pq"]
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_iff_introduction_accepts_alpha_equivalent_quantified_directions(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda predicate, variable: {
            "atom": {"predicate": predicate, "args": [variable]}
        }
        p = {"forall": {"var": "x", "formula": atom("P", "x")}}
        q = {"forall": {"var": "y", "formula": atom("Q", "y")}}
        p_to_q = {"implies": [
            {"forall": {"var": "a", "formula": atom("P", "a")}},
            {"forall": {"var": "b", "formula": atom("Q", "b")}},
        ]}
        q_to_p = {"implies": [
            {"forall": {"var": "c", "formula": atom("Q", "c")}},
            {"forall": {"var": "d", "formula": atom("P", "d")}},
        ]}
        equivalence = {"iff": [p, q]}
        expected = {
            "premises": [p_to_q, q_to_p],
            "conclusion": equivalence,
            "domain": ["individual"],
            "predicates": {"P": ["individual"], "Q": ["individual"]},
        }
        proof = {"steps": [
            {"id": "pq", "formula": p_to_q, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "qp", "formula": q_to_p, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "iff", "formula": equivalence, "rule": "iff_intro",
             "from": ["pq", "qp"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)


    def test_iff_introduction_rejects_duplicate_direction(self):
        expected, proof = self._fixture(use_unproven_implications=True)
        expected["premises"][1] = expected["premises"][0]
        proof["steps"][1]["formula"] = expected["premises"][1]
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("iff_intro", reason)

    def test_iff_introduction_rejects_unrelated_implication(self):
        expected, proof = self._fixture(use_unproven_implications=True)
        atom = lambda name: {"atom": {"predicate": name, "args": ["a"]}}
        unrelated = {"implies": [atom("R"), atom("S")]}
        expected["premises"][1] = unrelated
        proof["steps"][1]["formula"] = unrelated
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("iff_intro", reason)


class PredicateNegationIntroductionScopeTests(unittest.TestCase):
    @staticmethod
    def _fixture(reuse_outer_contradiction=False):
        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        negated = {"not": atom}
        expected = {
            "premises": [negated] if not reuse_outer_contradiction else [atom, negated],
            "conclusion": negated,
            "domain": ["a"],
            "predicates": {"P": ["a"]},
        }
        if reuse_outer_contradiction:
            steps = [
                {"id": "premise-p", "formula": atom, "rule": "premise",
                 "premise_index": 0, "from": []},
                {"id": "premise-not-p", "formula": negated, "rule": "premise",
                 "premise_index": 1, "from": []},
                {"id": "outer-false", "formula": {"false": True},
                 "rule": "contradiction", "from": ["premise-p", "premise-not-p"]},
                {"id": "assume-p", "formula": atom, "rule": "assumption",
                 "scope": "negation-scope", "from": []},
                {"id": "not-p", "formula": negated, "rule": "not_intro",
                 "discharge": "negation-scope", "from": ["outer-false"]},
            ]
        else:
            steps = [
                {"id": "premise-not-p", "formula": negated, "rule": "premise",
                 "premise_index": 0, "from": []},
                {"id": "assume-p", "formula": atom, "rule": "assumption",
                 "scope": "negation-scope", "from": []},
                {"id": "derive-false", "formula": {"false": True},
                 "rule": "contradiction", "from": ["assume-p", "premise-not-p"]},
                {"id": "not-p", "formula": negated, "rule": "not_intro",
                 "discharge": "negation-scope", "from": ["derive-false"]},
            ]
        return expected, {"steps": steps}

    def test_not_intro_accepts_contradiction_derived_inside_discharged_scope(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_not_intro_rejects_contradiction_from_outside_discharged_scope(self):
        expected, proof = self._fixture(reuse_outer_contradiction=True)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("not_intro", reason)

class PredicateNegationEliminationTests(unittest.TestCase):
    @staticmethod
    def _fixture(use_unrelated_negation=False):
        atom_a = {"atom": {"predicate": "P", "args": ["a"]}}
        atom_b = {"atom": {"predicate": "Q", "args": ["a"]}}
        negated = {"not": atom_b if use_unrelated_negation else atom_a}
        expected = {
            "premises": [atom_a, negated],
            "conclusion": {"false": True},
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"]},
        }
        proof = {"steps": [
            {"id": "positive", "formula": atom_a, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "negative", "formula": negated, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "false", "formula": {"false": True}, "rule": "not_elim",
             "from": ["positive", "negative"]},
        ]}
        return expected, proof

    def test_not_elim_derives_false_from_matching_complements(self):
        expected, proof = self._fixture()
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_not_elim_rejects_unrelated_negated_formula(self):
        expected, proof = self._fixture(use_unrelated_negation=True)
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("not_elim", reason)

class PropositionalNegationEliminationTests(unittest.TestCase):
    @staticmethod
    def _fixture(use_unrelated_negation=False):
        expected = {
            "premises": ["p", "not q" if use_unrelated_negation else "not p"],
            "conclusion": "False",
        }
        proof = {"steps": [
            {"id": "positive", "formula": "p", "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "negative", "formula": expected["premises"][1], "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "false", "formula": "False", "rule": "not_elim",
             "from": ["positive", "negative"]},
        ]}
        return expected, proof

    def test_not_elim_derives_false_from_matching_propositional_complements(self):
        expected, proof = self._fixture()
        passed, reason = _verify_logic_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_not_elim_rejects_unrelated_propositional_negation(self):
        expected, proof = self._fixture(use_unrelated_negation=True)
        passed, reason = _verify_logic_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("not_elim", reason)

class PropositionalNegationPipelineTests(unittest.TestCase):
    def test_not_elim_and_false_elim_compose_into_explosion(self):
        expected = {"premises": ["not p", "p"], "conclusion": "q"}
        proof = {"steps": [
            {"id": "negative", "formula": "not p", "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "positive", "formula": "p", "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "false", "formula": "False", "rule": "not_elim",
             "from": ["negative", "positive"]},
            {"id": "explode", "formula": "q", "rule": "false_elim",
             "from": ["false"]},
        ]}
        passed, reason = _verify_logic_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_not_elim_rejects_non_false_conclusion(self):
        expected = {"premises": ["p", "not p"], "conclusion": "q"}
        proof = {"steps": [
            {"id": "positive", "formula": "p", "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "negative", "formula": "not p", "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "invalid", "formula": "q", "rule": "not_elim",
             "from": ["positive", "negative"]},
        ]}
        passed, reason = _verify_logic_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("not_elim", reason)



class QuantifiedNegationEliminationCompositionTests(unittest.TestCase):
    def test_universal_and_existential_negation_compose_inside_witness_scope(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda predicate, term: {
            "atom": {"predicate": predicate, "args": [term]}
        }
        universal = {"forall": {"var": "x", "formula": atom("P", "x")}}
        existential_negation = {
            "exists": {"var": "y", "formula": {"not": atom("P", "y")}}
        }
        witness_negation = {"not": atom("P", "w")}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"]},
            "premises": [universal, existential_negation],
            "conclusion": {"false": True},
        }
        steps = [
            {"id": "all-p", "formula": universal, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "exists-not-p", "formula": existential_negation,
             "rule": "premise", "premise_index": 1, "from": []},
            {"id": "open-witness", "formula": witness_negation,
             "rule": "exists_assumption", "witness": "w",
             "scope": "witness-scope", "from": ["exists-not-p"]},
            {"id": "all-p-at-w", "formula": atom("P", "w"),
             "rule": "forall_elim", "individual": "w", "from": ["all-p"]},
            {"id": "witness-contradiction", "formula": {"false": True},
             "rule": "not_elim", "from": ["all-p-at-w", "open-witness"]},
            {"id": "close-existential", "formula": {"false": True},
             "rule": "exists_elim", "discharge": "witness-scope",
             "from": ["exists-not-p", "witness-contradiction"]},
        ]

        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # A contradiction derived from an unrelated predicate must not close
        # the existential witness scope.
        invalid = [dict(step) for step in steps]
        invalid[4] = dict(
            invalid[4],
            **{"from": ["all-p-at-w", "all-p"]},
        )
        passed, reason = _verify_predicate_proof(expected, {"steps": invalid})
        self.assertFalse(passed, "unrelated premises were accepted as complementary")
        self.assertIn("invalid 'not_elim' derivation", reason)


class PredicateEqualityNegationEliminationAliasTests(unittest.TestCase):
    def test_not_elim_accepts_reversed_equality_and_inequality_terms(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        equality = {"equals": ["a", "b"]}
        inequality = {"not_equals": ["b", "a"]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {},
            "premises": [equality, inequality],
            "conclusion": {"false": True},
        }
        steps = [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "neq", "formula": inequality, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "false", "formula": {"false": True}, "rule": "not_elim",
             "from": ["eq", "neq"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_not_elim_rejects_inequality_for_a_different_pair(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        equality = {"equals": ["a", "b"]}
        unrelated = {"not_equals": ["a", "c"]}
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {},
            "premises": [equality, unrelated],
            "conclusion": {"false": True},
        }
        steps = [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "neq", "formula": unrelated, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "false", "formula": {"false": True}, "rule": "not_elim",
             "from": ["eq", "neq"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed, "not_elim accepted an inequality for another pair")
        self.assertIn("invalid 'not_elim' derivation", reason)

class PredicateExplicitEqualityRuleTests(unittest.TestCase):
    def test_equality_symmetry_derives_reversed_pair(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        equality = {"equals": ["a", "b"]}
        reversed_equality = {"equals": ["b", "a"]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {},
            "premises": [equality],
            "conclusion": reversed_equality,
        }
        steps = [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "sym", "formula": reversed_equality,
             "rule": "equality_symmetry", "from": ["eq"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_equality_symmetry_rejects_unrelated_pair(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        equality = {"equals": ["a", "b"]}
        unrelated = {"equals": ["a", "c"]}
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {},
            "premises": [equality],
            "conclusion": unrelated,
        }
        steps = [
            {"id": "eq", "formula": equality, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "sym", "formula": unrelated,
             "rule": "equality_symmetry", "from": ["eq"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed, "equality symmetry accepted a different pair")
        self.assertIn("invalid 'equality_symmetry' derivation", reason)

    def test_equality_transitivity_accepts_reversed_middle_orientation(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        ab = {"equals": ["a", "b"]}
        cb = {"equals": ["c", "b"]}
        ac = {"equals": ["a", "c"]}
        expected = {
            "domain": ["a", "b", "c"],
            "predicates": {},
            "premises": [ab, cb],
            "conclusion": ac,
        }
        steps = [
            {"id": "ab", "formula": ab, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "cb", "formula": cb, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "ac", "formula": ac, "rule": "equality_transitivity",
             "from": ["ab", "cb"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_equality_transitivity_rejects_disconnected_pairs(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        ab = {"equals": ["a", "b"]}
        cd = {"equals": ["c", "d"]}
        ad = {"equals": ["a", "d"]}
        expected = {
            "domain": ["a", "b", "c", "d"],
            "predicates": {},
            "premises": [ab, cd],
            "conclusion": ad,
        }
        steps = [
            {"id": "ab", "formula": ab, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "cd", "formula": cd, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "ad", "formula": ad, "rule": "equality_transitivity",
             "from": ["ab", "cd"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed, "equality transitivity accepted disconnected pairs")
        self.assertIn("invalid 'equality_transitivity' derivation", reason)

    def test_equality_transitivity_accepts_all_endpoint_orientations(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        for first in (["a", "b"], ["b", "a"]):
            for second in (["b", "c"], ["c", "b"]):
                for conclusion in (["a", "c"], ["c", "a"]):
                    with self.subTest(first=first, second=second, conclusion=conclusion):
                        first_formula = {"equals": first}
                        second_formula = {"equals": second}
                        target = {"equals": conclusion}
                        expected = {
                            "domain": ["a", "b", "c"],
                            "predicates": {},
                            "premises": [first_formula, second_formula],
                            "conclusion": target,
                        }
                        steps = [
                            {"id": "first", "formula": first_formula,
                             "rule": "premise", "premise_index": 0, "from": []},
                            {"id": "second", "formula": second_formula,
                             "rule": "premise", "premise_index": 1, "from": []},
                            {"id": "transitive", "formula": target,
                             "rule": "equality_transitivity", "from": ["first", "second"]},
                        ]
                        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
                        self.assertTrue(passed, reason)



class ProofTraceReferenceIntegrityTests(unittest.TestCase):
    """Reject ambiguous identifiers and non-causal references in both verifiers."""

    @staticmethod
    def _predicate_fixture(steps):
        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [atom],
            "conclusion": atom,
        }
        return _verify_predicate_proof(expected, {"steps": steps})

    @staticmethod
    def _logic_fixture(steps):
        expected = {"premises": ["p"], "conclusion": "p"}
        return _verify_logic_proof(expected, {"steps": steps})

    def test_predicate_proof_rejects_duplicate_step_ids(self):
        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        passed, reason = self._predicate_fixture([
            {"id": "same", "formula": atom, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "same", "formula": atom, "rule": "premise",
             "premise_index": 0, "from": []},
        ])
        self.assertFalse(passed)
        self.assertIn("duplicate predicate proof step id", reason)

    def test_logic_proof_rejects_duplicate_step_ids(self):
        steps = [
            {"id": "same", "formula": "p", "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "same", "formula": "p", "rule": "premise",
             "premise_index": 0, "from": []},
        ]
        passed, reason = self._logic_fixture(steps)
        self.assertFalse(passed)
        self.assertIn("duplicate proof step id", reason)

    def test_predicate_proof_rejects_forward_references(self):
        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        passed, reason = self._predicate_fixture([
            {"id": "derive", "formula": atom, "rule": "copy", "from": ["later"]},
            {"id": "later", "formula": atom, "rule": "premise",
             "premise_index": 0, "from": []},
        ])
        self.assertFalse(passed)
        self.assertIn("unavailable earlier steps", reason)

    def test_logic_proof_rejects_forward_references(self):
        steps = [
            {"id": "derive", "formula": "p", "rule": "copy", "from": ["later"]},
            {"id": "later", "formula": "p", "rule": "premise",
             "premise_index": 0, "from": []},
        ]
        passed, reason = self._logic_fixture(steps)
        self.assertFalse(passed)
        self.assertIn("unavailable earlier steps", reason)


class PropositionalScopeBoundaryTests(unittest.TestCase):
    """Exercise exact scope-depth and identifier-reuse boundaries."""

    def test_logic_proof_accepts_exactly_eight_nested_scopes(self):
        steps = [
            {"id": "premise", "formula": "p", "rule": "premise",
             "premise_index": 0, "from": []}
        ]
        consequent = "p"
        for index in range(8):
            steps.append({
                "id": f"assume-{index}", "formula": f"a{index}",
                "rule": "assumption", "scope": f"scope-{index}", "from": []
            })
        for index in reversed(range(8)):
            consequent = f"(not a{index}) or ({consequent})"
            steps.append({
                "id": f"close-{index}", "formula": consequent,
                "rule": "implication_intro",
                "discharge": f"assume-{index}",
                "from": ["premise"] if index == 7 else [f"close-{index + 1}"],
            })
        expected = {"premises": ["p"], "conclusion": consequent}
        passed, reason = _verify_logic_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

    def test_predicate_proof_cannot_reopen_a_discharged_scope_identifier(self):
        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        universal = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "P", "args": ["x"]}
        }}}
        target = {"implies": [atom, atom]}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [universal],
            "conclusion": target,
        }
        steps = [
            {"id": "universal-premise", "formula": universal, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "assume-first", "formula": atom, "rule": "assumption",
             "scope": "reused", "from": []},
            {"id": "branch-result", "formula": atom, "rule": "forall_elim",
             "individual": "a", "from": ["universal-premise"]},
            {"id": "close-first", "formula": target,
             "rule": "implication_intro", "discharge": "reused",
             "from": ["assume-first", "branch-result"]},
            {"id": "assume-second", "formula": atom, "rule": "assumption",
             "scope": "reused", "from": []},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("invalid 'assumption' derivation", reason)

    def test_logic_proof_cannot_reopen_a_discharged_scope_identifier(self):
        steps = [
            {"id": "premise", "formula": "p", "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "assume-first", "formula": "a", "rule": "assumption",
             "scope": "reused", "from": []},
            {"id": "close-first", "formula": "(not a) or p",
             "rule": "implication_intro", "discharge": "assume-first",
             "from": ["premise"]},
            {"id": "assume-second", "formula": "b", "rule": "assumption",
             "scope": "reused", "from": []},
        ]
        passed, reason = _verify_logic_proof(
            {"premises": ["p"], "conclusion": "(not a) or p"},
            {"steps": steps},
        )
        self.assertFalse(passed)
        self.assertIn("invalid application of rule 'assumption'", reason)

class PropositionalBiconditionalRuleTests(unittest.TestCase):
    """Check explicit biconditional introduction and elimination."""

    def test_iff_introduction_requires_both_implication_directions(self):
        forward = "(not p) or q"
        backward = "(not q) or p"
        conclusion = f"({forward}) and ({backward})"
        steps = [
            {"id": "forward", "formula": forward, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "backward", "formula": backward, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "equivalence", "formula": conclusion, "rule": "iff_intro",
             "from": ["forward", "backward"]},
        ]
        passed, reason = _verify_logic_proof(
            {"premises": [forward, backward], "conclusion": conclusion},
            {"steps": steps},
        )
        self.assertTrue(passed, reason)

    def test_iff_introduction_rejects_duplicate_direction(self):
        forward = "(not p) or q"
        conclusion = f"({forward}) and ({forward})"
        steps = [
            {"id": "one", "formula": forward, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "two", "formula": forward, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "equivalence", "formula": conclusion, "rule": "iff_intro",
             "from": ["one", "two"]},
        ]
        passed, reason = _verify_logic_proof(
            {"premises": [forward, forward], "conclusion": conclusion},
            {"steps": steps},
        )
        self.assertFalse(passed)
        self.assertIn("iff_intro", reason)

    def test_iff_elimination_derives_consequent_from_either_direction(self):
        forward = "(not p) or q"
        backward = "(not q) or p"
        equivalence = f"({forward}) and ({backward})"
        steps = [
            {"id": "equivalence", "formula": equivalence, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "source", "formula": "p", "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "result", "formula": "q", "rule": "iff_elim",
             "from": ["equivalence", "source"]},
        ]
        passed, reason = _verify_logic_proof(
            {"premises": [equivalence, "p"], "conclusion": "q"},
            {"steps": steps},
        )
        self.assertTrue(passed, reason)

    def test_iff_elimination_accepts_reversed_reference_order(self):
        forward = "(not p) or q"
        backward = "(not q) or p"
        equivalence = f"({forward}) and ({backward})"
        steps = [
            {"id": "equivalence", "formula": equivalence, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "source", "formula": "p", "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "result", "formula": "q", "rule": "iff_elim",
             "from": ["source", "equivalence"]},
        ]
        passed, reason = _verify_logic_proof(
            {"premises": [equivalence, "p"], "conclusion": "q"},
            {"steps": steps},
        )
        self.assertTrue(passed, f"reversed iff/source references: {reason}")

    def test_iff_elimination_rejects_unrelated_source(self):
        forward = "(not p) or q"
        backward = "(not q) or p"
        equivalence = f"({forward}) and ({backward})"
        steps = [
            {"id": "equivalence", "formula": equivalence, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "source", "formula": "r", "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "result", "formula": "q", "rule": "iff_elim",
             "from": ["equivalence", "source"]},
        ]
        passed, reason = _verify_logic_proof(
            {"premises": [equivalence, "r"], "conclusion": "q"},
            {"steps": steps},
        )
        self.assertFalse(passed)
        self.assertIn("iff_elim", reason)

class PropositionalBiconditionalIntegrityTests(unittest.TestCase):
    def test_iff_elimination_rejects_two_unrelated_implications(self):
        malformed = "((not p) or q) and ((not r) or s)"
        steps = [
            {"id": "equivalence", "formula": malformed, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "source", "formula": "p", "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "result", "formula": "q", "rule": "iff_elim",
             "from": ["equivalence", "source"]},
        ]
        passed, reason = _verify_logic_proof(
            {"premises": [malformed, "p"], "conclusion": "q"},
            {"steps": steps},
        )
        self.assertFalse(passed)
        self.assertIn("iff_elim", reason)



class PropositionalDisjunctionOrderRegressionTests(unittest.TestCase):
    def test_or_elimination_accepts_case_branches_in_reverse_reference_order(self):
        expected = {"premises": ["p", "not p or r", "not q or r"], "conclusion": "r"}
        steps = [
            {"id": "prem-p", "formula": "p", "rule": "premise", "premise_index": 0, "from": []},
            {"id": "prem-p-r", "formula": "not p or r", "rule": "premise", "premise_index": 1, "from": []},
            {"id": "prem-q-r", "formula": "not q or r", "rule": "premise", "premise_index": 2, "from": []},
            {"id": "make-disjunction", "formula": "p or q", "rule": "or_intro", "from": ["prem-p"]},
            {"id": "assume-p", "formula": "p", "rule": "assumption", "scope": "p-case", "from": []},
            {"id": "derive-p", "formula": "r", "rule": "modus_ponens", "from": ["prem-p-r", "assume-p"]},
            {"id": "close-p", "formula": "not p or r", "rule": "implication_intro",
             "discharge": "assume-p", "from": ["derive-p"]},
            {"id": "assume-q", "formula": "q", "rule": "assumption", "scope": "q-case", "from": []},
            {"id": "derive-q", "formula": "r", "rule": "modus_ponens", "from": ["prem-q-r", "assume-q"]},
            {"id": "close-q", "formula": "not q or r", "rule": "implication_intro",
             "discharge": "assume-q", "from": ["derive-q"]},
            {"id": "merge", "formula": "r", "rule": "or_elim",
             "from": ["make-disjunction", "close-q", "close-p"]},
        ]
        passed, reason = _verify_logic_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

class PredicateNaryDisjunctionAlphaNormalizationTests(unittest.TestCase):
    def test_nary_or_elimination_matches_alpha_renamed_quantified_disjuncts(self):
        def universal(variable, predicate):
            return {"forall": {"var": variable, "formula": {
                "atom": {"predicate": predicate, "args": [variable]}
            }}}

        p, q, s = universal("x", "P"), universal("y", "Q"), universal("z", "S")
        result = {"atom": {"predicate": "R", "args": ["a"]}}
        disjunction = {"or": [p, q, s]}
        implications = [
            {"implies": [universal("u", "P"), result]},
            {"implies": [universal("v", "Q"), result]},
            {"implies": [universal("w", "S"), result]},
        ]
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": ["a"], "S": ["a"], "R": ["a"]},
            "premises": [disjunction, *implications],
            "conclusion": result,
        }
        steps = [
            {"id": "disjunction", "formula": disjunction, "rule": "premise",
             "premise_index": 0, "from": []},
        ]
        for index, (formula, implication, name) in enumerate(
            zip((p, q, s), implications, ("p", "q", "s")), start=1
        ):
            steps.extend([
                {"id": f"implication-{name}", "formula": implication,
                 "rule": "premise", "premise_index": index, "from": []},
                {"id": f"assume-{name}", "formula": formula,
                 "rule": "assumption", "scope": f"case-{name}", "from": []},
                {"id": f"derive-{name}", "formula": result, "rule": "modus_ponens",
                 "from": [f"implication-{name}", f"assume-{name}"]},
                {"id": f"close-{name}", "formula": implication,
                 "rule": "implication_intro", "discharge": f"case-{name}",
                 "from": [f"assume-{name}", f"derive-{name}"]},
            ])
        steps.append({
            "id": "merge", "formula": result, "rule": "or_elim",
            "from": ["disjunction", "close-s", "close-p", "close-q"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

class PredicateNaryDisjunctionCaptureRegressionTests(unittest.TestCase):
    def test_nary_or_elimination_rejects_free_name_captured_by_alpha_renaming(self):
        def universal(variable, args):
            return {"forall": {"var": variable, "formula": {
                "atom": {"predicate": "R", "args": args}
            }}}

        p = universal("x", ["x", "a"])
        q = universal("y", ["y", "b"])
        s = universal("z", ["z", "a"])
        # This is not alpha-equivalent to p: the second argument is bound
        # by u here, whereas it is the free individual a in p.
        captured_p = universal("u", ["u", "u"])
        result = {"atom": {"predicate": "Done", "args": ["a"]}}
        disjunction = {"or": [p, q, s]}
        branch_antecedents = [captured_p, q, s]
        implications = [{"implies": [item, result]} for item in branch_antecedents]
        expected = {
            "domain": ["a", "b"],
            "predicates": {"Done": ["a"]},
            "relations": {"R": [["a", "a"], ["a", "b"], ["b", "b"]]},
            "relation_arities": {"R": 2},
            "premises": [disjunction, *implications],
            "conclusion": result,
        }
        steps = [
            {"id": "disjunction", "formula": disjunction, "rule": "premise",
             "premise_index": 0, "from": []},
        ]
        for index, (antecedent, implication, name) in enumerate(
            zip(branch_antecedents, implications, ("p", "q", "s")), start=1
        ):
            steps.extend([
                {"id": f"implication-{name}", "formula": implication,
                 "rule": "premise", "premise_index": index, "from": []},
                {"id": f"assume-{name}", "formula": antecedent,
                 "rule": "assumption", "scope": f"case-{name}", "from": []},
                {"id": f"derive-{name}", "formula": result, "rule": "modus_ponens",
                 "from": [f"implication-{name}", f"assume-{name}"]},
                {"id": f"close-{name}", "formula": implication,
                 "rule": "implication_intro", "discharge": f"case-{name}",
                 "from": [f"assume-{name}", f"derive-{name}"]},
            ])
        steps.append({
            "id": "merge", "formula": result, "rule": "or_elim",
            "from": ["disjunction", "close-p", "close-q", "close-s"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertFalse(passed, "alpha-renaming captured a free individual")
        self.assertIn("or_elim", reason)



class PredicateExistentialIntroductionCaptureTests(unittest.TestCase):
    def test_exists_intro_avoids_capturing_free_individual_under_nested_binder(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda left, right: {
            "atom": {"predicate": "R", "args": [left, right]}
        }
        # Substituting a for x in exists x. forall a. R(x, a) must
        # alpha-rename the inner binder; the free a must remain free.
        target = {"exists": {"var": "x", "formula": {
            "forall": {"var": "a", "formula": atom("x", "a")}
        }}}
        valid_instance = {"forall": {"var": "z", "formula": atom("a", "z")}}
        captured_diagonal = {"forall": {"var": "z", "formula": atom("z", "z")}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {},
            "relations": {"R": [["a", "a"], ["a", "b"], ["b", "a"], ["b", "b"]]},
            "relation_arities": {"R": 2},
            "premises": [valid_instance],
            "conclusion": target,
        }
        valid_proof = {"steps": [
            {"id": "instance", "formula": valid_instance, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "introduce", "formula": target, "rule": "exists_intro",
             "individual": "a", "from": ["instance"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, valid_proof)
        self.assertTrue(passed, reason)

        invalid_expected = {**expected, "premises": [captured_diagonal]}
        invalid_proof = {"steps": [
            {"id": "diagonal", "formula": captured_diagonal, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "introduce", "formula": target, "rule": "exists_intro",
             "individual": "a", "from": ["diagonal"]},
        ]}
        passed, _ = _verify_predicate_proof(invalid_expected, invalid_proof)
        self.assertFalse(passed, "existential introduction accepted a captured free individual")



class PredicateUniversalIntroductionCaptureTests(unittest.TestCase):
    def test_forall_intro_alpha_renames_inner_binder_before_generalization(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = lambda left, right: {
            "atom": {"predicate": "R", "args": [left, right]}
        }
        premise = {"forall": {"var": "x", "formula": {
            "forall": {"var": "z", "formula": atom("x", "z")}
        }}}
        source = {"forall": {"var": "z", "formula": atom("a", "z")}}
        target = {"forall": {"var": "y", "formula": {
            "forall": {"var": "z", "formula": atom("y", "z")}
        }}}
        captured_target = {"forall": {"var": "y", "formula": {
            "forall": {"var": "z", "formula": atom("y", "y")}
        }}}
        expected = {
            "domain": ["a", "b"],
            "predicates": {},
            "relations": {"R": [["a", "a"], ["a", "b"], ["b", "a"], ["b", "b"]]},
            "relation_arities": {"R": 2},
            "premises": [premise],
            "conclusion": target,
        }
        valid_proof = {"steps": [
            {"id": "premise", "formula": premise, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "instantiate", "formula": source, "rule": "forall_elim",
             "individual": "a", "from": ["premise"]},
            {"id": "generalize", "formula": target, "rule": "forall_intro",
             "individual": "a", "variable": "y", "from": ["instantiate"]},
        ]}
        passed, reason = _verify_predicate_proof(expected, valid_proof)
        self.assertTrue(passed, reason)

        invalid_expected = {**expected, "conclusion": captured_target}
        invalid_proof = {"steps": [
            {"id": "premise", "formula": premise, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "instantiate", "formula": source, "rule": "forall_elim",
             "individual": "a", "from": ["premise"]},
            {"id": "generalize", "formula": captured_target, "rule": "forall_intro",
             "individual": "a", "variable": "y", "from": ["instantiate"]},
        ]}
        passed, _ = _verify_predicate_proof(invalid_expected, invalid_proof)
        self.assertFalse(passed, "universal introduction accepted a captured inner variable")

    def test_generalization_renames_repeated_shadowing_binders_without_capture(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_formula_key, _predicate_generalize,
        )

        source = {"forall": {"var": "y", "formula": {
            "forall": {"var": "y", "formula": {
                "atom": {"predicate": "R", "args": ["a", "y"]}
            }}
        }}}
        expected_generalized = {"forall": {"var": "outer", "formula": {
            "forall": {"var": "inner", "formula": {
                "atom": {"predicate": "R", "args": ["y", "inner"]}
            }}
        }}}
        generalized = _predicate_generalize(source, "a", "y")
        self.assertEqual(
            _predicate_formula_key(generalized),
            _predicate_formula_key(expected_generalized),
            "generalization captured a free variable under repeated shadowing binders",
        )



class ProofReiterationRuleTests(unittest.TestCase):
    """Reiteration and copy restate one visible earlier formula without changing it."""

    def test_logic_reiteration_repeats_the_exact_formula(self):
        proof = {"steps": [
            {"id": "premise", "formula": "p", "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "repeat", "formula": "p", "rule": "reiteration",
             "from": ["premise"]},
        ]}
        passed, reason = _verify_logic_proof(
            {"premises": ["p"], "conclusion": "p"}, proof
        )
        self.assertTrue(passed, reason)

    def test_logic_copy_alias_repeats_the_exact_formula(self):
        proof = {"steps": [
            {"id": "premise", "formula": "p", "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "copy", "formula": "p", "rule": "copy",
             "from": ["premise"]},
        ]}
        passed, reason = _verify_logic_proof(
            {"premises": ["p"], "conclusion": "p"}, proof
        )
        self.assertTrue(passed, reason)

    def test_logic_reiteration_cannot_change_the_formula(self):
        proof = {"steps": [
            {"id": "premise", "formula": "p", "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "changed", "formula": "q", "rule": "reiteration",
             "from": ["premise"]},
        ]}
        passed, reason = _verify_logic_proof(
            {"premises": ["p"], "conclusion": "q"}, proof
        )
        self.assertFalse(passed)
        self.assertIn("reiteration", reason)

    def test_predicate_reiteration_accepts_alpha_equivalent_formula(self):
        source = {"forall": {"var": "x", "formula": {
            "atom": {"predicate": "P", "args": ["x"]}
        }}}
        renamed = {"forall": {"var": "y", "formula": {
            "atom": {"predicate": "P", "args": ["y"]}
        }}}
        proof = {"steps": [
            {"id": "premise", "formula": source, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "repeat", "formula": renamed, "rule": "reiteration",
             "from": ["premise"]},
        ]}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [source],
            "conclusion": renamed,
        }
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_predicate_copy_alias_repeats_the_formula(self):
        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        proof = {"steps": [
            {"id": "premise", "formula": atom, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "copy", "formula": atom, "rule": "copy",
             "from": ["premise"]},
        ]}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [atom],
            "conclusion": atom,
        }
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_predicate_reiteration_rejects_a_changed_formula(self):
        p = {"atom": {"predicate": "P", "args": ["a"]}}
        q = {"atom": {"predicate": "Q", "args": ["a"]}}
        proof = {"steps": [
            {"id": "premise", "formula": p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "changed", "formula": q, "rule": "reiteration",
             "from": ["premise"]},
        ]}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"], "Q": []},
            "premises": [p],
            "conclusion": q,
        }
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("reiteration", reason)


class PredicateEntailmentInputValidationOrderTests(unittest.TestCase):
    """Vacuous truth must never skip validation of later premises or the conclusion."""

    @staticmethod
    def _base():
        return {
            "domain": ["a"],
            "predicates": {},
            "premises": [{"not": {"equals": ["a", "a"]}}],
            "conclusion": {"equals": ["a", "a"]},
        }

    def test_false_first_premise_does_not_hide_malformed_later_premise(self):
        spec = self._base()
        spec["premises"].append({"and": []})
        with self.assertRaisesRegex(ValueError, "non-empty formula list"):
            _predicate_entails(spec)

    def test_false_premises_do_not_hide_malformed_conclusion(self):
        spec = self._base()
        spec["conclusion"] = {"implies": []}
        with self.assertRaisesRegex(ValueError, "exactly two formulas"):
            _predicate_entails(spec)

    def test_valid_false_premise_still_uses_vacuous_truth(self):
        self.assertTrue(_predicate_entails(self._base()))


class PropositionalFormulaComplexityLimitTests(unittest.TestCase):
    """Propositional parsing rejects oversized trees before proof verification."""

    def test_logic_formula_within_depth_limit_is_accepted(self):
        from examples.evaluate_architect_taskbench import _logic_tree

        _logic_tree("not " * 62 + "p")

    def test_logic_formula_over_depth_limit_is_rejected(self):
        from examples.evaluate_architect_taskbench import _logic_tree

        with self.assertRaisesRegex(ValueError, "64-level nesting limit"):
            _logic_tree("not " * 63 + "p")

    def test_logic_formula_over_node_budget_is_rejected(self):
        from examples.evaluate_architect_taskbench import _logic_tree

        source = " or ".join(["p"] * 10000)
        with self.assertRaisesRegex(ValueError, "10000-node budget"):
            _logic_tree(source)

    def test_logic_formula_over_character_limit_is_rejected(self):
        from examples.evaluate_architect_taskbench import _logic_tree

        with self.assertRaisesRegex(ValueError, "65536-character limit"):
            _logic_tree(" " + "p" * 65536)


    def test_logic_parser_rejects_extreme_unary_nesting_without_recursion_leak(self):
        from examples.evaluate_architect_taskbench import _logic_tree

        source = "not " * 5000 + "p"
        with self.assertRaises((ValueError, SyntaxError)):
            _logic_tree(source)


class PropositionalAggregateParsingBudgetTests(unittest.TestCase):
    """A single budget bounds all propositional formulas in a proof or entailment."""

    @staticmethod
    def _formula(atom_count):
        return " or ".join(["p"] * atom_count)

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
        return {
            "premises": [formula],
            "conclusion": formula,
        }, {"steps": steps}

    def test_proof_trace_within_aggregate_parse_budget_is_accepted(self):
        formula = self._formula(500)
        expected, proof = self._proof(formula, 80)
        passed, reason = _verify_logic_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_proof_trace_over_aggregate_parse_budget_is_rejected(self):
        formula = self._formula(1000)
        expected, proof = self._proof(formula, 100)
        passed, reason = _verify_logic_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("100000-node budget", reason)

    def test_entailment_within_aggregate_parse_budget_is_evaluated(self):
        from examples.evaluate_architect_taskbench import _logic_counterexample

        formula = self._formula(500)
        result = _logic_counterexample({
            "premises": [formula] * 80,
            "conclusion": "p",
        })
        self.assertIsNone(result)

    def test_entailment_over_aggregate_parse_budget_is_rejected(self):
        from examples.evaluate_architect_taskbench import _logic_counterexample

        formula = self._formula(1000)
        with self.assertRaisesRegex(ValueError, "100000-node budget"):
            _logic_counterexample({
                "premises": [formula] * 100,
                "conclusion": "p",
            })


class PropositionalTruthEvaluationBudgetTests(unittest.TestCase):
    """Truth-table search shares one work budget across all assignments."""

    @staticmethod
    def _tautology_clause_count(count):
        names = [f"p{index % 12}" for index in range(count)]
        return " and ".join(f"({name} or not {name})" for name in names)

    def test_truth_table_evaluation_within_work_budget_completes(self):
        from examples.evaluate_architect_taskbench import _logic_counterexample

        formula = self._tautology_clause_count(24)
        self.assertIsNone(_logic_counterexample({
            "premises": [formula],
            "conclusion": "True",
        }))

    def test_truth_table_evaluation_over_work_budget_is_rejected(self):
        from examples.evaluate_architect_taskbench import _logic_counterexample

        formula = self._tautology_clause_count(1000)
        with self.assertRaisesRegex(ValueError, "1000000-node budget"):
            _logic_counterexample({
                "premises": [formula],
                "conclusion": "True",
            })

    def test_truth_table_budget_is_reset_between_independent_searches(self):
        from examples.evaluate_architect_taskbench import _logic_counterexample

        formula = self._tautology_clause_count(24)
        spec = {"premises": [formula], "conclusion": "True"}
        self.assertIsNone(_logic_counterexample(spec))
        self.assertIsNone(_logic_counterexample(spec))


class PredicateEntailmentAggregateEvaluationBudgetTests(unittest.TestCase):
    """All formulas in one finite entailment share a cumulative work budget."""

    @staticmethod
    def _formula(atom_count):
        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        return {"and": [dict(atom) for _ in range(atom_count)]}

    def test_entailment_within_aggregate_budget_is_evaluated(self):
        formula = self._formula(500)
        spec = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [formula] * 80,
            "conclusion": formula,
        }
        self.assertTrue(_predicate_entails(spec))

    def test_entailment_over_aggregate_budget_is_rejected(self):
        formula = self._formula(1000)
        spec = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [formula] * 100,
            "conclusion": formula,
        }
        with self.assertRaisesRegex(ValueError, "100000-node budget"):
            _predicate_entails(spec)


class PredicateInterpretationSizeLimitTests(unittest.TestCase):
    """Finite interpretation metadata has explicit count and aggregate tuple caps."""

    def test_interpretation_accepts_the_predicate_declaration_limit(self):
        from examples.evaluate_architect_taskbench import _predicate_interpretation

        predicates = {f"P{index}": [] for index in range(256)}
        parsed, relations, arities = _predicate_interpretation(
            predicates, {}, ["a"], {}
        )
        self.assertEqual(len(parsed), 256)
        self.assertEqual(relations, {})
        self.assertEqual(arities, {})

    def test_interpretation_rejects_too_many_predicates(self):
        from examples.evaluate_architect_taskbench import _predicate_interpretation

        predicates = {f"P{index}": [] for index in range(257)}
        with self.assertRaisesRegex(ValueError, "256-predicate limit"):
            _predicate_interpretation(predicates, {}, ["a"], {})

    def test_interpretation_rejects_too_many_relation_declarations(self):
        from examples.evaluate_architect_taskbench import _predicate_interpretation

        relations = {f"R{index}": [] for index in range(129)}
        with self.assertRaisesRegex(ValueError, "128-relation limit"):
            _predicate_interpretation({}, relations, ["a", "b"], {
                name: 2 for name in relations
            })

    def test_interpretation_accepts_the_relation_declaration_limit(self):
        from examples.evaluate_architect_taskbench import _predicate_interpretation

        relations = {f"R{index}": [] for index in range(128)}
        parsed, extensions, arities = _predicate_interpretation(
            {}, relations, ["a", "b"], {name: 2 for name in relations}
        )
        self.assertEqual(parsed, {})
        self.assertEqual(len(extensions), 128)
        self.assertEqual(len(arities), 128)

    def test_interpretation_accepts_the_aggregate_tuple_limit(self):
        from itertools import product
        from examples.evaluate_architect_taskbench import _predicate_interpretation

        domain = [f"d{index}" for index in range(8)]
        tuples = [list(row) for row in list(product(domain, repeat=4))[:256]]
        relations = {f"R{index}": tuples for index in range(32)}
        arities = {name: 4 for name in relations}
        parsed, extensions, declared = _predicate_interpretation(
            {}, relations, domain, arities
        )
        self.assertEqual(parsed, {})
        self.assertEqual(len(extensions), 32)
        self.assertEqual(len(declared), 32)

    def test_interpretation_rejects_aggregate_relation_tuple_overflow(self):
        from itertools import product
        from examples.evaluate_architect_taskbench import _predicate_interpretation

        domain = [f"d{index}" for index in range(8)]
        tuples = [list(row) for row in list(product(domain, repeat=4))[:256]]
        relations = {f"R{index}": tuples for index in range(33)}
        arities = {name: 4 for name in relations}
        with self.assertRaisesRegex(ValueError, "8192-tuple aggregate limit"):
            _predicate_interpretation({}, relations, domain, arities)


class PredicateRelationOperationDeclarationLimitTests(unittest.TestCase):
    """Composition and inclusion metadata lists are bounded before traversal."""

    def test_composition_declarations_accept_exact_limit(self):
        from examples.evaluate_architect_taskbench import _predicate_relation_operations

        names = [f"R{index}" for index in range(16)]
        relations = {name: set() for name in names}
        arities = {name: 2 for name in names}
        compositions = [
            {"result": result, "left": left, "right": right}
            for result in names for left in names for right in names
        ]
        parsed = _predicate_relation_operations(
            {}, compositions, [], relations, arities
        )
        self.assertEqual(len(parsed["compositions"]), 4096)

    def test_composition_declarations_reject_limit_plus_one(self):
        from examples.evaluate_architect_taskbench import _predicate_relation_operations

        with self.assertRaisesRegex(ValueError, "4096-declaration limit"):
            _predicate_relation_operations({}, [{}] * 4097, {}, {}, {})

    def test_inclusion_declarations_accept_exact_limit(self):
        from examples.evaluate_architect_taskbench import _predicate_relation_operations

        names = [f"R{index}" for index in range(64)]
        relations = {name: set() for name in names}
        arities = {name: 2 for name in names}
        inclusions = [
            {"subrelation": sub, "superrelation": sup}
            for sub in names for sup in names
        ]
        parsed = _predicate_relation_operations(
            {}, [], inclusions, relations, arities
        )
        self.assertEqual(len(parsed["inclusions"]), 4096)

    def test_inclusion_declarations_reject_limit_plus_one(self):
        from examples.evaluate_architect_taskbench import _predicate_relation_operations

        with self.assertRaisesRegex(ValueError, "4096-declaration limit"):
            _predicate_relation_operations({}, [], [{}] * 4097, {}, {})


class PredicateUnaryAndRelationPropertyLimitTests(unittest.TestCase):
    """Unary memberships and relation-law declarations are capped before scanning."""

    def test_unary_extension_accepts_full_finite_domain(self):
        from examples.evaluate_architect_taskbench import _predicate_interpretation

        predicates, relations, arities = _predicate_interpretation(
            {"P": ["a", "b"]}, {}, ["a", "b"], {}
        )
        self.assertEqual(predicates, {"P": {"a", "b"}})
        self.assertEqual(relations, {})
        self.assertEqual(arities, {})

    def test_unary_extension_rejects_membership_list_larger_than_domain(self):
        from examples.evaluate_architect_taskbench import _predicate_interpretation

        with self.assertRaisesRegex(ValueError, "exceeds the domain size"):
            _predicate_interpretation(
                {"P": ["a", "a", "a"]}, {}, ["a", "b"], {}
            )

    def test_relation_property_list_rejects_more_than_supported_laws(self):
        from examples.evaluate_architect_taskbench import _predicate_relation_properties

        with self.assertRaisesRegex(ValueError, "relation properties"):
            _predicate_relation_properties(
                {"R": ["reflexive"] * 4},
                {"R": set()},
                {"R": 2},
                ["a"],
            )

    def test_relation_property_map_has_a_declaration_count_limit(self):
        from examples.evaluate_architect_taskbench import _predicate_relation_properties

        raw = {f"R{index}": ["symmetric"] for index in range(129)}
        with self.assertRaisesRegex(ValueError, "128-relation limit"):
            _predicate_relation_properties(raw, {}, {}, ["a"])


class PredicateRelationMetadataWorkBudgetTests(unittest.TestCase):
    """Large but structurally valid relation declarations have bounded validation cost."""

    def test_inverse_declaration_map_has_a_count_limit(self):
        from examples.evaluate_architect_taskbench import _predicate_relation_operations

        inverses = {f"R{index}": f"S{index}" for index in range(129)}
        with self.assertRaisesRegex(ValueError, "128-declaration limit"):
            _predicate_relation_operations(inverses, [], [], {}, {})

    def test_relation_arity_map_has_a_count_limit(self):
        from examples.evaluate_architect_taskbench import _predicate_interpretation

        arities = {f"R{index}": 2 for index in range(129)}
        with self.assertRaisesRegex(ValueError, "128-relation limit"):
            _predicate_interpretation({}, {}, ["a", "b"], arities)

    def test_composition_validation_stops_at_cumulative_pair_budget(self):
        from itertools import product, islice
        from examples.evaluate_architect_taskbench import _predicate_relation_operations

        domain = [f"d{index}" for index in range(8)]
        universal = {(left, right) for left in domain for right in domain}
        names = [f"R{index}" for index in range(128)]
        relations = {name: universal for name in names}
        arities = {name: 2 for name in names}
        combinations = islice(product(names[:2], names, names), 245)
        compositions = [
            {"result": result, "left": left, "right": right}
            for result, left, right in combinations
        ]
        with self.assertRaisesRegex(ValueError, "1000000-pair work budget"):
            _predicate_relation_operations(
                {}, compositions, [], relations, arities
            )


class ProofRuleIdentifierTypeValidationTests(unittest.TestCase):
    """Malformed proof rule identifiers are rejected instead of raising TypeError."""

    def test_predicate_verifier_rejects_unhashable_rule_identifiers(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [atom],
            "conclusion": atom,
        }
        for invalid_rule in ([], {}, ["premise"], {"rule": "premise"}):
            with self.subTest(rule=invalid_rule):
                passed, reason = _verify_predicate_proof(expected, {"steps": [{
                    "id": "bad-rule",
                    "formula": atom,
                    "rule": invalid_rule,
                    "premise_index": 0,
                    "from": [],
                }]})
                self.assertFalse(passed)
                self.assertIn("non-empty string rule", reason)

    def test_logic_verifier_rejects_unhashable_rule_identifiers(self):
        from examples.evaluate_architect_taskbench import _verify_logic_proof

        expected = {"premises": ["p"], "conclusion": "p"}
        for invalid_rule in ([], {}, ["premise"], {"rule": "premise"}):
            with self.subTest(rule=invalid_rule):
                passed, reason = _verify_logic_proof(expected, {"steps": [{
                    "id": "bad-rule",
                    "formula": "p",
                    "rule": invalid_rule,
                    "premise_index": 0,
                    "from": [],
                }]})
                self.assertFalse(passed)
                self.assertIn("non-empty string rule", reason)

    def test_both_verifiers_reject_empty_rule_strings(self):
        from examples.evaluate_architect_taskbench import (
            _verify_logic_proof,
            _verify_predicate_proof,
        )

        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        predicate_expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [atom],
            "conclusion": atom,
        }
        logic_expected = {"premises": ["p"], "conclusion": "p"}
        for invalid_rule in ("", "   "):
            with self.subTest(rule=invalid_rule):
                passed, reason = _verify_predicate_proof(predicate_expected, {"steps": [{
                    "id": "bad-rule", "formula": atom, "rule": invalid_rule,
                    "premise_index": 0, "from": [],
                }]})
                self.assertFalse(passed)
                self.assertIn("non-empty string rule", reason)
                passed, reason = _verify_logic_proof(logic_expected, {"steps": [{
                    "id": "bad-rule", "formula": "p", "rule": invalid_rule,
                    "premise_index": 0, "from": [],
                }]})
                self.assertFalse(passed)
                self.assertIn("non-empty string rule", reason)


class PredicateRelationMetadataExactBoundaryTests(unittest.TestCase):
    """Exactly-at-limit relation metadata remains valid."""

    def test_128_relations_arities_inverses_and_properties_are_accepted(self):
        from examples.evaluate_architect_taskbench import (
            _predicate_interpretation,
            _predicate_relation_operations,
            _predicate_relation_properties,
        )

        names = [f"R{index}" for index in range(128)]
        relations = {name: [] for name in names}
        arities = {name: 2 for name in names}
        predicates, normalized, inferred = _predicate_interpretation(
            {}, relations, ["a", "b"], arities
        )
        self.assertEqual(predicates, {})
        self.assertEqual(len(normalized), 128)
        self.assertEqual(len(inferred), 128)

        inverses = {name: name for name in names}
        operations = _predicate_relation_operations(
            inverses, [], [], normalized, inferred
        )
        self.assertEqual(len(operations["inverses"]), 128)

        properties = {name: ["symmetric"] for name in names}
        checked = _predicate_relation_properties(
            properties, normalized, inferred, ["a", "b"]
        )
        self.assertEqual(len(checked), 128)

    def test_128_relation_arities_exact_limit_is_accepted(self):
        from examples.evaluate_architect_taskbench import _predicate_interpretation

        names = [f"R{index}" for index in range(128)]
        relations = {name: [] for name in names}
        arities = {name: 2 for name in names}
        _, _, parsed = _predicate_interpretation(
            {}, relations, ["a", "b"], arities
        )
        self.assertEqual(len(parsed), 128)


class FormulaAndProofSymbolLengthLimitTests(unittest.TestCase):
    """Identifiers, domain labels, and proof references have bounded lengths."""

    def test_logic_identifier_at_limit_is_accepted(self):
        from examples.evaluate_architect_taskbench import _logic_tree

        tree, names = _logic_tree("p" * 128)
        self.assertEqual(names, {"p" * 128})

    def test_logic_identifier_over_limit_is_rejected(self):
        from examples.evaluate_architect_taskbench import _logic_tree

        with self.assertRaisesRegex(ValueError, "128-character limit"):
            _logic_tree("p" * 129)

    def test_predicate_formula_rejects_oversized_predicate_and_term_names(self):
        from examples.evaluate_architect_taskbench import _predicate_formula_value

        with self.assertRaisesRegex(ValueError, "predicate name"):
            _predicate_formula_value(
                {"atom": {"predicate": "P" * 129, "args": ["a"]}},
                {}, ["a"], {}, {}, {},
            )
        with self.assertRaisesRegex(ValueError, "bounded string terms"):
            _predicate_formula_value(
                {"atom": {"predicate": "P", "args": ["a" * 129]}},
                {}, ["a"], {}, {}, {},
            )

    def test_predicate_quantifier_rejects_oversized_binder(self):
        from examples.evaluate_architect_taskbench import _predicate_formula_value

        with self.assertRaisesRegex(ValueError, "identifier variable"):
            _predicate_formula_value(
                {"forall": {
                    "var": "x" * 129,
                    "formula": {"equals": ["a", "a"]},
                }},
                {}, ["a"], {}, {}, {},
            )

    def test_predicate_entailment_rejects_oversized_domain_label(self):
        from examples.evaluate_architect_taskbench import _predicate_entails

        with self.assertRaisesRegex(ValueError, "unique non-empty strings"):
            _predicate_entails({
                "domain": ["a" * 129],
                "predicates": {},
                "premises": [{"equals": ["a" * 129, "a" * 129]}],
                "conclusion": {"equals": ["a" * 129, "a" * 129]},
            })

    def test_predicate_proof_rejects_oversized_step_ids_and_references(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [atom],
            "conclusion": atom,
        }
        oversized_id = {
            "steps": [{
                "id": "s" * 129, "formula": atom, "rule": "premise",
                "premise_index": 0, "from": [],
            }]
        }
        passed, _ = _verify_predicate_proof(expected, oversized_id)
        self.assertFalse(passed)

        too_many_refs = {
            "steps": [
                {"id": "p", "formula": atom, "rule": "premise",
                 "premise_index": 0, "from": []},
                {"id": "repeat", "formula": atom, "rule": "reiteration",
                 "from": ["p"] * 129},
            ]
        }
        passed, _ = _verify_predicate_proof(expected, too_many_refs)
        self.assertFalse(passed)

    def test_logic_proof_rejects_oversized_step_metadata(self):
        from examples.evaluate_architect_taskbench import _verify_logic_proof

        expected = {"premises": ["p"], "conclusion": "p"}
        for step in (
            {"id": "s" * 129, "formula": "p", "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "p", "formula": "p", "rule": "r" * 65,
             "premise_index": 0, "from": []},
            {"id": "p", "formula": "p", "rule": "reiteration",
             "from": ["x" * 129]},
        ):
            with self.subTest(step=step):
                passed, _ = _verify_logic_proof(expected, {"steps": [step]})
                self.assertFalse(passed)

    def test_logic_proof_accepts_step_id_and_rule_at_limits(self):
        from examples.evaluate_architect_taskbench import _verify_logic_proof

        identifier = "s" * 128
        expected = {"premises": ["p"], "conclusion": "p"}
        proof = {"steps": [{
            "id": identifier,
            "formula": "p",
            "rule": "premise",
            "premise_index": 0,
            "from": [],
        }]}
        passed, reason = _verify_logic_proof(expected, proof)
        self.assertTrue(passed, reason)


class ProofStepSchemaStrictnessTests(unittest.TestCase):
    """Proof rows reject ignored metadata so every accepted field has defined semantics."""

    def test_predicate_proof_rejects_unknown_step_metadata(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [atom],
            "conclusion": atom,
        }
        proof = {"steps": [{
            "id": "p",
            "formula": atom,
            "rule": "premise",
            "premise_index": 0,
            "from": [],
            "unused_payload": ["x" * 100000],
        }]}
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("unsupported metadata fields", reason)

    def test_logic_proof_rejects_unknown_step_metadata(self):
        from examples.evaluate_architect_taskbench import _verify_logic_proof

        proof = {"steps": [{
            "id": "p",
            "formula": "p",
            "rule": "premise",
            "premise_index": 0,
            "from": [],
            "unused_payload": ["x" * 100000],
        }]}
        passed, reason = _verify_logic_proof(
            {"premises": ["p"], "conclusion": "p"}, proof
        )
        self.assertFalse(passed)
        self.assertIn("unsupported metadata fields", reason)

    def test_predicate_and_logic_verifiers_accept_all_defined_metadata_fields(self):
        from examples.evaluate_architect_taskbench import (
            _verify_logic_proof,
            _verify_predicate_proof,
        )

        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        predicate_expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [atom],
            "conclusion": atom,
        }
        predicate_proof = {"steps": [{
            "id": "p", "formula": atom, "rule": "premise",
            "premise_index": 0, "from": [],
        }]}
        passed, reason = _verify_predicate_proof(predicate_expected, predicate_proof)
        self.assertTrue(passed, reason)

        logic_proof = {"steps": [{
            "id": "p", "formula": "p", "rule": "premise",
            "premise_index": 0, "from": [],
        }]}
        passed, reason = _verify_logic_proof(
            {"premises": ["p"], "conclusion": "p"}, logic_proof
        )
        self.assertTrue(passed, reason)


class ProofMetadataSymbolLengthTests(unittest.TestCase):
    """Optional proof metadata strings are bounded as well as core identifiers."""

    def test_predicate_witness_scope_and_relation_metadata_are_bounded(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [atom],
            "conclusion": atom,
        }
        for field in ("scope", "witness", "individual", "variable", "relation",
                      "inverse", "left_relation", "right_relation",
                      "subrelation", "superrelation", "term", "discharge"):
            with self.subTest(field=field):
                step = {
                    "id": "p", "formula": atom, "rule": "premise",
                    "premise_index": 0, "from": [],
                    field: "x" * 129,
                }
                passed, reason = _verify_predicate_proof(expected, {"steps": [step]})
                self.assertFalse(passed)
                self.assertIn("metadata strings over 128 characters", reason)

    def test_logic_scope_and_discharge_metadata_are_bounded(self):
        from examples.evaluate_architect_taskbench import _verify_logic_proof

        expected = {"premises": ["p"], "conclusion": "p"}
        for field in ("scope", "discharge"):
            with self.subTest(field=field):
                step = {
                    "id": "p", "formula": "p", "rule": "premise",
                    "premise_index": 0, "from": [],
                    field: "x" * 129,
                }
                passed, reason = _verify_logic_proof(expected, {"steps": [step]})
                self.assertFalse(passed)
                self.assertIn("metadata strings over 128 characters", reason)


class LogicAndEliminationIndexTests(unittest.TestCase):
    """An optional propositional conjunction index selects one exact operand."""

    @staticmethod
    def _fixture(index):
        expected = {
            "premises": ["p and q"],
            "conclusion": "q",
        }
        proof = {"steps": [
            {"id": "conjunction", "formula": "p and q", "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "selected", "formula": "q", "rule": "and_elim",
             "index": index, "from": ["conjunction"]},
        ]}
        return expected, proof

    def test_and_elim_accepts_the_indexed_conjunct(self):
        expected, proof = self._fixture(1)
        passed, reason = _verify_logic_proof(expected, proof)
        self.assertTrue(passed, reason)

    def test_and_elim_rejects_a_different_index(self):
        expected, proof = self._fixture(0)
        passed, _ = _verify_logic_proof(expected, proof)
        self.assertFalse(passed)

    def test_and_elim_rejects_an_out_of_range_index(self):
        expected, proof = self._fixture(2)
        passed, _ = _verify_logic_proof(expected, proof)
        self.assertFalse(passed)

    def test_and_elim_rejects_a_boolean_index(self):
        expected, proof = self._fixture(True)
        passed, _ = _verify_logic_proof(expected, proof)
        self.assertFalse(passed)


class ProofTraceTopLevelSchemaTests(unittest.TestCase):
    """Proof traces expose only the steps array; ignored top-level payloads are invalid."""

    def test_predicate_verifier_rejects_unknown_top_level_fields(self):
        from examples.evaluate_architect_taskbench import _verify_predicate_proof

        atom = {"atom": {"predicate": "P", "args": ["a"]}}
        expected = {
            "domain": ["a"],
            "predicates": {"P": ["a"]},
            "premises": [atom],
            "conclusion": atom,
        }
        proof = {
            "steps": [{
                "id": "p", "formula": atom, "rule": "premise",
                "premise_index": 0, "from": [],
            }],
            "unused_payload": "x" * 100000,
        }
        passed, reason = _verify_predicate_proof(expected, proof)
        self.assertFalse(passed)
        self.assertIn("unsupported top-level fields", reason)

    def test_logic_verifier_rejects_unknown_top_level_fields(self):
        from examples.evaluate_architect_taskbench import _verify_logic_proof

        proof = {
            "steps": [{
                "id": "p", "formula": "p", "rule": "premise",
                "premise_index": 0, "from": [],
            }],
            "unused_payload": "x" * 100000,
        }
        passed, reason = _verify_logic_proof(
            {"premises": ["p"], "conclusion": "p"}, proof
        )
        self.assertFalse(passed)
        self.assertIn("unsupported top-level fields", reason)
