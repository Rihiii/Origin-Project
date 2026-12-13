"""Validate provenance and machine-checkable metadata for Architect taskbench JSONL.

This checks schema consistency, relation arity declarations, and exact response reuse only. It never approves
semantic quality, factuality, safety, or production readiness.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

TASK_TYPES = {
    "explanation", "comparison", "procedure", "math", "programming",
    "debugging", "structured_output", "counterexample", "predicate_reasoning",
}
VERIFICATION_METHODS = {
    "exact_match", "numeric_tolerance", "numeric_steps", "logic_entailment", "logic_proof", "predicate_entailment", "predicate_proof", "json_value", "python_ast", "code_tests",
    "not_machine_verifiable",
}
REVIEW_STATUSES = {
    "synthetic_draft_requires_human_review",
    "reviewed_by_human",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_relation_operations(spec, relations, relation_arities, prefix):
    inverses = spec.get("relation_inverses", {})
    _require(isinstance(inverses, dict),
             prefix + "relation_inverses must be an object mapping inverse names to source names")
    for inverse, source in inverses.items():
        _require(isinstance(inverse, str) and isinstance(source, str)
                 and inverse in relations and source in relations
                 and relation_arities.get(inverse) == relation_arities.get(source),
                 prefix + "relation_inverses must reference declared relations with matching arities")
        expected = {tuple(reversed(row)) for row in relations[source]}
        _require({tuple(row) for row in relations[inverse]} == expected,
                 prefix + "declared inverse relation does not match the reversed source extension")

    compositions = spec.get("relation_compositions", [])
    _require(isinstance(compositions, list), prefix + "relation_compositions must be a list")
    seen_compositions = set()
    for item in compositions:
        _require(isinstance(item, dict) and set(item) == {"result", "left", "right"}
                 and all(isinstance(item.get(key), str) for key in ("result", "left", "right")),
                 prefix + "each relation composition requires result, left, and right relation names")
        result, left, right = item["result"], item["left"], item["right"]
        _require(all(name in relations for name in (result, left, right)),
                 prefix + "relation composition references an undeclared relation")
        _require(all(relation_arities.get(name) == 2 for name in (result, left, right)),
                 prefix + "relation composition is supported only for explicitly typed binary relations")
        key = (result, left, right)
        _require(key not in seen_compositions, prefix + "duplicate relation composition declaration")
        seen_compositions.add(key)
        expected = {
            (a, c)
            for a, b in (tuple(row) for row in relations[left])
            for middle, c in (tuple(row) for row in relations[right])
            if b == middle
        }
        _require({tuple(row) for row in relations[result]} == expected,
                 prefix + "declared relation composition does not match the finite extensions")

    inclusions = spec.get("relation_inclusions", [])
    _require(isinstance(inclusions, list), prefix + "relation_inclusions must be a list")
    seen_inclusions = set()
    for item in inclusions:
        _require(isinstance(item, dict) and set(item) == {"subrelation", "superrelation"}
                 and all(isinstance(item.get(key), str) for key in ("subrelation", "superrelation")),
                 prefix + "each relation inclusion requires subrelation and superrelation names")
        sub, super_relation = item["subrelation"], item["superrelation"]
        _require(sub in relations and super_relation in relations,
                 prefix + "relation inclusion references an undeclared relation")
        _require(relation_arities.get(sub) == relation_arities.get(super_relation),
                 prefix + "included relations must have matching arities")
        key = (sub, super_relation)
        _require(key not in seen_inclusions, prefix + "duplicate relation inclusion declaration")
        seen_inclusions.add(key)
        _require({tuple(row) for row in relations[sub]}.issubset(
                     {tuple(row) for row in relations[super_relation]}),
                 prefix + "declared subrelation is not contained in its superrelation")


def validate_record(row: object, line_number: int) -> tuple[str, str, bool]:
    prefix = f"line {line_number}: "
    _require(isinstance(row, dict), prefix + "record must be an object")
    metadata = row.get("metadata")
    _require(isinstance(metadata, dict), prefix + "metadata must be an object")
    for key in ("id", "topic_id", "task_type", "review_status"):
        _require(isinstance(metadata.get(key), str) and metadata[key].strip(),
                 prefix + f"metadata.{key} must be a non-empty string")
    _require(metadata["task_type"] in TASK_TYPES,
             prefix + "metadata.task_type is unsupported")
    _require(metadata["review_status"] in REVIEW_STATUSES,
             prefix + "metadata.review_status is unsupported")

    provenance = metadata.get("provenance")
    _require(isinstance(provenance, dict), prefix + "metadata.provenance is required")
    for key in ("source_type", "source_reference", "license", "created_by"):
        _require(isinstance(provenance.get(key), str) and provenance[key].strip(),
                 prefix + f"metadata.provenance.{key} must be non-empty")
    _require(provenance["source_type"] in {"synthetic_original", "public_reference"},
             prefix + "unsupported provenance.source_type")
    if metadata["review_status"] == "reviewed_by_human":
        _require(isinstance(metadata.get("review"), dict),
                 prefix + "human-reviewed records require metadata.review")
        review = metadata["review"]
        _require(bool(review.get("reviewer")) and bool(review.get("reviewed_at")),
                 prefix + "metadata.review requires reviewer and reviewed_at")

    messages = row.get("messages")
    _require(isinstance(messages, list), prefix + "messages must be a list")
    users = [m.get("content") for m in messages
             if isinstance(m, dict) and m.get("role") == "user"]
    assistants = [m.get("content") for m in messages
                  if isinstance(m, dict) and m.get("role") == "assistant"]
    _require(len(users) == 1 and isinstance(users[0], str) and users[0].strip(),
             prefix + "exactly one non-empty user message is required")
    _require(len(assistants) == 1 and isinstance(assistants[0], str)
             and assistants[0].strip(),
             prefix + "exactly one non-empty assistant message is required")

    verification = row.get("verification")
    _require(isinstance(verification, dict), prefix + "verification is required")
    method = verification.get("method")
    _require(method in VERIFICATION_METHODS, prefix + "unsupported verification.method")
    machine_verifiable = method != "not_machine_verifiable"
    if machine_verifiable:
        _require("expected" in verification and verification["expected"] is not None,
                 prefix + "machine-verifiable records require verification.expected")
    if method == "numeric_tolerance":
        tolerance = verification.get("tolerance")
        _require(isinstance(tolerance, (int, float)) and not isinstance(tolerance, bool)
                 and tolerance >= 0,
                 prefix + "numeric_tolerance requires a non-negative numeric tolerance")
    if method == "numeric_steps":
        spec = verification.get("expected")
        _require(isinstance(spec, dict), prefix + "numeric_steps requires expected object")
        steps = spec.get("steps")
        _require(isinstance(steps, list) and len(steps) > 0, prefix + "numeric_steps requires non-empty steps")
        names = set()
        for step in steps:
            _require(isinstance(step, dict) and isinstance(step.get("name"), str) and step["name"].strip(),
                     prefix + "each step requires a name")
            _require(step["name"] not in names, prefix + "step names must be unique")
            names.add(step["name"])
            _require("value" in step, prefix + "each step requires value")
            for key in ("value", "tolerance"):
                if key in step:
                    _require(isinstance(step[key], (int, float)) and not isinstance(step[key], bool)
                             and math.isfinite(step[key]) and (key != "tolerance" or step[key] >= 0),
                             prefix + "step values must be finite and tolerances non-negative")
        _require("final" in spec and isinstance(spec["final"], (int, float))
                 and not isinstance(spec["final"], bool) and math.isfinite(spec["final"]),
                 prefix + "numeric_steps requires finite expected.final")
        if "final_tolerance" in spec:
            _require(isinstance(spec["final_tolerance"], (int, float))
                     and not isinstance(spec["final_tolerance"], bool)
                     and math.isfinite(spec["final_tolerance"]) and spec["final_tolerance"] >= 0,
                     prefix + "final_tolerance must be finite and non-negative")
    if method == "logic_proof":
        spec = verification.get("expected")
        _require(isinstance(spec, dict), prefix + "logic_proof requires expected object")
        premises = spec.get("premises")
        _require(isinstance(premises, list) and len(premises) > 0
                 and all(isinstance(item, str) and item.strip() for item in premises),
                 prefix + "logic_proof requires non-empty string premises")
        _require(isinstance(spec.get("conclusion"), str) and spec["conclusion"].strip(),
                 prefix + "logic_proof requires a conclusion formula")
        for formula in premises + [spec["conclusion"]]:
            try:
                tree = ast.parse(formula, mode="eval")
            except SyntaxError as error:
                raise ValueError(prefix + "invalid proof formula") from error
            def check_proof_formula(node):
                if isinstance(node, ast.Expression):
                    check_proof_formula(node.body)
                elif isinstance(node, ast.Name):
                    return
                elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
                    return
                elif isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
                    for value in node.values:
                        check_proof_formula(value)
                elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                    check_proof_formula(node.operand)
                else:
                    raise ValueError(prefix + "unsupported proof formula syntax")
            check_proof_formula(tree)
        variables = set()
        for formula in premises + [spec["conclusion"]]:
            variables.update(node.id for node in ast.walk(ast.parse(formula, mode="eval"))
                             if isinstance(node, ast.Name))
        _require(len(variables) <= 12, prefix + "logic_proof exceeds the 12-variable limit")
    if method == "logic_entailment":
        spec = verification.get("expected")
        _require(isinstance(spec, dict), prefix + "logic_entailment requires expected object")
        premises = spec.get("premises")
        _require(isinstance(premises, list) and len(premises) > 0
                 and all(isinstance(item, str) and item.strip() for item in premises),
                 prefix + "logic_entailment requires non-empty string premises")
        _require(isinstance(spec.get("conclusion"), str) and spec["conclusion"].strip(),
                 prefix + "logic_entailment requires a conclusion formula")
        for formula in premises + [spec["conclusion"]]:
            try:
                tree = ast.parse(formula, mode="eval")
            except SyntaxError as error:
                raise ValueError(prefix + "invalid propositional formula") from error
            def check(node):
                if isinstance(node, ast.Expression):
                    check(node.body)
                elif isinstance(node, ast.Name):
                    return
                elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
                    return
                elif isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
                    for value in node.values:
                        check(value)
                elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                    check(node.operand)
                else:
                    raise ValueError(prefix + "unsupported propositional formula syntax")
            check(tree)
        variables = set()
        for formula in premises + [spec["conclusion"]]:
            variables.update(node.id for node in ast.walk(ast.parse(formula, mode="eval"))
                             if isinstance(node, ast.Name))
        _require(len(variables) <= 12, prefix + "logic formula exceeds 12-variable limit")
    if method in ("predicate_entailment", "predicate_proof"):
        spec = verification.get("expected")
        _require(isinstance(spec, dict), prefix + "predicate_entailment requires expected object")
        domain = spec.get("domain")
        _require(isinstance(domain, list) and 1 <= len(domain) <= 8
                 and all(isinstance(item, str) and item for item in domain)
                 and len(set(domain)) == len(domain),
                 prefix + "finite domain requires 1-8 unique non-empty individuals")
        predicates = spec.get("predicates")
        relations = spec.get("relations", {})
        _require(isinstance(predicates, dict) and isinstance(relations, dict),
                 prefix + "predicates and relations must be objects")
        for name, members in predicates.items():
            _require(isinstance(name, str) and name.isidentifier()
                     and isinstance(members, list)
                     and all(isinstance(member, str) and member in domain for member in members)
                     and len(set(members)) == len(members),
                     prefix + "invalid unary predicate extension")
        for name, tuples in relations.items():
            _require(isinstance(name, str) and name.isidentifier() and name not in predicates
                     and isinstance(tuples, list) and len(tuples) <= 256,
                     prefix + "invalid or conflicting relation extension")
            normalized = []
            relation_arity = None
            for row in tuples:
                _require(isinstance(row, list) and 2 <= len(row) <= 4
                         and all(isinstance(term, str) and term in domain for term in row)
                         and tuple(row) not in normalized
                         and (relation_arity is None or len(row) == relation_arity),
                         prefix + "relation tuples require one consistent arity (2-4), known individuals, and no duplicates")
                relation_arity = len(row)
                normalized.append(tuple(row))
        relation_arities = spec.get("relation_arities", {})
        _require(isinstance(relation_arities, dict),
                 prefix + "relation_arities must be an object")
        normalized_arities = {}
        for relation_name, arity in relation_arities.items():
            _require(isinstance(relation_name, str) and relation_name in relations
                     and isinstance(arity, int) and not isinstance(arity, bool)
                     and 2 <= arity <= 4,
                     prefix + "relation_arities must map declared relations to integer arities from 2 to 4")
            tuple_arities = {len(row) for row in relations[relation_name]}
            _require(not tuple_arities or tuple_arities == {arity},
                     prefix + "declared relation arity does not match its tuples")
            normalized_arities[relation_name] = arity
        for relation_name, tuples in relations.items():
            tuple_arities = {len(row) for row in tuples}
            if tuple_arities:
                inferred = next(iter(tuple_arities))
                _require(relation_name not in normalized_arities or normalized_arities[relation_name] == inferred,
                         prefix + "declared relation arity does not match its tuples")
                normalized_arities[relation_name] = inferred
        relation_properties = spec.get("relation_properties", {})
        _require(isinstance(relation_properties, dict),
                 prefix + "relation_properties must be an object")
        supported_relation_properties = {"reflexive", "symmetric", "transitive"}
        for relation_name, declared in relation_properties.items():
            _require(isinstance(relation_name, str) and relation_name in relations
                     and isinstance(declared, list) and declared
                     and all(isinstance(item, str) and item in supported_relation_properties for item in declared)
                     and len(set(declared)) == len(declared),
                     prefix + "relation properties require a declared relation and unique supported laws")
            tuples = relations[relation_name]
            _require(normalized_arities.get(relation_name) == 2,
                     prefix + "relation properties are supported only for binary relations with declared or inferred arity")
            _require(all(len(row) == 2 for row in tuples),
                     prefix + "relation properties are supported only for binary relations")
            extension = {tuple(row) for row in tuples}
            if "reflexive" in declared:
                _require(all((item, item) in extension for item in domain),
                         prefix + "declared reflexive relation is not reflexive over the finite domain")
            if "symmetric" in declared:
                _require(all((right, left) in extension for left, right in extension),
                         prefix + "declared symmetric relation is not symmetric")
            if "transitive" in declared:
                _require(all((left, end) in extension
                             for left, middle in extension
                             for start, end in extension if middle == start),
                         prefix + "declared transitive relation is not transitive")
        _validate_relation_operations(spec, relations, normalized_arities, prefix)
        premises = spec.get("premises")
        _require(isinstance(premises, list) and premises, prefix + "predicate_entailment requires premises")
        _require(isinstance(spec.get("conclusion"), dict), prefix + "predicate_entailment requires conclusion")
        node_count = [0]
        def check_formula(formula, bound, depth=0):
            node_count[0] += 1
            _require(depth <= 16 and node_count[0] <= 128,
                     prefix + "predicate formula exceeds complexity limits")
            _require(isinstance(formula, dict) and len(formula) == 1,
                     prefix + "predicate formula node must have exactly one operator")
            op, value = next(iter(formula.items()))
            if op == "atom":
                _require(isinstance(value, dict) and isinstance(value.get("predicate"), str)
                         and value["predicate"].isidentifier(), prefix + "invalid predicate atom")
                args = value.get("args")
                _require(isinstance(args, list) and 1 <= len(args) <= 4
                         and all(isinstance(term, str) and (term in bound or term in domain) for term in args),
                         prefix + "atoms require 1-4 bound variables or domain constants")
                if len(args) == 1:
                    _require(value["predicate"] not in relations,
                             prefix + "relation atoms require at least two arguments")
                else:
                    _require(value["predicate"] not in predicates,
                             prefix + "unary predicate atoms require exactly one argument")
                    _require(value["predicate"] in relations,
                             prefix + "multi-argument atoms must reference a declared relation")
                    _require(normalized_arities.get(value["predicate"]) == len(args),
                             prefix + "relation atom arity does not match its declared or inferred arity")
            elif op in ("equals", "not_equals"):
                _require(isinstance(value, list) and len(value) == 2
                         and all(isinstance(term, str) and (term in bound or term in domain) for term in value),
                         prefix + f"{op} requires exactly two bound variables or domain constants")
            elif op == "false":
                _require(value is True, prefix + "false operator must be true")
            elif op == "not":
                check_formula(value, bound, depth + 1)
            elif op in ("and", "or"):
                _require(isinstance(value, list) and value, prefix + f"{op} requires non-empty formulas")
                for child in value:
                    check_formula(child, bound, depth + 1)
            elif op in ("implies", "iff"):
                _require(isinstance(value, list) and len(value) == 2,
                         prefix + f"{op} requires two formulas")
                for child in value:
                    check_formula(child, bound, depth + 1)
            elif op in ("forall", "exists"):
                _require(isinstance(value, dict) and isinstance(value.get("var"), str)
                         and value["var"].isidentifier(), prefix + f"{op} requires an identifier variable")
                check_formula(value.get("formula"), bound | {value["var"]}, depth + 1)
            else:
                raise ValueError(prefix + "unsupported predicate logic operator")
        for formula in premises + [spec["conclusion"]]:
            check_formula(formula, set())
    if method == "python_ast":
        constraints = verification.get("expected")
        _require(isinstance(constraints, dict), prefix + "python_ast requires an expected constraint object")
        for key in ("required_function_names", "required_names", "forbidden_imports"):
            values = constraints.get(key, [])
            _require(isinstance(values, list) and all(isinstance(item, str) and item for item in values),
                     prefix + f"python_ast {key} must be a list of non-empty strings")
    if method == "code_tests":
        tests = verification.get("tests")
        _require(isinstance(tests, list) and len(tests) > 0,
                 prefix + "code_tests requires a non-empty verification.tests list")
    if method == "json_value":
        _require(isinstance(verification["expected"], (dict, list, str, int, float, bool)),
                 prefix + "json_value expected must be JSON data")

    answer = assistants[0].strip()
    digest = hashlib.sha256(answer.encode("utf-8")).hexdigest()
    return metadata["id"], digest, machine_verifiable


def validate_taskbench(path: str | Path, max_exact_answer_reuse_ratio: float = 0.25) -> dict:
    _require(0 <= max_exact_answer_reuse_ratio <= 1,
             "max_exact_answer_reuse_ratio must be between 0 and 1")
    ids: set[str] = set()
    answer_hashes: list[str] = []
    machine_count = 0
    task_counts: Counter[str] = Counter()
    review_counts: Counter[str] = Counter()
    records = 0

    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"line {line_number}: invalid JSON") from error
            record_id, answer_hash, machine_verifiable = validate_record(row, line_number)
            if record_id in ids:
                raise ValueError(f"line {line_number}: duplicate metadata.id {record_id!r}")
            ids.add(record_id)
            answer_hashes.append(answer_hash)
            machine_count += int(machine_verifiable)
            task_counts[row["metadata"]["task_type"]] += 1
            review_counts[row["metadata"]["review_status"]] += 1
            records += 1

    _require(records > 0, "taskbench must not be empty")
    unique_answers = len(set(answer_hashes))
    reuse_ratio = (records - unique_answers) / records
    return {
        "report_type": "architect_taskbench_structure_audit",
        "classification": "structural_and_provenance_diagnostic_only",
        "records": records,
        "unique_exact_answers": unique_answers,
        "exact_answer_reuse_ratio": round(reuse_ratio, 6),
        "machine_verifiable_records": machine_count,
        "non_machine_verifiable_records": records - machine_count,
        "task_type_counts": dict(sorted(task_counts.items())),
        "review_status_counts": dict(sorted(review_counts.items())),
        "diversity_gate": {
            "maximum_exact_answer_reuse_ratio": max_exact_answer_reuse_ratio,
            "passed": reuse_ratio <= max_exact_answer_reuse_ratio,
            "meaning": "exact-string reuse threshold only; not a quality score",
        },
        "human_review_required": True,
        "automatic_quality_approval": False,
        "production_deployment_allowed": False,
        "limitations": [
            "Exact answer hashes do not detect paraphrases or semantic duplication.",
            "Machine-verifiable metadata does not prove that expected answers are correct.",
            "A passed diversity gate is not evidence of factuality, usefulness, safety, or language quality.",
            "Synthetic records remain drafts and are not human-reviewed by this tool.",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="reports/architect-taskbench-audit.json")
    parser.add_argument("--max-exact-answer-reuse-ratio", type=float, default=0.25)
    args = parser.parse_args(argv)
    report = validate_taskbench(args.input, args.max_exact_answer_reuse_ratio)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["diversity_gate"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
