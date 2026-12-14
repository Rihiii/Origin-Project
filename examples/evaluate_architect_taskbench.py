"""Evaluate candidate outputs against deterministic Architect Taskbench expectations.

No candidate code is executed. The evaluator supports bounded numeric, JSON,
Python-AST contract, propositional logic, finite predicate semantics, and
proof-trace checks. Arbitrary code_tests remain unsupported until a separately
sandboxed runner exists.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path

_MAX_SYMBOL_LENGTH = 128
_PREDICATE_STEP_FIELDS = {
    "id", "formula", "rule", "from", "premise_index", "scope", "witness",
    "discharge", "individual", "variable", "relation", "inverse",
    "left_relation", "right_relation", "subrelation", "superrelation", "term", "index",
}
_LOGIC_STEP_FIELDS = {
    "id", "formula", "rule", "from", "premise_index", "scope", "discharge", "index",
}


def _reject_duplicate_json_keys(pairs):
    """Reject ambiguous JSON objects instead of silently keeping the last value."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line, object_pairs_hook=_reject_duplicate_json_keys))
                except (json.JSONDecodeError, ValueError) as error:
                    raise ValueError(f"{path}:{number}: invalid JSON ({error})") from error
    return rows



def _logic_tree(source: str, _budget=None, _budget_limit=10000):
    """Parse bounded, non-executable propositional logic syntax."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("logic formula must be a non-empty string")
    if len(source) > 65536:
        raise ValueError("logic formula exceeds the 65536-character limit")
    try:
        tree = ast.parse(source, mode="eval")
    except RecursionError as error:
        raise ValueError("logic formula exceeds the parser recursion limit") from error
    names = set()
    if _budget is None:
        _budget = [0]

    def inspect(node, depth=0):
        _budget[0] += 1
        if depth >= 64:
            raise ValueError("logic formula exceeds the 64-level nesting limit")
        if _budget[0] > _budget_limit:
            raise ValueError(f"logic formula exceeds the {_budget_limit}-node budget")
        if isinstance(node, ast.Expression):
            inspect(node.body, depth + 1)
        elif isinstance(node, ast.Name):
            if len(node.id) > _MAX_SYMBOL_LENGTH:
                raise ValueError("logic identifier exceeds the 128-character limit")
            names.add(node.id)
        elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            for value in node.values:
                inspect(value, depth + 1)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            inspect(node.operand, depth + 1)
        else:
            raise ValueError("unsupported logic syntax")

    inspect(tree)
    return tree, names


def _logic_value(node, assignment, _budget=None, _budget_limit=1000000):
    """Evaluate a parsed formula with an optional shared operation budget."""
    if _budget is None:
        _budget = [0]
    _budget[0] += 1
    if _budget[0] > _budget_limit:
        raise ValueError(f"logic evaluation exceeds the {_budget_limit}-node budget")
    if isinstance(node, ast.Expression):
        return _logic_value(node.body, assignment, _budget, _budget_limit)
    if isinstance(node, ast.Name):
        return assignment[node.id]
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _logic_value(node.operand, assignment, _budget, _budget_limit)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        return all(_logic_value(value, assignment, _budget, _budget_limit) for value in node.values)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        return any(_logic_value(value, assignment, _budget, _budget_limit) for value in node.values)
    raise ValueError("unsupported logic syntax")


def _logic_counterexample(spec):
    if not isinstance(spec, dict) or not isinstance(spec.get("premises"), list) or not spec["premises"]:
        raise ValueError("logic_entailment requires non-empty premises")
    if not isinstance(spec.get("conclusion"), str):
        raise ValueError("logic_entailment requires a conclusion formula")
    evaluation_budget = [0]
    parsed = [
        _logic_tree(item, _budget=evaluation_budget, _budget_limit=100000)
        for item in spec["premises"]
    ]
    conclusion, conclusion_names = _logic_tree(
        spec["conclusion"], _budget=evaluation_budget, _budget_limit=100000
    )
    variables = sorted(conclusion_names | set().union(*(names for _, names in parsed)))
    if len(variables) > 12:
        raise ValueError("logic formula exceeds the 12-variable evaluation limit")
    evaluation_budget = [0]
    for mask in range(1 << len(variables)):
        assignment = {name: bool(mask & (1 << index)) for index, name in enumerate(variables)}
        if all(_logic_value(tree, assignment, evaluation_budget) for tree, _ in parsed):
            if not _logic_value(conclusion, assignment, evaluation_budget):
                return assignment
    return None


def _logic_entails(spec):
    return _logic_counterexample(spec) is None


def _predicate_interpretation(raw_predicates, raw_relations, domain, raw_relation_arities=None):
    """Validate backward-compatible unary extensions and bounded n-ary relations."""
    if not isinstance(raw_predicates, dict):
        raise ValueError("predicates must be an object of unary extensions")
    if len(raw_predicates) > 256:
        raise ValueError("predicate interpretation exceeds the 256-predicate limit")
    if raw_relations is None:
        raw_relations = {}
    if not isinstance(raw_relations, dict):
        raise ValueError("relations must be an object of tuple extensions")
    if len(raw_relations) > 128:
        raise ValueError("relation interpretation exceeds the 128-relation limit")
    predicates = {}
    relations = {}
    total_relation_tuples = 0
    for name, members in raw_predicates.items():
        if (not isinstance(name, str) or not name.isidentifier()
                or len(name) > _MAX_SYMBOL_LENGTH or not isinstance(members, list) or len(members) > len(domain)):
            raise ValueError("invalid predicate extension or unary extension exceeds the domain size")
        if any(not isinstance(member, str) or member not in domain for member in members):
            raise ValueError("predicate extension contains an unknown individual")
        if len(set(members)) != len(members):
            raise ValueError("predicate extension contains duplicate individuals")
        predicates[name] = set(members)
    for name, tuples in raw_relations.items():
        if (not isinstance(name, str) or not name.isidentifier() or len(name) > _MAX_SYMBOL_LENGTH
                or name in predicates or not isinstance(tuples, list) or len(tuples) > 256):
            raise ValueError("invalid or conflicting relation extension")
        total_relation_tuples += len(tuples)
        if total_relation_tuples > 8192:
            raise ValueError("relation interpretation exceeds the 8192-tuple aggregate limit")
        normalized = set()
        relation_arity = None
        for row in tuples:
            if (not isinstance(row, list) or not 2 <= len(row) <= 4
                    or any(not isinstance(term, str) or term not in domain for term in row)):
                raise ValueError("relation tuples require 2 to 4 known domain individuals")
            if relation_arity is not None and len(row) != relation_arity:
                raise ValueError("all tuples in one relation must have the same arity")
            relation_arity = len(row)
            key = tuple(row)
            if key in normalized:
                raise ValueError("relation extension contains duplicate tuples")
            normalized.add(key)
        relations[name] = normalized
    if raw_relation_arities is None:
        raw_relation_arities = {}
    if not isinstance(raw_relation_arities, dict):
        raise ValueError("relation_arities must be an object")
    if len(raw_relation_arities) > 128:
        raise ValueError("relation_arities exceeds the 128-relation limit")
    arities = {}
    for name, arity in raw_relation_arities.items():
        if (not isinstance(name, str) or name not in relations
                or isinstance(arity, bool) or not isinstance(arity, int)
                or not 2 <= arity <= 4):
            raise ValueError("relation_arities must map declared relations to integer arities from 2 to 4")
        observed = {len(row) for row in relations[name]}
        if observed and observed != {arity}:
            raise ValueError("declared relation arity does not match its tuples")
        arities[name] = arity
    for name, extension in relations.items():
        observed = {len(row) for row in extension}
        if observed:
            inferred = next(iter(observed))
            if name in arities and arities[name] != inferred:
                raise ValueError("declared relation arity does not match its tuples")
            arities[name] = inferred
    return predicates, relations, arities


def _predicate_relation_properties(raw_properties, relations, relation_arities, domain):
    """Validate explicitly declared binary relation laws against the finite extension."""
    if raw_properties is None:
        raw_properties = {}
    if not isinstance(raw_properties, dict):
        raise ValueError("relation_properties must be an object")
    allowed = {"reflexive", "symmetric", "transitive"}
    properties = {}
    if len(raw_properties) > 128:
        raise ValueError("relation_properties exceeds the 128-relation limit")
    for name, declared in raw_properties.items():
        if (not isinstance(name, str) or name not in relations
                or not isinstance(declared, list) or not declared or len(declared) > len(allowed)
                or any(not isinstance(item, str) or item not in allowed for item in declared)
                or len(set(declared)) != len(declared)):
            raise ValueError("relation properties must name declared relations and unique supported laws")
        extension = relations[name]
        if relation_arities.get(name) != 2:
            raise ValueError("relation properties are supported only for binary relations")
        if "reflexive" in declared and any((item, item) not in extension for item in domain):
            raise ValueError("declared reflexive relation is not reflexive over the finite domain")
        if "symmetric" in declared and any((right, left) not in extension for left, right in extension):
            raise ValueError("declared symmetric relation is not symmetric")
        if "transitive" in declared and any((left, end) not in extension for left, middle in extension for start, end in extension if middle == start):
            raise ValueError("declared transitive relation is not transitive")
        properties[name] = set(declared)
    return properties


def _predicate_relation_operations(raw_inverses, raw_compositions, raw_inclusions, relations, relation_arities):
    """Validate explicit inverse, composition, and subrelation declarations."""
    if raw_inverses is None:
        raw_inverses = {}
    if not isinstance(raw_inverses, dict):
        raise ValueError("relation_inverses must be an object mapping inverse names to source names")
    if len(raw_inverses) > 128:
        raise ValueError("relation_inverses exceeds the 128-declaration limit")
    inverses = {}
    for inverse, source in raw_inverses.items():
        if (not isinstance(inverse, str) or not isinstance(source, str)
                or inverse not in relations or source not in relations
                or relation_arities.get(inverse) != relation_arities.get(source)):
            raise ValueError("relation_inverses must reference declared relations with matching arities")
        expected = {tuple(reversed(row)) for row in relations[source]}
        if relations[inverse] != expected:
            raise ValueError("declared inverse relation does not match the reversed source extension")
        inverses[inverse] = source

    if raw_compositions is None:
        raw_compositions = []
    if not isinstance(raw_compositions, list):
        raise ValueError("relation_compositions must be a list")
    if len(raw_compositions) > 4096:
        raise ValueError("relation_compositions exceeds the 4096-declaration limit")
    compositions = []
    seen_compositions = set()
    composition_work = 0
    for item in raw_compositions:
        if (not isinstance(item, dict) or set(item) != {"result", "left", "right"}
                or any(not isinstance(item.get(key), str) for key in ("result", "left", "right"))):
            raise ValueError("each relation composition requires result, left, and right relation names")
        result, left, right = item["result"], item["left"], item["right"]
        if any(name not in relations for name in (result, left, right)):
            raise ValueError("relation composition references an undeclared relation")
        if any(relation_arities.get(name) != 2 for name in (result, left, right)):
            raise ValueError("relation composition is supported only for explicitly typed binary relations")
        key = (result, left, right)
        if key in seen_compositions:
            raise ValueError("duplicate relation composition declaration")
        seen_compositions.add(key)
        composition_work += len(relations[left]) * len(relations[right])
        if composition_work > 1_000_000:
            raise ValueError("relation composition checks exceed the 1000000-pair work budget")
        expected = {
            (a, c)
            for a, b in relations[left]
            for middle, c in relations[right]
            if b == middle
        }
        if relations[result] != expected:
            raise ValueError("declared relation composition does not match the finite extensions")
        compositions.append(key)

    if raw_inclusions is None:
        raw_inclusions = []
    if not isinstance(raw_inclusions, list):
        raise ValueError("relation_inclusions must be a list")
    if len(raw_inclusions) > 4096:
        raise ValueError("relation_inclusions exceeds the 4096-declaration limit")
    inclusions = []
    seen_inclusions = set()
    inclusion_work = 0
    for item in raw_inclusions:
        if (not isinstance(item, dict) or set(item) != {"subrelation", "superrelation"}
                or any(not isinstance(item.get(key), str) for key in ("subrelation", "superrelation"))):
            raise ValueError("each relation inclusion requires subrelation and superrelation names")
        sub, super_relation = item["subrelation"], item["superrelation"]
        if sub not in relations or super_relation not in relations:
            raise ValueError("relation inclusion references an undeclared relation")
        if relation_arities.get(sub) != relation_arities.get(super_relation):
            raise ValueError("included relations must have matching arities")
        key = (sub, super_relation)
        if key in seen_inclusions:
            raise ValueError("duplicate relation inclusion declaration")
        seen_inclusions.add(key)
        inclusion_work += len(relations[sub])
        if inclusion_work > 1_000_000:
            raise ValueError("relation inclusion checks exceed the 1000000-member work budget")
        if not relations[sub].issubset(relations[super_relation]):
            raise ValueError("declared subrelation is not contained in its superrelation")
        inclusions.append(key)
    return {"inverses": inverses, "compositions": compositions, "inclusions": inclusions}


def _predicate_formula_value(formula, predicates, domain, environment, relations=None,
                            relation_arities=None, _depth=0, _budget=None,
                            _budget_limit=10000):
    """Evaluate a finite predicate formula with depth and work bounds."""
    if _budget is None:
        _budget = [0]
    _budget[0] += 1
    if _budget[0] > _budget_limit:
        raise ValueError(
            f"predicate formula evaluation exceeds the {_budget_limit}-node budget"
        )
    if _depth >= 64:
        raise ValueError("predicate formula exceeds the 64-level nesting limit")
    if relations is None:
        relations = {}
    if relation_arities is None:
        relation_arities = {}
    if not isinstance(formula, dict) or len(formula) != 1:
        raise ValueError("predicate formula nodes must contain exactly one operator")
    operator, value = next(iter(formula.items()))
    if operator == "atom":
        if (not isinstance(value, dict) or set(value) != {"predicate", "args"}
                or not isinstance(value.get("predicate"), str)
                or len(value.get("predicate", "")) > _MAX_SYMBOL_LENGTH):
            raise ValueError("atom requires exactly a bounded predicate name and args fields")
        predicate = value["predicate"]
        if not predicate.isidentifier():
            raise ValueError("invalid predicate name")
        args = value.get("args")
        if (not isinstance(args, list) or not 1 <= len(args) <= 4
                or any(not isinstance(term, str) or len(term) > _MAX_SYMBOL_LENGTH for term in args)):
            raise ValueError("predicate atoms require 1 to 4 bounded string terms")
        individuals = tuple(environment.get(term, term) for term in args)
        if any(individual not in domain for individual in individuals):
            raise ValueError("predicate term is outside the finite domain")
        if len(individuals) == 1:
            if predicate in relations:
                raise ValueError("relation predicate requires at least two arguments")
            return individuals[0] in predicates.get(predicate, set())
        if predicate in predicates:
            raise ValueError("unary predicate requires exactly one argument")
        if predicate not in relations:
            return False
        declared_arity = relation_arities.get(predicate)
        if declared_arity is None:
            raise ValueError("empty relation requires an explicit relation_arities entry before use")
        if len(individuals) != declared_arity:
            raise ValueError("relation atom arity does not match its declared extension")
        return individuals in relations[predicate]
    if operator in ("equals", "not_equals"):
        if (not isinstance(value, list) or len(value) != 2
                or any(not isinstance(term, str) or len(term) > _MAX_SYMBOL_LENGTH for term in value)):
            raise ValueError(f"{operator} requires exactly two bounded string terms")
        terms = [environment.get(term, term) for term in value]
        if any(term not in domain for term in terms):
            raise ValueError("equality term is outside the finite domain")
        equal = terms[0] == terms[1]
        return equal if operator == "equals" else not equal
    if operator == "false":
        if value is not True:
            raise ValueError("false operator must be true")
        return False
    if operator == "not":
        return not _predicate_formula_value(value, predicates, domain, environment, relations, relation_arities, _depth + 1, _budget, _budget_limit)
    if operator in ("and", "or"):
        if not isinstance(value, list) or not value:
            raise ValueError(f"{operator} requires a non-empty formula list")
        results = [_predicate_formula_value(item, predicates, domain, environment, relations, relation_arities, _depth + 1, _budget, _budget_limit) for item in value]
        return all(results) if operator == "and" else any(results)
    if operator in ("implies", "iff"):
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"{operator} requires exactly two formulas")
        left = _predicate_formula_value(value[0], predicates, domain, environment, relations, relation_arities, _depth + 1, _budget, _budget_limit)
        right = _predicate_formula_value(value[1], predicates, domain, environment, relations, relation_arities, _depth + 1, _budget, _budget_limit)
        return ((not left) or right) if operator == "implies" else left == right
    if operator in ("forall", "exists"):
        if (not isinstance(value, dict) or set(value) != {"var", "formula"}
                or not isinstance(value.get("var"), str) or not value["var"].isidentifier()
                or len(value["var"]) > _MAX_SYMBOL_LENGTH):
            raise ValueError(f"{operator} requires exactly var and formula fields with an identifier variable")
        variable = value["var"]
        body = value.get("formula")
        results = []
        for individual in domain:
            nested = dict(environment)
            nested[variable] = individual
            results.append(_predicate_formula_value(body, predicates, domain, nested, relations, relation_arities, _depth + 1, _budget, _budget_limit))
        return all(results) if operator == "forall" else any(results)
    raise ValueError("unsupported predicate logic operator")


def _predicate_entails(spec):
    if not isinstance(spec, dict):
        raise ValueError("predicate_entailment requires an object")
    domain = spec.get("domain")
    if not isinstance(domain, list) or not domain or len(domain) > 8:
        raise ValueError("finite domain must contain between 1 and 8 individuals")
    if any(not isinstance(item, str) or not item or len(item) > _MAX_SYMBOL_LENGTH for item in domain) or len(set(domain)) != len(domain):
        raise ValueError("domain individuals must be unique non-empty strings")
    predicates, relations, relation_arities = _predicate_interpretation(
        spec.get("predicates"), spec.get("relations", {}), domain, spec.get("relation_arities", {})
    )
    _predicate_relation_properties(spec.get("relation_properties", {}), relations, relation_arities, domain)
    _predicate_relation_operations(
        spec.get("relation_inverses", {}),
        spec.get("relation_compositions", []),
        spec.get("relation_inclusions", []),
        relations, relation_arities
    )
    premises = spec.get("premises")
    if not isinstance(premises, list) or not premises:
        raise ValueError("predicate_entailment requires non-empty premises")
    conclusion = spec.get("conclusion")
    if not isinstance(conclusion, dict):
        raise ValueError("predicate_entailment requires a formula conclusion")
    # Validate every premise and the conclusion before applying vacuous-truth
    # semantics. Share a bounded work budget across the entire entailment input.
    evaluation_budget = [0]
    premise_values = [
        _predicate_formula_value(
            item, predicates, domain, {}, relations, relation_arities,
            _budget=evaluation_budget, _budget_limit=100000
        )
        for item in premises
    ]
    conclusion_value = _predicate_formula_value(
        conclusion, predicates, domain, {}, relations, relation_arities,
        _budget=evaluation_budget, _budget_limit=100000
    )
    return not all(premise_values) or conclusion_value


def _predicate_all_names(formula):
    """Collect every string token so generated alpha names cannot collide."""
    names = set()
    def visit(value):
        if isinstance(value, str):
            names.add(value)
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(key)
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
    visit(formula)
    return names


def _predicate_fresh_variable(formula, reserved=()):
    """Choose a deterministic identifier absent from the formula and outer scopes."""
    used = _predicate_all_names(formula) | set(reserved)
    index = 0
    while f"_origin_alpha_{index}" in used:
        index += 1
    return f"_origin_alpha_{index}"


def _predicate_rename_bound_variable(formula, old_name, new_name):
    """Rename occurrences bound by one quantifier, stopping at shadowing binders."""
    if not isinstance(formula, dict) or len(formula) != 1:
        raise ValueError("invalid formula during alpha-renaming")
    operator, value = next(iter(formula.items()))
    if operator == "atom":
        if (not isinstance(value, dict) or set(value) != {"predicate", "args"}
                or not isinstance(value.get("predicate"), str)
                or not value["predicate"].isidentifier()
                or not isinstance(value.get("args"), list)
                or not 1 <= len(value["args"]) <= 4
                or any(not isinstance(term, str) for term in value["args"])):
            raise ValueError("invalid atom during alpha-renaming")
        return {"atom": {**value, "args": [
            new_name if term == old_name else term for term in value["args"]
        ]}}
    if operator in ("equals", "not_equals"):
        if (not isinstance(value, list) or len(value) != 2
                or any(not isinstance(term, str) for term in value)):
            raise ValueError("invalid equality during alpha-renaming")
        return {operator: [new_name if term == old_name else term for term in value]}
    if operator == "false":
        if value is not True:
            raise ValueError("invalid false node during alpha-renaming")
        return {"false": True}
    if operator == "not":
        return {"not": _predicate_rename_bound_variable(value, old_name, new_name)}
    if operator in ("and", "or", "implies", "iff"):
        if (not isinstance(value, list)
                or (operator in ("and", "or") and not value)
                or (operator in ("implies", "iff") and len(value) != 2)):
            raise ValueError("invalid connective shape during alpha-renaming")
        return {operator: [
            _predicate_rename_bound_variable(item, old_name, new_name) for item in value
        ]}
    if operator in ("forall", "exists"):
        if (not isinstance(value, dict) or set(value) != {"var", "formula"}
                or not isinstance(value.get("var"), str)
                or not value["var"].isidentifier()):
            raise ValueError("invalid quantifier during alpha-renaming")
        if value["var"] == old_name:
            return formula
        return {operator: {
            "var": value["var"],
            "formula": _predicate_rename_bound_variable(
                value["formula"], old_name, new_name
            ),
        }}
    raise ValueError("unsupported formula during alpha-renaming")


def _predicate_equality_rewrite_matches(source, target, old_term, new_term, bound_pairs=()):
    """Check one-step equality substitution at any subset of free occurrences.

    Bound variables are paired by binder depth, so alpha-renaming and shadowing
    do not turn a bound occurrence into a replaceable free individual.
    """
    if not isinstance(source, dict) or len(source) != 1:
        return False
    if not isinstance(target, dict) or len(target) != 1:
        return False
    source_op, source_value = next(iter(source.items()))
    target_op, target_value = next(iter(target.items()))
    if source_op != target_op:
        return False

    def terms_match(left, right):
        if not isinstance(left, str) or not isinstance(right, str):
            return False
        for index in range(len(bound_pairs) - 1, -1, -1):
            source_binder, target_binder = bound_pairs[index]
            if left == source_binder:
                # The target name must resolve to this exact binder depth;
                # a same-named inner binder would shadow the intended binder.
                return (
                    right == target_binder
                    and all(
                        inner_target != target_binder
                        for _, inner_target in bound_pairs[index + 1:]
                    )
                )
        # A free source term must remain free in the target. Otherwise a
        # selected replacement could be captured by a renamed target binder.
        if any(right == target_binder for _, target_binder in bound_pairs):
            return False
        return right == left or (left == old_term and right == new_term)

    if source_op == "atom":
        if (not isinstance(source_value, dict) or set(source_value) != {"predicate", "args"}
                or not isinstance(target_value, dict) or set(target_value) != {"predicate", "args"}
                or source_value.get("predicate") != target_value.get("predicate")
                or not isinstance(source_value.get("args"), list)
                or not isinstance(target_value.get("args"), list)
                or len(source_value["args"]) != len(target_value["args"])):
            return False
        return all(terms_match(left, right)
                   for left, right in zip(source_value["args"], target_value["args"]))
    if source_op in ("equals", "not_equals"):
        return (isinstance(source_value, list) and isinstance(target_value, list)
                and len(source_value) == len(target_value) == 2
                and all(terms_match(left, right)
                        for left, right in zip(source_value, target_value)))
    if source_op == "false":
        return source_value is True and target_value is True
    if source_op == "not":
        return _predicate_equality_rewrite_matches(
            source_value, target_value, old_term, new_term, bound_pairs
        )
    if source_op in ("and", "or", "implies", "iff"):
        if not isinstance(source_value, list) or not isinstance(target_value, list):
            return False
        if source_op in ("and", "or"):
            if not source_value or not target_value:
                return False
        elif len(source_value) != 2 or len(target_value) != 2:
            return False
        return (len(source_value) == len(target_value)
                and all(_predicate_equality_rewrite_matches(
                    left, right, old_term, new_term, bound_pairs
                ) for left, right in zip(source_value, target_value)))
    if source_op in ("forall", "exists"):
        if (not isinstance(source_value, dict) or not isinstance(target_value, dict)
                or not isinstance(source_value.get("var"), str)
                or not isinstance(target_value.get("var"), str)
                or set(source_value) != {"var", "formula"}
                or set(target_value) != {"var", "formula"}):
            return False
        return _predicate_equality_rewrite_matches(
            source_value["formula"], target_value["formula"], old_term, new_term,
            bound_pairs + ((source_value["var"], target_value["var"]),),
        )
    return False


def _predicate_replace_term(formula, old_term, new_term, bound=None):
    """Capture-avoiding replacement; alpha-renames conflicting binders."""
    if bound is None:
        bound = set()
    if not isinstance(formula, dict) or len(formula) != 1:
        raise ValueError("invalid formula during equality substitution")
    operator, value = next(iter(formula.items()))
    if operator == "atom":
        if (not isinstance(value, dict) or set(value) != {"predicate", "args"}
                or not isinstance(value.get("predicate"), str)
                or not isinstance(value.get("args"), list)
                or not 1 <= len(value["args"]) <= 4
                or any(not isinstance(term, str) for term in value["args"])):
            raise ValueError("invalid atom during equality substitution")
        replaced = dict(value)
        replaced["args"] = [
            new_term if term == old_term and term not in bound else term
            for term in value["args"]
        ]
        return {"atom": replaced}
    if operator in ("equals", "not_equals"):
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError("equality formula requires two terms")
        return {operator: [
            new_term if term == old_term and term not in bound else term
            for term in value
        ]}
    if operator == "false":
        return {"false": value}
    if operator == "not":
        return {"not": _predicate_replace_term(value, old_term, new_term, bound)}
    if operator in ("and", "or", "implies", "iff"):
        if (not isinstance(value, list)
                or (operator in ("and", "or") and not value)
                or (operator in ("implies", "iff") and len(value) != 2)):
            raise ValueError("invalid connective shape during equality substitution")
        return {operator: [
            _predicate_replace_term(item, old_term, new_term, bound)
            for item in value
        ]}
    if operator in ("forall", "exists"):
        if (not isinstance(value, dict) or set(value) != {"var", "formula"}
                or not isinstance(value.get("var"), str)
                or not value["var"].isidentifier()):
            raise ValueError("invalid quantifier during equality substitution")
        variable = value["var"]
        if variable == old_term:
            return formula
        body = value.get("formula")
        if variable == new_term:
            fresh = _predicate_fresh_variable(formula, bound)
            body = _predicate_rename_bound_variable(body, variable, fresh)
            variable = fresh
        return {operator: {
            **value,
            "var": variable,
            "formula": _predicate_replace_term(body, old_term, new_term, bound | {variable}),
        }}
    raise ValueError("unsupported formula during equality substitution")


def _predicate_substitute(formula, variable, individual, bound=None):
    """Substitute a quantified variable, alpha-renaming conflicting binders."""
    if bound is None:
        bound = set()
    if not isinstance(formula, dict) or len(formula) != 1:
        raise ValueError("predicate proof formula nodes must contain exactly one operator")
    operator, value = next(iter(formula.items()))
    if operator == "atom":
        if (not isinstance(value, dict) or set(value) != {"predicate", "args"}
                or not isinstance(value.get("predicate"), str)
                or not value["predicate"].isidentifier()
                or not isinstance(value.get("args"), list)
                or not 1 <= len(value["args"]) <= 4
                or any(not isinstance(item, str) for item in value["args"])):
            raise ValueError("atom requires exactly a valid predicate and 1 to 4 string terms")
        args = value["args"]
        return {"atom": {**value, "args": [individual if item == variable else item for item in args]}}
    if operator in ("equals", "not_equals"):
        if (not isinstance(value, list) or len(value) != 2
                or any(not isinstance(item, str) for item in value)):
            raise ValueError("equality formula requires two string terms")
        return {operator: [individual if item == variable else item for item in value]}
    if operator == "false":
        if value is not True:
            raise ValueError("false operator must be true")
        return {"false": True}
    if operator == "not":
        return {"not": _predicate_substitute(value, variable, individual, bound)}
    if operator in ("and", "or"):
        if not isinstance(value, list) or not value:
            raise ValueError(f"{operator} must contain a non-empty formula list")
        return {operator: [_predicate_substitute(item, variable, individual, bound) for item in value]}
    if operator in ("implies", "iff"):
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"{operator} must contain two formulas")
        return {operator: [_predicate_substitute(item, variable, individual, bound) for item in value]}
    if operator in ("forall", "exists"):
        if (not isinstance(value, dict) or set(value) != {"var", "formula"}
                or not isinstance(value.get("var"), str)
                or not value["var"].isidentifier()):
            raise ValueError(f"{operator} requires exactly a valid var and formula")
        binder = value["var"]
        if binder == variable:
            return formula
        body = value.get("formula")
        if binder == individual:
            fresh = _predicate_fresh_variable(formula, bound)
            body = _predicate_rename_bound_variable(body, binder, fresh)
            binder = fresh
        return {operator: {
            **value,
            "var": binder,
            "formula": _predicate_substitute(body, variable, individual, bound | {binder}),
        }}
    raise ValueError("unsupported predicate proof operator")



def _predicate_generalize(formula, individual, variable, bound=None):
    """Replace a free eigen-individual; alpha-rename conflicting binders."""
    if bound is None:
        bound = set()
    if not isinstance(formula, dict) or len(formula) != 1:
        raise ValueError("predicate proof formula nodes must contain exactly one operator")
    operator, value = next(iter(formula.items()))
    if operator == "atom":
        if (not isinstance(value, dict) or set(value) != {"predicate", "args"}
                or not isinstance(value.get("predicate"), str)
                or not value["predicate"].isidentifier()
                or not isinstance(value.get("args"), list)
                or not 1 <= len(value["args"]) <= 4
                or any(not isinstance(term, str) for term in value["args"])):
            raise ValueError("invalid predicate atom")
        return {"atom": {**value, "args": [
            variable if term == individual else term for term in value["args"]
        ]}}
    if operator in ("equals", "not_equals"):
        if (not isinstance(value, list) or len(value) != 2
                or any(not isinstance(term, str) for term in value)):
            raise ValueError("equality formula requires two string terms")
        return {operator: [variable if term == individual else term for term in value]}
    if operator == "false":
        if value is not True:
            raise ValueError("false operator must be true")
        return {"false": True}
    if operator == "not":
        return {"not": _predicate_generalize(value, individual, variable, bound)}
    if operator in ("and", "or"):
        if not isinstance(value, list) or not value:
            raise ValueError(f"{operator} must contain a non-empty formula list")
        return {operator: [_predicate_generalize(item, individual, variable, bound) for item in value]}
    if operator in ("implies", "iff"):
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"{operator} must contain two formulas")
        return {operator: [
            _predicate_generalize(item, individual, variable, bound) for item in value
        ]}
    if operator in ("forall", "exists"):
        if (not isinstance(value, dict) or set(value) != {"var", "formula"}
                or not isinstance(value.get("var"), str)
                or not value["var"].isidentifier()):
            raise ValueError(f"{operator} requires exactly a valid var and formula")
        binder = value["var"]
        body = value["formula"]
        if binder in (variable, individual):
            fresh = _predicate_fresh_variable(formula, bound)
            body = _predicate_rename_bound_variable(body, binder, fresh)
            binder = fresh
        return {operator: {
            **value,
            "var": binder,
            "formula": _predicate_generalize(body, individual, variable, bound | {binder}),
        }}
    raise ValueError("unsupported predicate proof operator")


def _predicate_term_occurs(formula, term, bound_variables=frozenset()):
    """Detect free occurrences, rejecting malformed syntax instead of hiding it."""
    if not isinstance(term, str):
        raise ValueError("term occurrence checks require a string individual")
    if not isinstance(formula, dict) or len(formula) != 1:
        raise ValueError("term occurrence checks require one formula operator")
    operator, value = next(iter(formula.items()))
    if operator == "atom":
        if (not isinstance(value, dict) or set(value) != {"predicate", "args"}
                or not isinstance(value.get("predicate"), str)
                or not value["predicate"].isidentifier()
                or not isinstance(value.get("args"), list)
                or not 1 <= len(value["args"]) <= 4
                or any(not isinstance(item, str) for item in value["args"])):
            raise ValueError("invalid atom during free-term occurrence check")
        return term not in bound_variables and term in value["args"]
    if operator in ("equals", "not_equals"):
        if (not isinstance(value, list) or len(value) != 2
                or any(not isinstance(item, str) for item in value)):
            raise ValueError("invalid equality during free-term occurrence check")
        return term not in bound_variables and term in value
    if operator == "false":
        if value is not True:
            raise ValueError("invalid false node during free-term occurrence check")
        return False
    if operator == "not":
        return _predicate_term_occurs(value, term, bound_variables)
    if operator in ("and", "or"):
        if not isinstance(value, list) or not value:
            raise ValueError(f"{operator} requires a non-empty formula list")
        return any(
            _predicate_term_occurs(item, term, bound_variables) for item in value
        )
    if operator in ("implies", "iff"):
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"{operator} requires exactly two formulas")
        return any(
            _predicate_term_occurs(item, term, bound_variables) for item in value
        )
    if operator in ("forall", "exists"):
        if (not isinstance(value, dict) or set(value) != {"var", "formula"}
                or not isinstance(value.get("var"), str)
                or not value["var"].isidentifier()):
            raise ValueError(f"{operator} requires exactly a valid var and formula")
        nested_bound = bound_variables | {value["var"]}
        return _predicate_term_occurs(value["formula"], term, nested_bound)
    raise ValueError(f"unsupported formula operator during free-term occurrence check: {operator!r}")


def _predicate_formula_key(formula):
    """Return a structural key modulo alpha-renaming of bound variables.

    Free individual names remain literal. Bound variables are represented by
    their distance to the nearest matching quantifier, so shadowing is handled
    without conflating distinct binding levels. Malformed formula trees are
    rejected rather than being compared as opaque values.
    """
    def normalize(node, binders):
        if not isinstance(node, dict) or len(node) != 1:
            raise ValueError("predicate formula nodes must contain exactly one operator")
        operator, value = next(iter(node.items()))

        def term_key(term):
            if not isinstance(term, str):
                raise ValueError("formula terms must be strings")
            for distance, binder in enumerate(reversed(binders)):
                if term == binder:
                    return {"bound": distance}
            return {"free": term}

        if operator == "atom":
            if (not isinstance(value, dict) or set(value) != {"predicate", "args"}
                    or not isinstance(value.get("predicate"), str)
                    or not value["predicate"].isidentifier()):
                raise ValueError("atom requires exactly a valid predicate and args")
            args = value["args"]
            if not isinstance(args, list) or not args:
                raise ValueError("predicate atoms require a non-empty term list")
            if any(not isinstance(term, str) for term in args):
                raise ValueError("predicate atom terms must be strings")
            return {"atom": {
                "predicate": value["predicate"],
                "args": [term_key(term) for term in args],
            }}
        if operator in ("equals", "not_equals"):
            if (not isinstance(value, list) or len(value) != 2
                    or any(not isinstance(term, str) for term in value)):
                raise ValueError(f"{operator} requires exactly two string terms")
            return {operator: [term_key(term) for term in value]}
        if operator == "false":
            if value is not True:
                raise ValueError("false operator must be true")
            return {"false": True}
        if operator == "not":
            return {"not": normalize(value, binders)}
        if operator in ("and", "or"):
            if not isinstance(value, list) or not value:
                raise ValueError(f"{operator} requires a non-empty formula list")
            return {operator: [normalize(item, binders) for item in value]}
        if operator in ("implies", "iff"):
            if not isinstance(value, list) or len(value) != 2:
                raise ValueError(f"{operator} requires exactly two formulas")
            return {operator: [normalize(item, binders) for item in value]}
        if operator in ("forall", "exists"):
            if (not isinstance(value, dict) or set(value) != {"var", "formula"}
                    or not isinstance(value.get("var"), str)
                    or not value["var"].isidentifier()):
                raise ValueError(
                    f"{operator} requires exactly var and formula fields with an identifier variable"
                )
            return {operator: normalize(value["formula"], binders + [value["var"]])}
        raise ValueError("unsupported predicate logic operator")

    return json.dumps(normalize(formula, []), ensure_ascii=False,
                      sort_keys=True, separators=(",", ":"))

def _verify_predicate_proof(expected, observed):
    """Verify a bounded predicate proof with explicit existential witness scopes."""
    if not isinstance(expected, dict) or not isinstance(expected.get("premises"), list) or not expected["premises"]:
        return False, "predicate proof requires non-empty premises"
    if not isinstance(expected.get("conclusion"), dict):
        return False, "predicate proof requires a formula conclusion"
    domain = expected.get("domain")
    if not isinstance(domain, list) or not domain or len(domain) > 8:
        return False, "predicate proof requires a finite domain of 1 to 8 individuals"
    if (any(not isinstance(item, str) or not item or len(item) > _MAX_SYMBOL_LENGTH for item in domain)
            or len(set(domain)) != len(domain)):
        return False, "predicate proof domain must contain unique non-empty strings of at most 128 characters"
    # A shared budget bounds the complete trace, not only each individual formula.
    proof_formula_budget = [0]
    try:
        predicates, relations, relation_arities = _predicate_interpretation(
            expected.get("predicates"), expected.get("relations", {}), domain,
            expected.get("relation_arities", {})
        )
        relation_properties = _predicate_relation_properties(
            expected.get("relation_properties", {}), relations, relation_arities, domain
        )
        relation_operations = _predicate_relation_operations(
            expected.get("relation_inverses", {}),
            expected.get("relation_compositions", []),
            expected.get("relation_inclusions", []),
            relations, relation_arities
        )
        for formula in [*expected["premises"], expected["conclusion"]]:
            _predicate_formula_value(
                formula, predicates, domain, {}, relations, relation_arities,
                _budget=proof_formula_budget, _budget_limit=100000
            )
    except (ValueError, TypeError, KeyError) as error:
        return False, f"invalid predicate proof formula: {error}"
    if not isinstance(observed, dict) or not isinstance(observed.get("steps"), list) or not observed["steps"]:
        return False, "candidate must provide a non-empty steps array"
    if set(observed) != {"steps"}:
        return False, "candidate proof contains unsupported top-level fields"
    if len(observed["steps"]) > 128:
        return False, "predicate proof exceeds the 128-step limit"

    known = {}
    active_scopes = []
    scope_assumptions = {}
    closed_scopes = set()
    used_witnesses = set()

    def visible(entry):
        path = entry["scope_path"]
        return len(path) <= len(active_scopes) and active_scopes[:len(path)] == list(path)

    def witness_occurs_in(formula, witness):
        return _predicate_term_occurs(formula, witness)

    for position, step in enumerate(observed["steps"]):
        if not isinstance(step, dict):
            return False, f"step {position} must be an object"
        if set(step) - _PREDICATE_STEP_FIELDS:
            return False, f"step {position} contains unsupported metadata fields"
        if any(
            isinstance(value, str) and len(value) > _MAX_SYMBOL_LENGTH
            for key, value in step.items()
            if key not in {"id", "formula", "from", "rule"}
        ):
            return False, f"step {position} contains metadata strings over 128 characters"
        if (not isinstance(step.get("id"), str)
                or not step["id"].strip() or len(step["id"]) > _MAX_SYMBOL_LENGTH):
            return False, f"step {position} requires a non-empty id"
        step_id = step["id"]
        if step_id in known:
            return False, "duplicate predicate proof step id"
        rule = step.get("rule")
        if not isinstance(rule, str) or not rule.strip() or len(rule) > 64:
            return False, f"step {step_id} requires a non-empty string rule"
        formula = step.get("formula")
        current_domain = list(domain) + [
            scope_assumptions[scope_id]["witness"]
            for scope_id in active_scopes
            if scope_id in scope_assumptions
        ]
        pending_witness = step.get("witness") if step.get("rule") == "exists_assumption" else None
        if isinstance(pending_witness, str) and pending_witness not in current_domain:
            current_domain.append(pending_witness)
        try:
            _predicate_formula_value(
                formula, predicates, current_domain, {}, relations, relation_arities,
                _budget=proof_formula_budget, _budget_limit=100000
            )
        except (ValueError, TypeError, KeyError) as error:
            return False, f"invalid formula in step {step_id}: {error}"
        refs = step.get("from")
        if (not isinstance(refs, list) or len(refs) > 128
                or any(not isinstance(ref, str) or len(ref) > _MAX_SYMBOL_LENGTH for ref in refs)):
            return False, f"step {step_id} requires a from list"
        if len(set(refs)) != len(refs) or any(ref not in known for ref in refs):
            return False, f"step {step_id} references duplicate or unavailable earlier steps"
        if any(not visible(known[ref]) for ref in refs):
            return False, f"step {step_id} references a line outside the active assumption scopes"
        sources = [known[ref]["formula"] for ref in refs]
        valid = False
        closes_scope = None
        opens_scope = None

        if rule in {"reiteration", "copy"} and len(refs) == 1:
            valid = _predicate_formula_key(formula) == _predicate_formula_key(sources[0])
        elif rule == "premise":
            index = step.get("premise_index")
            valid = (not refs and isinstance(index, int) and not isinstance(index, bool)
                     and 0 <= index < len(expected["premises"])
                     and _predicate_formula_key(formula) == _predicate_formula_key(expected["premises"][index]))
        elif rule == "exists_assumption" and len(refs) == 1:
            source = sources[0]
            scope_id = step.get("scope")
            witness = step.get("witness")
            if (len(active_scopes) < 8 and isinstance(scope_id, str) and scope_id.strip()
                    and scope_id not in scope_assumptions and scope_id not in closed_scopes
                    and isinstance(witness, str) and witness.isidentifier()
                    and witness not in domain and witness not in used_witnesses
                    and not any(witness_occurs_in(premise, witness) for premise in expected["premises"])
                    and not any(
                        witness_occurs_in(scope_assumptions[scope_id]["formula"], witness)
                        for scope_id in active_scopes
                        if scope_id in scope_assumptions
                    )
                    and not witness_occurs_in(expected["conclusion"], witness)
                    and isinstance(source, dict) and len(source) == 1 and "exists" in source):
                quantifier = source["exists"]
                if isinstance(quantifier, dict) and isinstance(quantifier.get("var"), str):
                    try:
                        instantiated = _predicate_substitute(quantifier.get("formula"), quantifier["var"], witness)
                        valid = _predicate_formula_key(instantiated) == _predicate_formula_key(formula)
                    except ValueError:
                        valid = False
                    if valid:
                        opens_scope = (scope_id, witness, refs[0], formula)
        elif rule == "exists_elim" and len(refs) == 2:
            scope_id = step.get("discharge")
            scope_id_active = active_scopes[-1] if active_scopes else None
            assumption = scope_assumptions.get(scope_id) if isinstance(scope_id, str) else None
            if (scope_id_active is not None and scope_id == scope_id_active
                    and assumption is not None and assumption["step_id"] in known):
                # The existential premise and the witness branch may be cited
                # in either order; their roles are established by scope metadata.
                for existential_ref, branch_ref in (refs, refs[::-1]):
                    branch = known[branch_ref]
                    if (assumption["existential_ref"] == existential_ref
                            and _predicate_formula_key(sources[refs.index(existential_ref)]) ==
                                _predicate_formula_key(known[existential_ref]["formula"])
                            and _predicate_formula_key(sources[refs.index(branch_ref)]) ==
                                _predicate_formula_key(formula)
                            and branch["scope_path"] == tuple(active_scopes)
                            and not witness_occurs_in(formula, assumption["witness"])
                            and not any(witness_occurs_in(premise, assumption["witness"])
                                        for premise in expected["premises"])
                            and not any(
                                witness_occurs_in(scope_assumptions[outer_scope]["formula"], assumption["witness"])
                                for outer_scope in active_scopes[:-1]
                                if outer_scope in scope_assumptions
                            )):
                        closes_scope = scope_id
                        valid = True
                        break
        elif rule == "assumption" and not refs:
            scope_id = step.get("scope")
            if (len(active_scopes) < 8 and isinstance(scope_id, str) and scope_id.strip()
                    and scope_id not in scope_assumptions and scope_id not in closed_scopes
                    and isinstance(formula, dict)):
                opens_scope = (scope_id, None, None, formula)
                valid = True
        elif rule == "implication_intro" and len(refs) == 2:
            # The discharge metadata identifies the assumption, so proof
            # reference order does not determine semantic roles.
            scope_id = step.get("discharge")
            assumption = scope_assumptions.get(scope_id) if isinstance(scope_id, str) else None
            if (active_scopes and scope_id == active_scopes[-1]
                    and assumption is not None and assumption["kind"] == "assumption"
                    and assumption["step_id"] in refs):
                branch_ref = refs[1] if refs[0] == assumption["step_id"] else refs[0]
                branch = known[branch_ref]
                branch_formula = known[branch_ref]["formula"]
                if (branch["scope_path"] == tuple(active_scopes)
                        and isinstance(formula, dict) and len(formula) == 1 and "implies" in formula
                        and isinstance(formula["implies"], list) and len(formula["implies"]) == 2
                        and _predicate_formula_key(formula["implies"][0]) == _predicate_formula_key(assumption["formula"])
                        and _predicate_formula_key(formula["implies"][1]) == _predicate_formula_key(branch_formula)):
                    closes_scope = scope_id
                    valid = True
        elif rule in {"contradiction", "not_elim"} and len(refs) == 2:
            # not_elim is the explicit natural-deduction name for deriving
            # falsity from A and ¬A; keep contradiction as a backwards-compatible alias.
            left, right = sources
            left_is_not = isinstance(left, dict) and len(left) == 1 and "not" in left
            right_is_not = isinstance(right, dict) and len(right) == 1 and "not" in right
            complementary = (
                left_is_not and _predicate_formula_key(left["not"]) == _predicate_formula_key(right)
            ) or (
                right_is_not and _predicate_formula_key(right["not"]) == _predicate_formula_key(left)
            )
            def equality_pair(item, operator):
                if isinstance(item, dict) and len(item) == 1 and operator in item:
                    terms = item[operator]
                    if isinstance(terms, list) and len(terms) == 2:
                        return tuple(sorted(terms))
                return None
            complementary = complementary or (
                equality_pair(left, "equals") is not None
                and equality_pair(left, "equals") == equality_pair(right, "not_equals")
            ) or (
                equality_pair(right, "equals") is not None
                and equality_pair(right, "equals") == equality_pair(left, "not_equals")
            )
            valid = formula == {"false": True} and complementary
        elif rule == "false_elim" and len(refs) == 1:
            valid = sources[0] == {"false": True}
        elif rule == "proof_by_contradiction" and len(refs) == 1:
            scope_id = step.get("discharge")
            assumption = scope_assumptions.get(scope_id) if isinstance(scope_id, str) else None
            branch = known[refs[0]]
            if (active_scopes and scope_id == active_scopes[-1]
                    and assumption is not None and assumption["kind"] == "assumption"
                    and branch["scope_path"] == tuple(active_scopes)
                    and branch["formula"] == {"false": True}
                    and isinstance(assumption["formula"], dict)
                    and len(assumption["formula"]) == 1 and "not" in assumption["formula"]
                    and _predicate_formula_key(assumption["formula"]["not"]) == _predicate_formula_key(formula)):
                closes_scope = scope_id
                valid = True
        elif rule == "not_intro" and len(refs) == 1:
            scope_id = step.get("discharge")
            assumption = scope_assumptions.get(scope_id) if isinstance(scope_id, str) else None
            branch = known[refs[0]]
            if (active_scopes and scope_id == active_scopes[-1]
                    and assumption is not None and assumption["kind"] == "assumption"
                    and branch["scope_path"] == tuple(active_scopes)
                    and branch["formula"] == {"false": True}
                    and isinstance(formula, dict) and len(formula) == 1 and "not" in formula
                    and _predicate_formula_key(formula["not"]) == _predicate_formula_key(assumption["formula"])):
                closes_scope = scope_id
                valid = True
        elif rule == "double_negation_intro" and len(refs) == 1:
            valid = (
                isinstance(formula, dict) and len(formula) == 1 and "not" in formula
                and isinstance(formula["not"], dict) and len(formula["not"]) == 1
                and "not" in formula["not"]
                and _predicate_formula_key(formula["not"]["not"]) == _predicate_formula_key(sources[0])
            )
        elif rule == "double_negation_elim" and len(refs) == 1:
            source = sources[0]
            valid = (
                isinstance(source, dict) and len(source) == 1 and "not" in source
                and isinstance(source["not"], dict) and len(source["not"]) == 1
                and "not" in source["not"]
                and _predicate_formula_key(source["not"]["not"]) == _predicate_formula_key(formula)
            )
        elif rule == "modus_tollens" and len(refs) == 2:
            # The implication and negated consequent may be cited in either order.
            for implication, negated_consequent in (sources, sources[::-1]):
                if (isinstance(implication, dict) and len(implication) == 1
                        and "implies" in implication and isinstance(implication["implies"], list)
                        and len(implication["implies"]) == 2
                        and isinstance(negated_consequent, dict) and len(negated_consequent) == 1
                        and "not" in negated_consequent
                        and isinstance(formula, dict) and len(formula) == 1 and "not" in formula):
                    antecedent, consequent = implication["implies"]
                    valid = (
                        _predicate_formula_key(negated_consequent["not"]) == _predicate_formula_key(consequent)
                        and _predicate_formula_key(formula["not"]) == _predicate_formula_key(antecedent)
                    )
                    if valid:
                        break
        elif rule == "iff_intro" and len(refs) == 2:
            if isinstance(formula, dict) and len(formula) == 1 and "iff" in formula:
                parts = formula["iff"]
                first, second = sources
                # Every referenced line has already passed its own rule verifier.
                # Premises, quantified instantiations, and discharged implication
                # branches are all valid evidence for either direction; scope
                # visibility is enforced centrally before this rule is reached.
                if (isinstance(parts, list) and len(parts) == 2
                        and all(isinstance(item, dict) and len(item) == 1
                                and "implies" in item and isinstance(item["implies"], list)
                                and len(item["implies"]) == 2 for item in (first, second))):
                    first_parts, second_parts = first["implies"], second["implies"]
                    # Proof reference order is not semantically significant:
                    # accept either implication direction as the first source.
                    first_is_forward = (
                        _predicate_formula_key(first_parts[0]) == _predicate_formula_key(parts[0])
                        and _predicate_formula_key(first_parts[1]) == _predicate_formula_key(parts[1])
                        and _predicate_formula_key(second_parts[0]) == _predicate_formula_key(parts[1])
                        and _predicate_formula_key(second_parts[1]) == _predicate_formula_key(parts[0])
                    )
                    first_is_backward = (
                        _predicate_formula_key(first_parts[0]) == _predicate_formula_key(parts[1])
                        and _predicate_formula_key(first_parts[1]) == _predicate_formula_key(parts[0])
                        and _predicate_formula_key(second_parts[0]) == _predicate_formula_key(parts[0])
                        and _predicate_formula_key(second_parts[1]) == _predicate_formula_key(parts[1])
                    )
                    valid = first_is_forward or first_is_backward
        elif rule == "iff_elim" and len(refs) == 2:
            for equivalence, source in (sources, sources[::-1]):
                if (isinstance(equivalence, dict) and len(equivalence) == 1
                        and "iff" in equivalence and isinstance(equivalence["iff"], list)
                        and len(equivalence["iff"]) == 2):
                    left, right = equivalence["iff"]
                    valid = (
                        (_predicate_formula_key(source) == _predicate_formula_key(left)
                         and _predicate_formula_key(formula) == _predicate_formula_key(right))
                        or (_predicate_formula_key(source) == _predicate_formula_key(right)
                            and _predicate_formula_key(formula) == _predicate_formula_key(left))
                    )
                    if valid:
                        break
        elif rule == "modus_ponens" and len(refs) == 2:
            # Either source order is valid: one line supplies P -> Q,
            # the other supplies P.
            for implication, antecedent_source in (sources, sources[::-1]):
                if (isinstance(implication, dict) and len(implication) == 1
                        and "implies" in implication and isinstance(implication["implies"], list)
                        and len(implication["implies"]) == 2):
                    antecedent, consequent = implication["implies"]
                    valid = (
                        _predicate_formula_key(antecedent) == _predicate_formula_key(antecedent_source)
                        and _predicate_formula_key(consequent) == _predicate_formula_key(formula)
                    )
                    if valid:
                        break
        elif rule == "relation_reflexivity" and not refs:
            relation = step.get("relation")
            individual = step.get("individual")
            valid = (isinstance(relation, str) and "reflexive" in relation_properties.get(relation, set())
                     and isinstance(individual, str) and individual in domain
                     and formula == {"atom": {"predicate": relation, "args": [individual, individual]}})
        elif rule == "relation_symmetry" and len(refs) == 1:
            relation = step.get("relation")
            source = sources[0]
            if (isinstance(relation, str) and "symmetric" in relation_properties.get(relation, set())
                    and isinstance(source, dict) and len(source) == 1 and "atom" in source
                    and isinstance(source["atom"], dict) and source["atom"].get("predicate") == relation
                    and isinstance(source["atom"].get("args"), list) and len(source["atom"]["args"]) == 2):
                left, right = source["atom"]["args"]
                valid = formula == {"atom": {"predicate": relation, "args": [right, left]}}
        elif rule == "relation_transitivity" and len(refs) == 2:
            relation = step.get("relation")
            left_formula, right_formula = sources
            if (isinstance(relation, str) and "transitive" in relation_properties.get(relation, set())
                    and all(isinstance(item, dict) and len(item) == 1 and "atom" in item
                            and isinstance(item["atom"], dict)
                            and item["atom"].get("predicate") == relation
                            and isinstance(item["atom"].get("args"), list)
                            and len(item["atom"]["args"]) == 2 for item in (left_formula, right_formula))):
                left_args, right_args = left_formula["atom"]["args"], right_formula["atom"]["args"]
                # Premise order is not semantically significant: either
                # referenced edge may be the first half of the chain.
                forward_chain = (
                    left_args[1] == right_args[0]
                    and formula == {"atom": {"predicate": relation, "args": [left_args[0], right_args[1]]}}
                )
                reverse_chain = (
                    right_args[1] == left_args[0]
                    and formula == {"atom": {"predicate": relation, "args": [right_args[0], left_args[1]]}}
                )
                valid = forward_chain or reverse_chain
        elif rule == "relation_inverse" and len(refs) == 1:
            source_relation = step.get("relation")
            inverse_relation = step.get("inverse")
            source = sources[0]
            if (isinstance(source_relation, str) and isinstance(inverse_relation, str)
                    and relation_operations["inverses"].get(inverse_relation) == source_relation
                    and isinstance(source, dict) and len(source) == 1 and "atom" in source
                    and isinstance(source["atom"], dict)
                    and source["atom"].get("predicate") == source_relation
                    and isinstance(source["atom"].get("args"), list)):
                args = source["atom"]["args"]
                valid = formula == {"atom": {"predicate": inverse_relation, "args": list(reversed(args))}}
        elif rule == "relation_composition" and len(refs) == 2:
            result_relation = step.get("relation")
            left_relation = step.get("left_relation")
            right_relation = step.get("right_relation")
            left_formula, right_formula = sources
            declaration = (result_relation, left_relation, right_relation)
            if (declaration in relation_operations["compositions"]
                    and all(isinstance(item, dict) and len(item) == 1 and "atom" in item
                            and isinstance(item["atom"], dict)
                            and isinstance(item["atom"].get("args"), list)
                            and len(item["atom"]["args"]) == 2
                            for item in (left_formula, right_formula))):
                first_relation = left_formula["atom"].get("predicate")
                second_relation = right_formula["atom"].get("predicate")
                # The composition declaration fixes semantic roles, not the
                # ordering of references in the proof trace.
                ordered_pairs = []
                if first_relation == left_relation and second_relation == right_relation:
                    ordered_pairs.append((left_formula["atom"]["args"], right_formula["atom"]["args"]))
                if first_relation == right_relation and second_relation == left_relation:
                    # When both declared roles use the same relation, both
                    # reference orders are semantically possible. For distinct
                    # roles this branch swaps the references into declaration order.
                    ordered_pairs.append((right_formula["atom"]["args"], left_formula["atom"]["args"]))
                valid = any(
                    left_args[1] == right_args[0]
                    and formula == {
                        "atom": {"predicate": result_relation,
                                 "args": [left_args[0], right_args[1]]}
                    }
                    for left_args, right_args in ordered_pairs
                )
        elif rule == "relation_inclusion" and len(refs) == 1:
            subrelation = step.get("subrelation")
            superrelation = step.get("superrelation")
            source = sources[0]
            if ((subrelation, superrelation) in relation_operations["inclusions"]
                    and isinstance(source, dict) and len(source) == 1 and "atom" in source
                    and isinstance(source["atom"], dict)
                    and source["atom"].get("predicate") == subrelation
                    and isinstance(source["atom"].get("args"), list)):
                valid = formula == {
                    "atom": {"predicate": superrelation, "args": source["atom"]["args"]}
                }
        elif rule == "equality_intro" and not refs:
            term = step.get("term")
            valid = (
                isinstance(term, str) and term in current_domain
                and formula == {"equals": [term, term]}
            )
        elif rule == "equality_symmetry" and len(refs) == 1:
            source = sources[0]
            if (isinstance(source, dict) and len(source) == 1
                    and "equals" in source and isinstance(source["equals"], list)
                    and len(source["equals"]) == 2
                    and all(isinstance(term, str) and term in current_domain
                            for term in source["equals"])
                    and isinstance(formula, dict) and len(formula) == 1
                    and "equals" in formula and isinstance(formula["equals"], list)
                    and len(formula["equals"]) == 2
                    and all(isinstance(term, str) and term in current_domain
                            for term in formula["equals"])):
                left, right = source["equals"]
                valid = formula["equals"] == [right, left]
        elif rule == "equality_transitivity" and len(refs) == 2:
            first, second = sources
            if (all(isinstance(item, dict) and len(item) == 1
                    and "equals" in item and isinstance(item["equals"], list)
                    and len(item["equals"]) == 2
                    and all(isinstance(term, str) and term in current_domain
                            for term in item["equals"])
                    for item in (first, second))
                    and isinstance(formula, dict) and len(formula) == 1
                    and "equals" in formula and isinstance(formula["equals"], list)
                    and len(formula["equals"]) == 2
                    and all(isinstance(term, str) and term in current_domain
                            for term in formula["equals"])):
                a, b = first["equals"]
                c, d = second["equals"]
                # Equality is symmetric, so any matching endpoint can be
                # oriented as the shared middle term. All endpoints are
                # validated domain identifiers before canonicalization.
                derived_pairs = {
                    tuple(sorted((a, d))) if b == c else None,
                    tuple(sorted((a, c))) if b == d else None,
                    tuple(sorted((b, d))) if a == c else None,
                    tuple(sorted((b, c))) if a == d else None,
                }
                derived_pairs.discard(None)
                valid = tuple(sorted(formula["equals"])) in derived_pairs
        elif rule == "equality_elim" and len(refs) == 2:
            # Equality and the formula being rewritten are interchangeable
            # in citation order; their semantic roles are determined by shape.
            for equality, source_formula in (sources, sources[::-1]):
                if (isinstance(equality, dict) and len(equality) == 1
                        and "equals" in equality and isinstance(equality["equals"], list)
                        and len(equality["equals"]) == 2
                        and all(isinstance(term, str) and term in current_domain for term in equality["equals"])):
                    left, right = equality["equals"]
                    try:
                        valid = (
                            _predicate_equality_rewrite_matches(source_formula, formula, left, right)
                            or _predicate_equality_rewrite_matches(source_formula, formula, right, left)
                        )
                    except (ValueError, TypeError):
                        valid = False
                    if valid:
                        break
        elif rule == "or_elim" and len(refs) == 3:
            disjunction = sources[0]
            left_branch, right_branch = known[refs[1]], known[refs[2]]
            if (isinstance(disjunction, dict) and len(disjunction) == 1
                    and "or" in disjunction and isinstance(disjunction["or"], list)
                    and len(disjunction["or"]) == 2
                    and left_branch.get("rule") == "implication_intro"
                    and right_branch.get("rule") == "implication_intro"):
                left_imp, right_imp = sources[1], sources[2]
                if (all(isinstance(item, dict) and len(item) == 1 and "implies" in item
                        and isinstance(item["implies"], list) and len(item["implies"]) == 2
                        for item in (left_imp, right_imp))):
                    left_parts, right_parts = left_imp["implies"], right_imp["implies"]
                    left_assumption = known.get(left_branch.get("discharged_assumption"))
                    right_assumption = known.get(right_branch.get("discharged_assumption"))
                    valid = (
                        left_assumption is not None and right_assumption is not None
                        and left_assumption.get("rule") == "assumption"
                        and right_assumption.get("rule") == "assumption"
                        and _predicate_formula_key(left_assumption["formula"]) == _predicate_formula_key(left_parts[0])
                        and _predicate_formula_key(right_assumption["formula"]) == _predicate_formula_key(right_parts[0])
                        and _predicate_formula_key(left_parts[1]) == _predicate_formula_key(formula)
                        and _predicate_formula_key(right_parts[1]) == _predicate_formula_key(formula)
                        and {
                            _predicate_formula_key(left_parts[0]),
                            _predicate_formula_key(right_parts[0]),
                        } == {
                            _predicate_formula_key(disjunction["or"][0]),
                            _predicate_formula_key(disjunction["or"][1]),
                        }
                        and left_branch.get("discharged_assumption") != right_branch.get("discharged_assumption")
                    )
        elif rule == "and_intro" and len(refs) >= 2:
            if isinstance(formula, dict) and len(formula) == 1 and "and" in formula:
                parts = formula["and"]
                valid = (isinstance(parts, list) and len(parts) == len(sources)
                         and sorted(_predicate_formula_key(item) for item in parts)
                         == sorted(_predicate_formula_key(item) for item in sources))
        elif rule == "and_elim" and len(refs) == 1:
            source = sources[0]
            if isinstance(source, dict) and len(source) == 1 and "and" in source:
                parts = source["and"]
                selected_index = step.get("index")
                if selected_index is None:
                    valid = (isinstance(parts, list)
                             and any(_predicate_formula_key(item) == _predicate_formula_key(formula)
                                     for item in parts))
                else:
                    valid = (
                        isinstance(parts, list)
                        and isinstance(selected_index, int)
                        and not isinstance(selected_index, bool)
                        and 0 <= selected_index < len(parts)
                        and _predicate_formula_key(parts[selected_index])
                            == _predicate_formula_key(formula)
                    )
        elif rule == "or_intro" and len(refs) == 1:
            if isinstance(formula, dict) and len(formula) == 1 and "or" in formula:
                parts = formula["or"]
                valid = (isinstance(parts, list) and len(parts) >= 2
                         and any(_predicate_formula_key(item) == _predicate_formula_key(sources[0])
                                 for item in parts))
        elif rule == "or_elim" and len(refs) >= 3:
            disjunction = sources[0]
            if (isinstance(disjunction, dict) and len(disjunction) == 1
                    and "or" in disjunction and isinstance(disjunction["or"], list)
                    and len(disjunction["or"]) >= 2
                    and len(refs) == len(disjunction["or"]) + 1):
                branch_antecedents = []
                branch_consequents = []
                branches_valid = True
                assumptions_by_step = {
                    item["step_id"]: item
                    for item in scope_assumptions.values()
                }
                for branch_ref, branch_formula in zip(refs[1:], sources[1:]):
                    branch = known[branch_ref]
                    discharged = branch.get("discharged_assumption")
                    assumption = assumptions_by_step.get(discharged)
                    implication = (branch_formula.get("implies")
                                  if isinstance(branch_formula, dict) and len(branch_formula) == 1
                                  else None)
                    if (branch.get("rule") != "implication_intro"
                            or assumption is None
                            or not isinstance(implication, list) or len(implication) != 2
                            or _predicate_formula_key(assumption["formula"])
                               != _predicate_formula_key(implication[0])
                            or _predicate_formula_key(implication[1])
                               != _predicate_formula_key(formula)):
                        branches_valid = False
                        break
                    branch_antecedents.append(_predicate_formula_key(implication[0]))
                    branch_consequents.append(_predicate_formula_key(implication[1]))
                valid = (
                    branches_valid
                    and sorted(branch_antecedents)
                    == sorted(_predicate_formula_key(item) for item in disjunction["or"])
                    and all(item == _predicate_formula_key(formula) for item in branch_consequents)
                )
        elif rule == "forall_elim" and len(refs) == 1:
            source = sources[0]
            if isinstance(source, dict) and len(source) == 1 and "forall" in source:
                quantifier = source["forall"]
                if isinstance(quantifier, dict) and isinstance(quantifier.get("var"), str):
                    individual = step.get("individual")
                    if isinstance(individual, str) and individual in current_domain:
                        try:
                            derived = _predicate_substitute(quantifier.get("formula"), quantifier["var"], individual)
                            valid = _predicate_formula_key(derived) == _predicate_formula_key(formula)
                        except ValueError:
                            valid = False
        elif rule == "forall_intro" and len(refs) == 1:
            source = sources[0]
            individual = step.get("individual")
            variable = step.get("variable")
            undischarged_assumption_uses = any(
                witness_occurs_in(scope_assumptions[scope_id]["formula"], individual)
                for scope_id in active_scopes
                if isinstance(individual, str) and scope_id in scope_assumptions
            )
            undischarged_variable_uses = any(
                witness_occurs_in(scope_assumptions[scope_id]["formula"], variable)
                for scope_id in active_scopes
                if isinstance(variable, str) and scope_id in scope_assumptions
            )
            if (isinstance(individual, str) and individual in current_domain
                    and isinstance(variable, str) and variable.isidentifier()
                    and not any(witness_occurs_in(premise, individual) for premise in expected["premises"])
                    and not any(witness_occurs_in(premise, variable) for premise in expected["premises"])
                    and not witness_occurs_in(source, variable)
                    and not undischarged_assumption_uses
                    and not undischarged_variable_uses
                    and isinstance(formula, dict) and len(formula) == 1 and "forall" in formula):
                quantifier = formula["forall"]
                if isinstance(quantifier, dict) and quantifier.get("var") == variable:
                    try:
                        generalized = _predicate_generalize(source, individual, variable)
                        valid = _predicate_formula_key({"forall": {"var": variable, "formula": generalized}}) == _predicate_formula_key(formula)
                    except ValueError:
                        valid = False
        elif rule == "exists_intro" and len(refs) == 1:
            source = sources[0]
            if isinstance(formula, dict) and len(formula) == 1 and "exists" in formula:
                quantifier = formula["exists"]
                if isinstance(quantifier, dict) and isinstance(quantifier.get("var"), str):
                    individual = step.get("individual")
                    if isinstance(individual, str) and individual in current_domain:
                        try:
                            derived = _predicate_substitute(quantifier.get("formula"), quantifier["var"], individual)
                            valid = _predicate_formula_key(derived) == _predicate_formula_key(source)
                        except ValueError:
                            valid = False
        if not valid:
            return False, f"invalid {rule!r} derivation at step {step_id}"

        discharged_assumption = None
        if closes_scope is not None:
            discharged_assumption = scope_assumptions[closes_scope]["step_id"]
            active_scopes.pop()
            closed_scopes.add(closes_scope)
        if opens_scope is not None:
            scope_id, witness, existential_ref, assumption_formula = opens_scope
            active_scopes.append(scope_id)
            if witness is not None:
                used_witnesses.add(witness)
            scope_assumptions[scope_id] = {
                "step_id": step_id,
                "formula": assumption_formula,
                "witness": witness,
                "existential_ref": existential_ref,
                "kind": "existential" if witness is not None else "assumption",
            }
        known[step_id] = {
            "formula": formula,
            "scope_path": tuple(active_scopes),
            "rule": rule,
            "discharged_assumption": discharged_assumption,
        }

    if active_scopes:
        return False, "predicate proof ended with an open assumption scope"
    if _predicate_formula_key(known[observed["steps"][-1]["id"]]["formula"]) != _predicate_formula_key(expected["conclusion"]):
        return False, "final predicate proof step does not match the conclusion"
    return True, "valid bounded predicate quantifier proof trace"


def _logic_canonical(tree):
    return ast.dump(tree.body if isinstance(tree, ast.Expression) else tree, include_attributes=False)


def _logic_implication_parts(tree):
    node = tree.body if isinstance(tree, ast.Expression) else tree
    if not (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or) and len(node.values) == 2):
        return None
    left, right = node.values
    if isinstance(left, ast.UnaryOp) and isinstance(left.op, ast.Not):
        return left.operand, right
    if isinstance(right, ast.UnaryOp) and isinstance(right.op, ast.Not):
        return right.operand, left
    return None


def _logic_disjunction_parts(tree):
    node = tree.body if isinstance(tree, ast.Expression) else tree
    if not (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or) and len(node.values) >= 2):
        return None
    return tuple(node.values)


def _verify_logic_proof(expected, observed):
    """Verify a bounded propositional proof trace with scoped assumptions."""
    if not isinstance(expected, dict) or not isinstance(expected.get("premises"), list) or not expected["premises"]:
        return False, "proof specification requires non-empty premises"
    if not isinstance(expected.get("conclusion"), str):
        return False, "proof specification requires a conclusion"
    if not isinstance(observed, dict) or not isinstance(observed.get("steps"), list) or not observed["steps"]:
        return False, "candidate must provide a non-empty steps array"
    if set(observed) != {"steps"}:
        return False, "candidate proof contains unsupported top-level fields"
    if len(observed["steps"]) > 128:
        return False, "proof exceeds the 128-step limit"
    proof_formula_budget = [0]
    try:
        premises = [
            _logic_tree(item, _budget=proof_formula_budget, _budget_limit=100000)[0]
            for item in expected["premises"]
        ]
        target = _logic_tree(
            expected["conclusion"], _budget=proof_formula_budget, _budget_limit=100000
        )[0]
    except (ValueError, SyntaxError, TypeError) as error:
        return False, f"invalid proof specification: {error}"

    known = {}
    active_scopes = []
    scope_assumptions = {}
    closed_scopes = set()

    def visible(entry):
        path = entry["scope_path"]
        return len(path) <= len(active_scopes) and active_scopes[:len(path)] == list(path)

    for position, step in enumerate(observed["steps"]):
        if not isinstance(step, dict):
            return False, f"step {position} must be an object"
        if set(step) - _LOGIC_STEP_FIELDS:
            return False, f"step {position} contains unsupported metadata fields"
        if any(
            isinstance(value, str) and len(value) > _MAX_SYMBOL_LENGTH
            for key, value in step.items()
            if key not in {"id", "formula", "from", "rule"}
        ):
            return False, f"step {position} contains metadata strings over 128 characters"
        if (not isinstance(step.get("id"), str)
                or not step["id"].strip() or len(step["id"]) > _MAX_SYMBOL_LENGTH):
            return False, f"step {position} requires a non-empty id of at most 128 characters"
        step_id = step["id"]
        if step_id in known:
            return False, "duplicate proof step id"
        rule = step.get("rule")
        if not isinstance(rule, str) or not rule.strip() or len(rule) > 64:
            return False, f"step {step_id} requires a non-empty string rule of at most 64 characters"
        if not isinstance(step.get("formula"), str):
            return False, f"step {step_id} requires a formula"
        try:
            formula = _logic_tree(
                step["formula"], _budget=proof_formula_budget, _budget_limit=100000
            )[0]
        except (ValueError, SyntaxError, TypeError) as error:
            return False, f"invalid formula in step {step_id}: {error}"

        refs = step.get("from")
        if (not isinstance(refs, list) or len(refs) > 128
                or any(not isinstance(item, str) or len(item) > _MAX_SYMBOL_LENGTH for item in refs)):
            return False, f"step {step_id} requires a from list"
        if len(set(refs)) != len(refs) or any(item not in known for item in refs):
            return False, f"step {step_id} references duplicate or unavailable earlier steps"
        if any(not visible(known[item]) for item in refs):
            return False, f"step {step_id} references a line outside the active assumption scopes"
        sources = [known[item]["formula"] for item in refs]
        valid = False

        if rule in {"reiteration", "copy"} and len(refs) == 1:
            valid = _logic_canonical(formula) == _logic_canonical(sources[0])
        elif rule == "premise":
            index = step.get("premise_index")
            valid = (not refs and isinstance(index, int) and not isinstance(index, bool)
                     and 0 <= index < len(premises)
                     and _logic_canonical(formula) == _logic_canonical(premises[index]))
        elif rule == "assumption":
            scope_id = step.get("scope")
            valid = (not refs and len(active_scopes) < 8
                     and isinstance(scope_id, str) and bool(scope_id.strip())
                     and scope_id not in scope_assumptions and scope_id not in closed_scopes)
            if valid:
                active_scopes.append(scope_id)
                scope_assumptions[scope_id] = {
                    "step_id": step_id,
                    "formula": formula,
                }
        elif rule == "implication_intro":
            scope_id = active_scopes[-1] if active_scopes else None
            discharge_id = step.get("discharge")
            valid = (len(sources) == 1 and isinstance(discharge_id, str)
                     and scope_id is not None
                     and scope_assumptions[scope_id]["step_id"] == discharge_id)
            if valid:
                parts = _logic_implication_parts(formula)
                valid = (parts is not None
                         and _logic_canonical(parts[0]) == _logic_canonical(scope_assumptions[scope_id]["formula"])
                         and _logic_canonical(parts[1]) == _logic_canonical(sources[0]))
            if valid:
                active_scopes.pop()
                closed_scopes.add(scope_id)
                known[step_id] = {
                    "formula": formula,
                    "scope_path": tuple(active_scopes),
                    "rule": "implication_intro",
                    "discharged_formula": scope_assumptions[scope_id]["formula"],
                }
                continue
        elif rule in {"contradiction", "not_elim"} and len(sources) == 2:
            # Keep contradiction as a backwards-compatible alias for not_elim.
            left, right = sources
            left_node = left.body if isinstance(left, ast.Expression) else left
            right_node = right.body if isinstance(right, ast.Expression) else right
            complementary = (
                isinstance(left_node, ast.UnaryOp) and isinstance(left_node.op, ast.Not)
                and _logic_canonical(left_node.operand) == _logic_canonical(right)
            ) or (
                isinstance(right_node, ast.UnaryOp) and isinstance(right_node.op, ast.Not)
                and _logic_canonical(right_node.operand) == _logic_canonical(left)
            )
            valid = (isinstance(formula, ast.Expression) and isinstance(formula.body, ast.Constant)
                     and formula.body.value is False and complementary)
        elif rule == "false_elim" and len(sources) == 1:
            source_node = sources[0].body if isinstance(sources[0], ast.Expression) else sources[0]
            valid = isinstance(source_node, ast.Constant) and source_node.value is False
        elif rule == "proof_by_contradiction":
            scope_id = active_scopes[-1] if active_scopes else None
            discharge_id = step.get("discharge")
            valid = (len(sources) == 1 and isinstance(discharge_id, str)
                     and scope_id is not None
                     and scope_assumptions[scope_id]["step_id"] == discharge_id
                     and known[refs[0]]["scope_path"] == tuple(active_scopes)
                     and isinstance(sources[0], ast.Expression)
                     and isinstance(sources[0].body, ast.Constant)
                     and sources[0].body.value is False)
            if valid:
                assumed = scope_assumptions[scope_id]["formula"]
                assumed_node = assumed.body if isinstance(assumed, ast.Expression) else assumed
                valid = (isinstance(assumed_node, ast.UnaryOp) and isinstance(assumed_node.op, ast.Not)
                         and _logic_canonical(assumed_node.operand) == _logic_canonical(formula))
            if valid:
                active_scopes.pop()
                closed_scopes.add(scope_id)
                known[step_id] = {"formula": formula, "scope_path": tuple(active_scopes)}
                continue
        elif rule == "not_intro":
            scope_id = active_scopes[-1] if active_scopes else None
            discharge_id = step.get("discharge")
            valid = (len(sources) == 1 and isinstance(discharge_id, str)
                     and scope_id is not None
                     and scope_assumptions[scope_id]["step_id"] == discharge_id
                     and known[refs[0]]["scope_path"] == tuple(active_scopes)
                     and isinstance(sources[0], ast.Expression)
                     and isinstance(sources[0].body, ast.Constant)
                     and sources[0].body.value is False)
            if valid:
                assumed = scope_assumptions[scope_id]["formula"]
                assumed_node = assumed.body if isinstance(assumed, ast.Expression) else assumed
                formula_node = formula.body if isinstance(formula, ast.Expression) else formula
                valid = (isinstance(formula_node, ast.UnaryOp) and isinstance(formula_node.op, ast.Not)
                         and _logic_canonical(formula_node.operand) == _logic_canonical(assumed))
            if valid:
                active_scopes.pop()
                closed_scopes.add(scope_id)
                known[step_id] = {
                    "formula": formula,
                    "scope_path": tuple(active_scopes),
                    "rule": "not_intro",
                    "discharged_formula": scope_assumptions[scope_id]["formula"],
                }
                continue
        elif rule == "or_elim" and len(sources) >= 3:
            disjuncts = _logic_disjunction_parts(sources[0])
            if disjuncts is not None and len(sources) == len(disjuncts) + 1:
                branch_antecedents = []
                branch_consequents = []
                branches_valid = True
                for branch_ref, branch_formula in zip(refs[1:], sources[1:]):
                    branch = known[branch_ref]
                    parts = _logic_implication_parts(branch_formula)
                    if (branch.get("rule") != "implication_intro" or parts is None
                            or _logic_canonical(branch.get("discharged_formula")) != _logic_canonical(parts[0])
                            or _logic_canonical(parts[1]) != _logic_canonical(formula)):
                        branches_valid = False
                        break
                    branch_antecedents.append(_logic_canonical(parts[0]))
                    branch_consequents.append(_logic_canonical(parts[1]))
                valid = (
                    branches_valid
                    and sorted(branch_antecedents)
                    == sorted(_logic_canonical(item) for item in disjuncts)
                    and all(item == _logic_canonical(formula) for item in branch_consequents)
                )
        elif rule == "or_intro" and len(sources) == 1:
            node = formula.body if isinstance(formula, ast.Expression) else formula
            source_node = sources[0].body if isinstance(sources[0], ast.Expression) else sources[0]
            valid = (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)
                     and len(node.values) >= 2
                     and any(_logic_canonical(item) == _logic_canonical(source_node)
                             for item in node.values))
        elif rule == "and_intro" and len(sources) >= 2:
            node = formula.body if isinstance(formula, ast.Expression) else formula
            valid = (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And)
                     and sorted(_logic_canonical(item) for item in node.values)
                     == sorted(_logic_canonical(item) for item in sources))
        elif rule == "and_elim" and len(sources) == 1:
            node = sources[0].body if isinstance(sources[0], ast.Expression) else sources[0]
            selected_index = step.get("index")
            if selected_index is None:
                valid = (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And)
                         and any(_logic_canonical(item) == _logic_canonical(formula)
                                 for item in node.values))
            else:
                formula_node = formula.body if isinstance(formula, ast.Expression) else formula
                valid = (
                    isinstance(node, ast.BoolOp)
                    and isinstance(node.op, ast.And)
                    and isinstance(selected_index, int)
                    and not isinstance(selected_index, bool)
                    and 0 <= selected_index < len(node.values)
                    and _logic_canonical(node.values[selected_index])
                        == _logic_canonical(formula_node)
                )
        elif rule == "iff_intro" and len(sources) == 2:
            # A biconditional is represented as both implication directions:
            # (not P or Q) and (not Q or P).
            target_parts = formula.body if isinstance(formula, ast.Expression) else formula
            source_parts = [_logic_implication_parts(source) for source in sources]
            if (isinstance(target_parts, ast.BoolOp) and isinstance(target_parts.op, ast.And)
                    and len(target_parts.values) == 2 and all(part is not None for part in source_parts)):
                target_implications = [_logic_implication_parts(part) for part in target_parts.values]
                source_keys = {
                    tuple(_logic_canonical(item) for item in part)
                    for part in source_parts if part is not None
                }
                target_keys = {
                    tuple(_logic_canonical(item) for item in part)
                    for part in target_implications if part is not None
                }
                valid = (
                    all(part is not None for part in target_implications)
                    and len(source_keys) == 2
                    and source_keys == target_keys
                    and (
                        _logic_canonical(source_parts[0][0]) == _logic_canonical(source_parts[1][1])
                        and _logic_canonical(source_parts[0][1]) == _logic_canonical(source_parts[1][0])
                    )
                )
        elif rule == "iff_elim" and len(sources) == 2:
            for equivalence_source, premise_source in (sources, sources[::-1]):
                equivalence_node = (
                    equivalence_source.body if isinstance(equivalence_source, ast.Expression)
                    else equivalence_source
                )
                equivalence_parts = (
                    equivalence_node.values
                    if isinstance(equivalence_node, ast.BoolOp) and isinstance(equivalence_node.op, ast.And)
                    and len(equivalence_node.values) == 2 else ()
                )
                implications = [_logic_implication_parts(part) for part in equivalence_parts]
                if len(implications) == 2 and all(part is not None for part in implications):
                    first, second = implications
                    # An iff must contain both directions over the same pair;
                    # two unrelated implications are not a biconditional.
                    is_reverse_pair = (
                        _logic_canonical(first[0]) == _logic_canonical(second[1])
                        and _logic_canonical(first[1]) == _logic_canonical(second[0])
                    )
                    source_key = _logic_canonical(premise_source)
                    formula_key = _logic_canonical(formula)
                    valid = is_reverse_pair and any(
                        _logic_canonical(antecedent) == source_key
                        and _logic_canonical(consequent) == formula_key
                        for antecedent, consequent in implications
                    )
                    if valid:
                        break
        elif rule == "double_negation_elim" and len(sources) == 1:
            source_node = sources[0].body if isinstance(sources[0], ast.Expression) else sources[0]
            formula_node = formula.body if isinstance(formula, ast.Expression) else formula
            valid = (
                isinstance(source_node, ast.UnaryOp) and isinstance(source_node.op, ast.Not)
                and isinstance(source_node.operand, ast.UnaryOp)
                and isinstance(source_node.operand.op, ast.Not)
                and _logic_canonical(source_node.operand.operand) == _logic_canonical(formula_node)
            )
        elif rule == "double_negation_intro" and len(sources) == 1:
            source_node = sources[0].body if isinstance(sources[0], ast.Expression) else sources[0]
            formula_node = formula.body if isinstance(formula, ast.Expression) else formula
            valid = (
                isinstance(formula_node, ast.UnaryOp) and isinstance(formula_node.op, ast.Not)
                and isinstance(formula_node.operand, ast.UnaryOp)
                and isinstance(formula_node.operand.op, ast.Not)
                and _logic_canonical(formula_node.operand.operand) == _logic_canonical(source_node)
            )
        elif rule in ("modus_ponens", "modus_tollens") and len(sources) == 2:
            for implication, companion in ((sources[0], sources[1]), (sources[1], sources[0])):
                parts = _logic_implication_parts(implication)
                if parts is None:
                    continue
                antecedent, consequent = parts
                companion_node = companion.body if isinstance(companion, ast.Expression) else companion
                formula_node = formula.body if isinstance(formula, ast.Expression) else formula
                if rule == "modus_ponens":
                    valid = (_logic_canonical(companion) == _logic_canonical(antecedent)
                             and _logic_canonical(formula) == _logic_canonical(consequent))
                else:
                    valid = (isinstance(companion_node, ast.UnaryOp)
                             and isinstance(companion_node.op, ast.Not)
                             and _logic_canonical(companion_node.operand) == _logic_canonical(consequent)
                             and isinstance(formula_node, ast.UnaryOp)
                             and isinstance(formula_node.op, ast.Not)
                             and _logic_canonical(formula_node.operand) == _logic_canonical(antecedent))
                if valid:
                    break

        if not valid:
            return False, f"invalid application of rule {rule!r} at step {step_id}"
        known[step_id] = {
            "formula": formula,
            "scope_path": tuple(active_scopes),
            "rule": rule,
        }

    if active_scopes:
        return False, "proof ended with an undisclosed assumption scope"
    if _logic_canonical(known[observed["steps"][-1]["id"]]["formula"]) != _logic_canonical(target):
        return False, "last proof step does not derive the required conclusion"
    return True, "proof steps verified with bounded propositional rules and assumption discharge"

def _compare(method: str, expected, actual: str, tolerance: float = 0.0) -> tuple[bool | None, str]:
    if method == "exact_match":
        return actual.strip() == str(expected), "exact string comparison"
    if method == "numeric_tolerance":
        try:
            observed = float(actual.strip())
            target = float(expected)
        except (TypeError, ValueError):
            return False, "candidate output is not a plain number"
        if not math.isfinite(observed) or not math.isfinite(target):
            return False, "non-finite numbers are not accepted"
        return abs(observed - target) <= tolerance, "absolute numeric tolerance"
    if method == "json_value":
        try:
            observed = json.loads(actual)
        except json.JSONDecodeError:
            return False, "candidate output is not valid JSON"
        return observed == expected, "parsed JSON value equality"
    if method == "numeric_steps":
        try:
            observed = json.loads(actual)
        except json.JSONDecodeError:
            return False, "candidate output must be JSON"
        if not isinstance(observed, dict) or not isinstance(observed.get("steps"), dict):
            return False, "candidate output must contain a steps object"
        spec = expected if isinstance(expected, dict) else {}
        expected_steps = spec.get("steps")
        if not isinstance(expected_steps, list) or not expected_steps:
            return False, "invalid expected step contract"
        failures = []
        for item in expected_steps:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str) or "value" not in item:
                return False, "invalid expected step contract"
            name = item["name"]
            if name not in observed["steps"]:
                failures.append("missing step: " + name)
                continue
            try:
                actual_value = Decimal(str(observed["steps"][name]))
                expected_value = Decimal(str(item["value"]))
                allowed = Decimal(str(item.get("tolerance", 0)))
            except (InvalidOperation, TypeError, ValueError):
                failures.append("invalid numeric step: " + name)
                continue
            if not actual_value.is_finite() or not expected_value.is_finite() or not allowed.is_finite() or allowed < 0:
                failures.append("non-finite or invalid tolerance: " + name)
            elif abs(actual_value - expected_value) > allowed:
                failures.append("incorrect step: " + name)
        try:
            final_actual = Decimal(str(observed["final"]))
            final_expected = Decimal(str(spec["final"]))
            final_tolerance = Decimal(str(spec.get("final_tolerance", 0)))
        except (InvalidOperation, KeyError, TypeError, ValueError):
            return False, "missing or invalid final numeric answer"
        if not final_actual.is_finite() or not final_expected.is_finite() or not final_tolerance.is_finite() or final_tolerance < 0:
            failures.append("non-finite final answer or invalid final tolerance")
        elif abs(final_actual - final_expected) > final_tolerance:
            failures.append("incorrect final answer")
        return not failures, json.dumps({"failures": failures}, ensure_ascii=False)
    if method == "logic_entailment":
        try:
            observed = json.loads(actual)
            witness = _logic_counterexample(expected)
        except (json.JSONDecodeError, ValueError, SyntaxError) as error:
            return False, f"invalid logic output or specification: {error}"
        if not isinstance(observed, dict) or not isinstance(observed.get("entailed"), bool):
            return False, "candidate output must contain boolean entailed"
        expected_entailment = witness is None
        if observed["entailed"] is not expected_entailment:
            return False, "incorrect entailment result"
        candidate_witness = observed.get("counterexample", None)
        if expected_entailment:
            if candidate_witness is not None:
                return False, "counterexample must be null when entailment holds"
            return True, "bounded propositional entailment; no counterexample exists"
        if not isinstance(candidate_witness, dict):
            return False, "candidate must provide a counterexample assignment"
        variables = set(witness)
        if set(candidate_witness) != variables or any(type(value) is not bool for value in candidate_witness.values()):
            return False, "counterexample must assign every proposition exactly once"
        parsed = [_logic_tree(item)[0] for item in expected["premises"]]
        conclusion = _logic_tree(expected["conclusion"])[0]
        if not all(_logic_value(tree, candidate_witness) for tree in parsed):
            return False, "counterexample does not satisfy every premise"
        if _logic_value(conclusion, candidate_witness):
            return False, "counterexample does not falsify the conclusion"
        return True, "valid counterexample satisfies premises and falsifies conclusion"
    if method == "logic_proof":
        try:
            observed = json.loads(actual)
        except json.JSONDecodeError:
            return False, "candidate proof must be valid JSON"
        return _verify_logic_proof(expected, observed)
    if method == "predicate_proof":
        try:
            observed = json.loads(actual)
        except json.JSONDecodeError:
            return False, "candidate predicate proof must be valid JSON"
        return _verify_predicate_proof(expected, observed)
    if method == "predicate_entailment":
        try:
            observed = json.loads(actual)
            expected_entailment = _predicate_entails(expected)
        except (json.JSONDecodeError, ValueError, TypeError) as error:
            return False, f"invalid finite predicate model: {error}"
        if not isinstance(observed, dict) or not isinstance(observed.get("entailed"), bool):
            return False, "candidate output must contain boolean entailed"
        if observed["entailed"] is not expected_entailment:
            return False, "incorrect finite-model entailment result"
        candidate_model = observed.get("counterexample")
        if expected_entailment:
            if candidate_model is not None:
                return False, "counterexample must be null when the supplied interpretation satisfies the conclusion"
            return True, "finite-interpretation entailment; no countermodel required"
        if (not isinstance(candidate_model, dict)
                or not {"domain", "predicates"} <= set(candidate_model)
                or set(candidate_model) - {"domain", "predicates", "relations"}):
            return False, "non-entailment requires a counterexample with domain, predicates, and optional relations"
        try:
            countermodel_spec = {
                "domain": candidate_model["domain"],
                "predicates": candidate_model["predicates"],
                "relations": candidate_model.get("relations", {}),
                "relation_arities": expected.get("relation_arities", {}),
                "relation_properties": expected.get("relation_properties", {}),
                "relation_inverses": expected.get("relation_inverses", {}),
                "relation_compositions": expected.get("relation_compositions", []),
                "relation_inclusions": expected.get("relation_inclusions", []),
                "premises": expected["premises"],
                "conclusion": expected["conclusion"],
            }
            countermodel_valid = not _predicate_entails(countermodel_spec)
        except (ValueError, TypeError, KeyError) as error:
            return False, f"invalid predicate countermodel: {error}"
        if not countermodel_valid:
            return False, "countermodel must satisfy every premise and falsify the conclusion"
        return True, "valid finite countermodel satisfies premises and falsifies conclusion in the supplied signature"
    if method == "python_ast":
        try:
            tree = ast.parse(actual)
        except SyntaxError as error:
            return False, f"invalid Python syntax: {error.msg}"
        expected_spec = expected if isinstance(expected, dict) else {}
        function_names = {node.name for node in ast.walk(tree)
                          if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        missing_functions = sorted(set(expected_spec.get("required_function_names", [])) - function_names)
        missing_names = sorted(set(expected_spec.get("required_names", [])) - names)
        forbidden_imports = sorted(set(expected_spec.get("forbidden_imports", [])) & imported)
        passed = not (missing_functions or missing_names or forbidden_imports)
        detail = {"missing_function_names": missing_functions,
                  "missing_names": missing_names, "forbidden_imports": forbidden_imports}
        return passed, json.dumps(detail, ensure_ascii=False, sort_keys=True)
    if method == "code_tests":
        return None, "deferred: arbitrary code is never executed by this evaluator"
    return None, "not machine-verifiable"


def evaluate(taskbench_path: str | Path, predictions_path: str | Path | None = None,
             use_reference_answers: bool = False) -> dict:
    if predictions_path and use_reference_answers:
        raise ValueError("choose predictions or reference-answer sanity mode, not both")
    tasks = _load_jsonl(taskbench_path)
    if not tasks:
        raise ValueError("taskbench is empty")
    task_ids = []
    for index, task in enumerate(tasks, 1):
        metadata = task.get("metadata", {})
        task_id = metadata.get("id") if isinstance(metadata, dict) else None
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"task {index} has no non-empty metadata.id")
        if task_id in task_ids:
            raise ValueError(f"duplicate task id: {task_id}")
        task_ids.append(task_id)

    predictions = {}
    if predictions_path:
        for row in _load_jsonl(predictions_path):
            if not isinstance(row, dict):
                raise ValueError("each prediction must be an object")
            task_id, output = row.get("id"), row.get("output")
            if not isinstance(task_id, str) or not task_id.strip() or not isinstance(output, str):
                raise ValueError("each prediction needs a non-empty string id and string output")
            if task_id in predictions:
                raise ValueError(f"duplicate prediction id: {task_id}")
            predictions[task_id] = output
        unknown_ids = sorted(set(predictions) - set(task_ids))
        missing_ids = sorted(set(task_ids) - set(predictions))
        if unknown_ids:
            raise ValueError(f"predictions contain unknown task IDs: {unknown_ids}")
        if missing_ids:
            raise ValueError(f"predictions are missing task IDs: {missing_ids}")

    results = []
    seen_ids = set()
    for task in tasks:
        metadata = task.get("metadata", {})
        task_id = metadata.get("id")
        if not isinstance(task_id, str) or task_id in seen_ids:
            raise ValueError("task IDs must be unique non-empty strings")
        seen_ids.add(task_id)
        verification = task.get("verification", {})
        method = verification.get("method", "not_machine_verifiable")
        if predictions_path:
            actual = predictions.get(task_id)
        elif use_reference_answers:
            assistant = [m.get("content") for m in task.get("messages", [])
                         if m.get("role") == "assistant"]
            actual = assistant[0] if len(assistant) == 1 else None
        else:
            actual = None

        if actual is None:
            passed, detail = None, "no candidate output supplied"
        elif method == "not_machine_verifiable":
            passed, detail = None, "not machine-verifiable"
        else:
            passed, detail = _compare(method, verification.get("expected"), actual,
                                      verification.get("tolerance", 0.0))
        results.append({"id": task_id, "task_type": metadata.get("task_type"),
                        "method": method, "passed": passed, "detail": detail})

    supported = [item for item in results if item["passed"] is not None]
    passed_count = sum(item["passed"] is True for item in supported)
    failed_count = sum(item["passed"] is False for item in supported)
    skipped_count = len(results) - len(supported)
    return {
        "report_type": "architect_taskbench_deterministic_evaluation",
        "mode": "reference_answer_sanity_check" if use_reference_answers else
                ("candidate_predictions" if predictions_path else "no_predictions"),
        "total_tasks": len(results),
        "scored_tasks": len(supported),
        "passed": passed_count,
        "failed": failed_count,
        "skipped": skipped_count,
        "accuracy_on_scored_tasks": round(passed_count / len(supported), 6) if supported else None,
        "results": results,
        "limitations": [
            "Reference-answer sanity mode checks dataset consistency, not model capability or truth.",
            "exact_match, numeric_tolerance, numeric_steps, json_value, bounded logic_entailment, finite predicate_entailment and non-executing python_ast checks are supported.",
            "code_tests are deferred; python_ast checks syntax and declared structure only, and no arbitrary candidate code is executed.",
            "A passing result does not establish semantic quality, factuality, safety or production readiness.",
        ],
        "human_review_required": True,
        "automatic_quality_approval": False,
        "production_deployment_allowed": False,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taskbench", required=True)
    parser.add_argument("--predictions")
    parser.add_argument("--use-reference-answers", action="store_true")
    parser.add_argument("--output", default="reports/architect-taskbench-evaluation.json")
    args = parser.parse_args(argv)
    report = evaluate(args.taskbench, args.predictions, args.use_reference_answers)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
