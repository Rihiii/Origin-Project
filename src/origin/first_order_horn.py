"""Bounded first-order Horn-clause resolution with occurs-check unification.

Terms are explicit JSON objects: {"var": "x"}, {"const": "socrates"},
or {"fun": "parent", "args": [{"var": "x"}]}. Atoms are
{"predicate": "Human", "terms": [...]}; clauses have a head and body.
The engine reports only successful SLD derivations as proofs. Exhausted
resource bounds and failed bounded searches remain unknown.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from .truth_verification import _canonical_digest, _seal

_FORMAT = "origin-first-order-horn-certificate"


class _SearchLimit(Exception):
    pass


def _validate_term(term: Any, depth: int = 0) -> None:
    if depth > 32 or not isinstance(term, Mapping):
        raise ValueError("term_must_be_a_bounded_term_object")
    keys = set(term)
    if keys == {"var"} or keys == {"const"}:
        value = term[next(iter(keys))]
        if not isinstance(value, str) or not value or len(value) > 80:
            raise ValueError("term_symbol_must_be_non_empty_text")
        return
    if keys == {"fun", "args"}:
        if (not isinstance(term["fun"], str) or not term["fun"]
                or len(term["fun"]) > 80 or not isinstance(term["args"], list)
                or len(term["args"]) > 16):
            raise ValueError("invalid_function_term")
        for child in term["args"]:
            _validate_term(child, depth + 1)
        return
    raise ValueError("term_must_be_var_const_or_fun")


def _validate_atom(atom: Any) -> None:
    if not isinstance(atom, Mapping) or set(atom) != {"predicate", "terms"}:
        raise ValueError("atom_must_contain_predicate_and_terms")
    if (not isinstance(atom["predicate"], str) or not atom["predicate"]
            or len(atom["predicate"]) > 80 or not isinstance(atom["terms"], list)
            or len(atom["terms"]) > 16):
        raise ValueError("invalid_atom")
    for term in atom["terms"]:
        _validate_term(term)


def _walk(term: dict[str, Any], substitution: dict[str, Any]) -> dict[str, Any]:
    if "var" not in term:
        if "fun" in term:
            return {"fun": term["fun"], "args": [_walk(arg, substitution) for arg in term["args"]]}
        return dict(term)
    name = term["var"]
    if name not in substitution:
        return dict(term)
    resolved = _walk(substitution[name], substitution)
    return resolved


def _occurs(variable: str, term: dict[str, Any], substitution: dict[str, Any]) -> bool:
    resolved = _walk(term, substitution)
    if "var" in resolved:
        return resolved["var"] == variable
    if "fun" in resolved:
        return any(_occurs(variable, child, substitution) for child in resolved["args"])
    return False


def _unify_terms(left: dict[str, Any], right: dict[str, Any],
                 substitution: dict[str, Any]) -> bool:
    left = _walk(left, substitution)
    right = _walk(right, substitution)
    if left == right:
        return True
    if "var" in left:
        name = left["var"]
        if _occurs(name, right, substitution):
            return False
        substitution[name] = right
        return True
    if "var" in right:
        name = right["var"]
        if _occurs(name, left, substitution):
            return False
        substitution[name] = left
        return True
    if "const" in left or "const" in right:
        return left == right
    if left.get("fun") != right.get("fun") or len(left.get("args", [])) != len(right.get("args", [])):
        return False
    return all(_unify_terms(a, b, substitution)
               for a, b in zip(left["args"], right["args"]))


def _unify_atoms(left: dict[str, Any], right: dict[str, Any],
                 substitution: dict[str, Any]) -> bool:
    if (left["predicate"] != right["predicate"]
            or len(left["terms"]) != len(right["terms"])):
        return False
    snapshot = dict(substitution)
    for a, b in zip(left["terms"], right["terms"]):
        if not _unify_terms(a, b, substitution):
            substitution.clear()
            substitution.update(snapshot)
            return False
    return True


def _substitute_atom(atom: dict[str, Any], substitution: dict[str, Any]) -> dict[str, Any]:
    return {"predicate": atom["predicate"],
            "terms": [_walk(term, substitution) for term in atom["terms"]]}


def _variables(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        if set(value) == {"var"}:
            found.add(value["var"])
        else:
            for child in value.values():
                found.update(_variables(child))
    elif isinstance(value, list):
        for child in value:
            found.update(_variables(child))
    return found


def _freshen(clause: dict[str, Any], serial: int, reserved: set[str]) -> dict[str, Any]:
    mapping: dict[str, str] = {}
    for name in sorted(_variables(clause)):
        candidate = f"__origin_clause{serial}_{name}"
        while candidate in reserved:
            candidate += "_"
        mapping[name] = candidate
        reserved.add(candidate)
    def replace(value: Any) -> Any:
        if isinstance(value, Mapping):
            if set(value) == {"var"}:
                return {"var": mapping[value["var"]]}
            return {key: replace(child) for key, child in value.items()}
        if isinstance(value, list):
            return [replace(child) for child in value]
        return value
    return replace(clause)


class FirstOrderHornProver:
    """Depth-first SLD resolution over bounded, function-bearing Horn clauses."""

    def __init__(self, *, max_steps: int = 2000, max_depth: int = 64,
                 max_clauses: int = 256, max_answers: int = 16) -> None:
        bounds = {"max_steps": (max_steps, 1, 20000),
                  "max_depth": (max_depth, 1, 256),
                  "max_clauses": (max_clauses, 1, 2048),
                  "max_answers": (max_answers, 1, 128)}
        for name, (value, low, high) in bounds.items():
            if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
                raise ValueError(f"{name}_out_of_range")
        self.limits = {"max_steps": max_steps, "max_depth": max_depth,
                       "max_clauses": max_clauses, "max_answers": max_answers}

    def prove(self, clauses: list[Mapping[str, Any]], query: Mapping[str, Any]) -> dict[str, Any]:
        source_clauses = copy.deepcopy(clauses) if isinstance(clauses, list) else clauses
        base = {"format": _FORMAT, "version": 1, "method": "sld_resolution",
                "clauses": source_clauses, "query": copy.deepcopy(query),
                "limits": dict(self.limits)}
        try:
            if not isinstance(clauses, list) or len(clauses) > self.limits["max_clauses"]:
                raise ValueError("clause_list_limit_exceeded")
            for clause in clauses:
                if not isinstance(clause, Mapping) or set(clause) != {"head", "body"}:
                    raise ValueError("clause_must_contain_head_and_body")
                _validate_atom(clause["head"])
                if not isinstance(clause["body"], list) or len(clause["body"]) > 32:
                    raise ValueError("clause_body_must_be_a_bounded_list")
                for atom in clause["body"]:
                    _validate_atom(atom)
            _validate_atom(query)
        except (TypeError, ValueError) as error:
            return _seal({**base, "status": "unknown", "reason": str(error),
                          "steps": 0, "proof": [], "answers": []})

        steps = 0
        proof: list[dict[str, Any]] = []
        answers: list[dict[str, Any]] = []
        query_variables = sorted(_variables(query))
        reserved_variables = set(query_variables)
        for source_clause in clauses:
            reserved_variables.update(_variables(source_clause))
        exhausted = False

        def search(goals: list[dict[str, Any]], subst: dict[str, Any],
                   depth: int, path: list[dict[str, Any]]) -> None:
            nonlocal steps, exhausted
            if len(answers) >= self.limits["max_answers"]:
                exhausted = True
                return
            if depth > self.limits["max_depth"]:
                exhausted = True
                return
            if not goals:
                answer = {name: _walk({"var": name}, subst) for name in query_variables}
                if answer not in answers:
                    answers.append(answer)
                    proof.append({"steps": path})
                return
            selected = _substitute_atom(goals[0], subst)
            for index, original in enumerate(clauses):
                steps += 1
                if steps > self.limits["max_steps"]:
                    exhausted = True
                    raise _SearchLimit()
                fresh = _freshen(dict(original), steps, reserved_variables)
                local = dict(subst)
                if not _unify_atoms(selected, fresh["head"], local):
                    continue
                next_goals = fresh["body"] + goals[1:]
                entry = {"clause_index": index,
                         "goal": selected,
                         "head": _substitute_atom(fresh["head"], local),
                         "remaining_goals": [_substitute_atom(g, local) for g in next_goals]}
                search(next_goals, local, depth + 1, path + [entry])
                if exhausted and steps >= self.limits["max_steps"]:
                    return

        try:
            search([dict(query)], {}, 0, [])
        except (_SearchLimit, RecursionError):
            exhausted = True
        if answers:
            status, reason = "proved", "sld_refutation_found"
        elif exhausted:
            status, reason = "unknown", "search_limit_exceeded"
        else:
            status, reason = "unknown", "no_sld_refutation_found_within_fragment"
        return _seal({**base, "status": status, "reason": reason,
                      "steps": min(steps, self.limits["max_steps"]),
                      "proof": proof, "answers": answers})


def verify_first_order_horn_certificate(certificate: Mapping[str, Any]) -> bool:
    """Replay the bounded search and compare every certificate field."""
    try:
        if not isinstance(certificate, Mapping):
            return False
        payload = {key: value for key, value in certificate.items()
                   if key != "certificate_sha256"}
        if certificate.get("format") != _FORMAT:
            return False
        if certificate.get("certificate_sha256") != _canonical_digest(payload):
            return False
        replay = FirstOrderHornProver(**dict(payload["limits"])).prove(
            payload["clauses"], payload["query"])
        return replay == dict(certificate)
    except (KeyError, TypeError, ValueError, RecursionError):
        return False
