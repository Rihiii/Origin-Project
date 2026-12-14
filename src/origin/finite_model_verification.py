"""Finite-model semantics for a bounded first-order logic fragment.

The verifier evaluates closed quantified formulas in one explicitly supplied
finite structure. A successful result is scoped to that structure; it is not
a proof of validity in every model or a claim about the real world.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from .truth_verification import _canonical_digest, _seal


_TOKEN = re.compile(
    r"\s*(<->|->|!=|==|≠|∀|∃|[()!,.\[\]&|=<>]|"
    r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+)"
)
_RESERVED = {
    "and", "or", "not", "implies", "iff", "forall", "exists", "true", "false"
}
_COMPARISONS = {"=": "eq", "==": "eq", "!=": "ne", "≠": "ne"}


def _is_name(token: str) -> bool:
    return re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token) is not None


class _FiniteFormulaParser:
    """Parse quantified predicate formulas with bounded propositional connectives."""

    def __init__(self, formula: str, *, max_tokens: int) -> None:
        if not isinstance(formula, str) or not formula.strip():
            raise ValueError("formula_must_be_non_empty_text")
        if len(formula) > 2048:
            raise ValueError("formula_character_limit_exceeded")
        self.tokens: list[str] = []
        position = 0
        while position < len(formula):
            if not formula[position:].strip():
                break
            match = _TOKEN.match(formula, position)
            if match is None:
                raise ValueError(f"unsupported_token_at_character_{position + 1}")
            self.tokens.append(match.group(1))
            if len(self.tokens) > max_tokens:
                raise ValueError("formula_token_limit_exceeded")
            position = match.end()
        self.index = 0

    def _peek(self) -> str | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def _take(self) -> str:
        token = self._peek()
        if token is None:
            raise ValueError("unexpected_end_of_formula")
        self.index += 1
        return token

    def _accept(self, *options: str) -> str | None:
        token = self._peek()
        if token is not None and token.casefold() in options:
            self.index += 1
            return token.casefold()
        return None

    def parse(self) -> tuple[Any, ...]:
        if not self.tokens:
            raise ValueError("formula_must_contain_tokens")
        node = self._parse_iff()
        if self._peek() is not None:
            raise ValueError(f"unexpected_token:{self._peek()}")
        return node

    def _parse_iff(self) -> tuple[Any, ...]:
        node = self._parse_implication()
        while self._accept("<->", "iff") is not None:
            node = ("iff", node, self._parse_implication())
        return node

    def _parse_implication(self) -> tuple[Any, ...]:
        node = self._parse_or()
        if self._accept("->", "implies") is not None:
            return ("implies", node, self._parse_implication())
        return node

    def _parse_or(self) -> tuple[Any, ...]:
        node = self._parse_and()
        while self._accept("|", "or") is not None:
            node = ("or", node, self._parse_and())
        return node

    def _parse_and(self) -> tuple[Any, ...]:
        node = self._parse_unary()
        while self._accept("&", "and") is not None:
            node = ("and", node, self._parse_unary())
        return node

    def _parse_unary(self) -> tuple[Any, ...]:
        if self._accept("!", "~", "not") is not None:
            return ("not", self._parse_unary())

        token = self._peek()
        lowered = token.casefold() if token is not None else ""
        if lowered in {"forall", "exists", "∀", "∃"}:
            quantifier = self._take().casefold()
            variable = self._take()
            if not _is_name(variable) or variable.casefold() in _RESERVED:
                raise ValueError("quantifier_requires_a_valid_variable_name")
            if self._accept(".") is None:
                raise ValueError("quantifier_requires_a_period")
            kind = "forall" if quantifier in {"forall", "∀"} else "exists"
            return (kind, variable, self._parse_iff())

        if self._accept("(") is not None:
            node = self._parse_iff()
            if self._accept(")") is None:
                raise ValueError("missing_closing_parenthesis")
            return node
        return self._parse_atom()

    def _parse_term(self) -> tuple[str, Any]:
        token = self._take()
        if token.isdigit():
            return ("integer", int(token))
        if not _is_name(token) or token.casefold() in _RESERVED:
            raise ValueError(f"invalid_term:{token}")
        return ("name", token)

    def _parse_atom(self) -> tuple[Any, ...]:
        left = self._parse_term()
        token = self._peek()
        if token == "(":
            if left[0] != "name":
                raise ValueError("predicate_name_must_be_an_identifier")
            self._take()
            arguments = [self._parse_term()]
            while self._accept(",") is not None:
                arguments.append(self._parse_term())
            if self._accept(")") is None:
                raise ValueError("predicate_call_requires_closing_parenthesis")
            return ("predicate", left[1], tuple(arguments))

        comparison = _COMPARISONS.get(token or "")
        if comparison is not None:
            self._take()
            return (comparison, left, self._parse_term())
        raise ValueError("expected_predicate_or_equality_atom")


def _safe_json(value: Any) -> Any:
    try:
        return json.loads(json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ))
    except (TypeError, ValueError, OverflowError):
        return None


def _valid_domain_value(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, str):
        return bool(value) and len(value) <= 128
    return isinstance(value, int) and -(2 ** 63) <= value <= 2 ** 63 - 1


def _same_value(left: Any, right: Any) -> bool:
    return type(left) is type(right) and left == right


def _normalize_structure(
    structure: Any, *, max_domain_size: int, max_predicate_arity: int
) -> tuple[dict[str, Any], dict[str, set[tuple[Any, ...]]]]:
    if not isinstance(structure, Mapping):
        raise ValueError("structure_must_be_a_mapping")
    domain = structure.get("domain")
    if not isinstance(domain, list) or not domain:
        raise ValueError("domain_must_be_a_non_empty_list")
    if len(domain) > max_domain_size:
        raise ValueError("domain_size_limit_exceeded")
    if any(not _valid_domain_value(value) for value in domain):
        raise ValueError("domain_values_must_be_bounded_strings_or_integers")
    for index, value in enumerate(domain):
        if any(_same_value(value, previous) for previous in domain[:index]):
            raise ValueError("domain_values_must_be_unique")

    constants_input = structure.get("constants", {})
    if not isinstance(constants_input, Mapping):
        raise ValueError("constants_must_be_a_mapping")
    constants: dict[str, Any] = {}
    for name, value in constants_input.items():
        if (not isinstance(name, str) or not _is_name(name)
                or name.casefold() in _RESERVED):
            raise ValueError("constant_names_must_be_identifiers")
        if not _valid_domain_value(value) or not any(
            _same_value(value, item) for item in domain
        ):
            raise ValueError(f"constant_outside_domain:{name}")
        constants[name] = value

    predicates_input = structure.get("predicates", {})
    if not isinstance(predicates_input, Mapping):
        raise ValueError("predicates_must_be_a_mapping")
    normalized_predicates: dict[str, Any] = {}
    relations: dict[str, set[tuple[Any, ...]]] = {}
    for name, definition in predicates_input.items():
        if (not isinstance(name, str) or not _is_name(name)
                or name.casefold() in _RESERVED):
            raise ValueError("predicate_names_must_be_identifiers")
        if not isinstance(definition, Mapping):
            raise ValueError(f"predicate_definition_must_be_a_mapping:{name}")
        arity = definition.get("arity")
        tuples = definition.get("tuples")
        if (not isinstance(arity, int) or isinstance(arity, bool)
                or not 1 <= arity <= max_predicate_arity):
            raise ValueError(f"invalid_predicate_arity:{name}")
        if not isinstance(tuples, list):
            raise ValueError(f"predicate_tuples_must_be_a_list:{name}")
        relation: set[tuple[Any, ...]] = set()
        for row in tuples:
            if not isinstance(row, (list, tuple)) or len(row) != arity:
                raise ValueError(f"predicate_tuple_arity_mismatch:{name}")
            if any(
                not _valid_domain_value(value)
                or not any(_same_value(value, item) for item in domain)
                for value in row
            ):
                raise ValueError(f"predicate_tuple_value_outside_domain:{name}")
            relation.add(tuple(row))
        ordered_rows = sorted(
            (list(row) for row in relation),
            key=lambda row: json.dumps(row, ensure_ascii=False, separators=(",", ":")),
        )
        normalized_predicates[name] = {
            "arity": arity,
            "tuples": ordered_rows,
        }
        relations[name] = relation

    normalized = {
        "domain": list(domain),
        "constants": dict(sorted(constants.items())),
        "predicates": dict(sorted(normalized_predicates.items())),
    }
    return normalized, relations


class _EvaluationLimit(Exception):
    pass


class FiniteModelVerificationEngine:
    """Evaluate closed first-order formulas in an explicit finite structure."""

    def __init__(
        self,
        *,
        max_domain_size: int = 16,
        max_formula_tokens: int = 256,
        max_evaluation_steps: int = 50000,
        max_predicate_arity: int = 8,
        max_trace_events: int = 128,
    ) -> None:
        limits = (
            ("max_domain_size", max_domain_size, 1, 64),
            ("max_formula_tokens", max_formula_tokens, 16, 512),
            ("max_evaluation_steps", max_evaluation_steps, 32, 250000),
            ("max_predicate_arity", max_predicate_arity, 1, 16),
            ("max_trace_events", max_trace_events, 1, 512),
        )
        for name, value, minimum, maximum in limits:
            if (not isinstance(value, int) or isinstance(value, bool)
                    or not minimum <= value <= maximum):
                raise ValueError(
                    f"{name} must be an integer from {minimum} to {maximum}"
                )
        self.max_domain_size = max_domain_size
        self.max_formula_tokens = max_formula_tokens
        self.max_evaluation_steps = max_evaluation_steps
        self.max_predicate_arity = max_predicate_arity
        self.max_trace_events = max_trace_events

    def verify_formula(self, formula: str, structure: Mapping[str, Any]) -> dict[str, Any]:
        """Check one closed formula; success is scoped to the supplied finite model."""
        safe_structure = _safe_json(structure)
        base = {
            "format": "origin-finite-model-certificate",
            "version": 1,
            "method": "bounded_finite_structure_semantics",
            "proof_scope": "explicit_finite_structure_only",
            "formula": formula if isinstance(formula, str) else None,
            "structure": safe_structure,
            "limits": {
                "max_domain_size": self.max_domain_size,
                "max_formula_tokens": self.max_formula_tokens,
                "max_evaluation_steps": self.max_evaluation_steps,
                "max_predicate_arity": self.max_predicate_arity,
                "max_trace_events": self.max_trace_events,
            },
        }
        if not isinstance(formula, str) or not formula.strip():
            return _seal({**base, "status": "unknown", "reason": "formula_must_be_text"})
        try:
            normalized, relations = _normalize_structure(
                structure,
                max_domain_size=self.max_domain_size,
                max_predicate_arity=self.max_predicate_arity,
            )
            base["structure"] = normalized
            parser = _FiniteFormulaParser(
                formula, max_tokens=self.max_formula_tokens
            )
            tree = parser.parse()
        except (TypeError, ValueError) as error:
            return _seal({**base, "status": "unknown", "reason": str(error)[:240]})

        domain = normalized["domain"]
        constants = normalized["constants"]
        steps = 0
        quantifier_trace: list[dict[str, Any]] = []
        trace_truncated = False

        def record(event: dict[str, Any]) -> None:
            nonlocal trace_truncated
            if len(quantifier_trace) < self.max_trace_events:
                quantifier_trace.append(event)
            else:
                trace_truncated = True

        def resolve(term: tuple[str, Any], environment: Mapping[str, Any]) -> Any:
            kind, value = term
            if kind == "integer":
                if not any(_same_value(value, item) for item in domain):
                    raise ValueError(f"integer_term_outside_domain:{value}")
                return value
            if value in environment:
                return environment[value]
            if value in constants:
                return constants[value]
            raise ValueError(f"unbound_variable_or_unknown_constant:{value}")

        def evaluate(node: tuple[Any, ...], environment: Mapping[str, Any]) -> bool:
            nonlocal steps
            steps += 1
            if steps > self.max_evaluation_steps:
                raise _EvaluationLimit("evaluation_step_limit_exceeded")
            operation = node[0]

            if operation == "predicate":
                name, terms = node[1], node[2]
                definition = normalized["predicates"].get(name)
                if definition is None:
                    raise ValueError(f"predicate_not_interpreted:{name}")
                if definition["arity"] != len(terms):
                    raise ValueError(f"predicate_arity_mismatch:{name}")
                arguments = tuple(resolve(term, environment) for term in terms)
                return arguments in relations[name]

            if operation in {"eq", "ne"}:
                left = resolve(node[1], environment)
                right = resolve(node[2], environment)
                equal = _same_value(left, right)
                return equal if operation == "eq" else not equal

            if operation == "not":
                return not evaluate(node[1], environment)
            if operation == "and":
                return evaluate(node[1], environment) and evaluate(node[2], environment)
            if operation == "or":
                return evaluate(node[1], environment) or evaluate(node[2], environment)
            if operation == "implies":
                return not evaluate(node[1], environment) or evaluate(node[2], environment)
            if operation == "iff":
                return evaluate(node[1], environment) == evaluate(node[2], environment)

            if operation in {"forall", "exists"}:
                variable, body = node[1], node[2]
                checked = 0
                if operation == "forall":
                    for value in domain:
                        nested = dict(environment)
                        nested[variable] = value
                        outcome = evaluate(body, nested)
                        checked += 1
                        if not outcome:
                            record({
                                "quantifier": "forall",
                                "variable": variable,
                                "result": False,
                                "values_checked": checked,
                                "counterexample": value,
                            })
                            return False
                    record({
                        "quantifier": "forall",
                        "variable": variable,
                        "result": True,
                        "values_checked": checked,
                    })
                    return True

                for value in domain:
                    nested = dict(environment)
                    nested[variable] = value
                    if evaluate(body, nested):
                        checked += 1
                        record({
                            "quantifier": "exists",
                            "variable": variable,
                            "result": True,
                            "values_checked": checked,
                            "witness": value,
                        })
                        return True
                    checked += 1
                record({
                    "quantifier": "exists",
                    "variable": variable,
                    "result": False,
                    "values_checked": checked,
                })
                return False

            raise ValueError("unknown_internal_formula_operation")

        try:
            truth_value = evaluate(tree, {})
        except _EvaluationLimit as error:
            return _seal({
                **base,
                "status": "unknown",
                "reason": str(error),
                "evaluation_steps": steps,
                "quantifier_trace": quantifier_trace,
                "trace_truncated": trace_truncated,
            })
        except (TypeError, ValueError, KeyError, RecursionError) as error:
            return _seal({
                **base,
                "status": "unknown",
                "reason": str(error)[:240],
                "evaluation_steps": steps,
                "quantifier_trace": quantifier_trace,
                "trace_truncated": trace_truncated,
            })

        return _seal({
            **base,
            "status": "verified_in_model" if truth_value else "disproved_in_model",
            "truth_value": truth_value,
            "domain_size": len(domain),
            "evaluation_steps": steps,
            "quantifier_trace": quantifier_trace,
            "trace_truncated": trace_truncated,
        })


def verify_finite_model_certificate(certificate: Mapping[str, Any]) -> bool:
    """Replay a finite-model certificate and compare every recorded field."""
    try:
        if not isinstance(certificate, Mapping):
            return False
        payload = {
            key: value for key, value in certificate.items()
            if key != "certificate_sha256"
        }
        if certificate.get("format") != "origin-finite-model-certificate":
            return False
        if certificate.get("certificate_sha256") != _canonical_digest(payload):
            return False
        limits = certificate["limits"]
        engine = FiniteModelVerificationEngine(**limits)
        replay = engine.verify_formula(
            certificate["formula"], certificate["structure"]
        )
        return replay == dict(certificate)
    except (KeyError, TypeError, ValueError):
        return False


__all__ = [
    "FiniteModelVerificationEngine",
    "verify_finite_model_certificate",
]
