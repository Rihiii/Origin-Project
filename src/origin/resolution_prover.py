"""Bounded propositional resolution proving with replayable refutation certificates.

The search proves entailment by refuting premises AND the negated conclusion.
It returns a concrete counterexample when entailment fails and never reports a
limit-exhausted search as a proof.
"""
from __future__ import annotations

import itertools
from collections.abc import Mapping
from typing import Any

from .truth_verification import (
    _FormulaParser,
    _canonical_digest,
    _eval_formula,
    _seal,
)


Literal = tuple[str, bool]
Clause = tuple[Literal, ...]
CNF = tuple[Clause, ...]
_FORMAT = "origin-resolution-certificate"


class _ResolutionLimit(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _literal_key(literal: Literal) -> tuple[str, bool]:
    return literal[0], literal[1]


def _clause_key(clause: Clause) -> tuple[tuple[str, bool], ...]:
    return tuple(_literal_key(literal) for literal in clause)


def _normalize_clause(
    literals: set[Literal] | tuple[Literal, ...],
) -> Clause | None:
    values = set(literals)
    for variable, positive in values:
        if (variable, not positive) in values:
            return None
    return tuple(sorted(values, key=_literal_key))


def _normalize_cnf(
    clauses: list[Clause] | tuple[Clause, ...],
    *,
    max_clauses: int,
    max_clause_width: int,
) -> CNF:
    unique: set[Clause] = set()
    for clause in clauses:
        normalized = _normalize_clause(clause)
        if normalized is None:
            continue
        if len(normalized) > max_clause_width:
            raise _ResolutionLimit("clause_width_limit_exceeded")
        if not normalized:
            return ((),)
        unique.add(normalized)
        if len(unique) > max_clauses:
            raise _ResolutionLimit("clause_limit_exceeded")
    return tuple(sorted(unique, key=_clause_key))


def _to_nnf(node: tuple[Any, ...], negated: bool = False) -> tuple[Any, ...]:
    operation = node[0]
    if operation == "constant":
        return ("constant", bool(node[1]) != negated)
    if operation == "variable":
        return ("literal", node[1], not negated)
    if operation == "not":
        return _to_nnf(node[1], not negated)
    if operation in {"and", "or"}:
        target = operation
        if negated:
            target = "or" if operation == "and" else "and"
        return (target, _to_nnf(node[1], negated), _to_nnf(node[2], negated))
    if operation == "implies":
        expanded = ("or", ("not", node[1]), node[2])
        return _to_nnf(expanded, negated)
    if operation == "iff":
        left, right = node[1], node[2]
        if not negated:
            expanded = (
                "and",
                ("or", ("not", left), right),
                ("or", ("not", right), left),
            )
        else:
            expanded = (
                "or",
                ("and", left, ("not", right)),
                ("and", ("not", left), right),
            )
        return _to_nnf(expanded)
    raise ValueError("unsupported propositional formula node")


def _cnf_from_nnf(
    node: tuple[Any, ...],
    *,
    max_clauses: int,
    max_clause_width: int,
) -> CNF:
    operation = node[0]
    if operation == "constant":
        return () if node[1] else ((),)
    if operation == "literal":
        return (((node[1], bool(node[2])),),)
    if operation == "and":
        return _normalize_cnf(
            list(_cnf_from_nnf(
                node[1], max_clauses=max_clauses,
                max_clause_width=max_clause_width,
            )) + list(_cnf_from_nnf(
                node[2], max_clauses=max_clauses,
                max_clause_width=max_clause_width,
            )),
            max_clauses=max_clauses,
            max_clause_width=max_clause_width,
        )
    if operation == "or":
        left = _cnf_from_nnf(
            node[1], max_clauses=max_clauses,
            max_clause_width=max_clause_width,
        )
        right = _cnf_from_nnf(
            node[2], max_clauses=max_clauses,
            max_clause_width=max_clause_width,
        )
        if not left or not right:
            return ()
        if len(left) * len(right) > max_clauses * 8:
            raise _ResolutionLimit("cnf_distribution_limit_exceeded")
        products: list[Clause] = []
        for left_clause in left:
            for right_clause in right:
                merged = _normalize_clause(set(left_clause) | set(right_clause))
                if merged is not None:
                    products.append(merged)
                if len(products) > max_clauses * 8:
                    raise _ResolutionLimit("cnf_distribution_limit_exceeded")
        return _normalize_cnf(
            products,
            max_clauses=max_clauses,
            max_clause_width=max_clause_width,
        )
    raise ValueError("formula is not in negation normal form")


def _clause_to_data(clause: Clause) -> list[list[Any]]:
    return [[variable, positive] for variable, positive in clause]


def _cnf_to_data(cnf: CNF) -> list[list[list[Any]]]:
    return [_clause_to_data(clause) for clause in cnf]


def _resolve_pair(left: Clause, right: Clause) -> list[tuple[str, Clause]]:
    left_set = set(left)
    right_set = set(right)
    variables = sorted({name for name, _ in left_set | right_set})
    results: list[tuple[str, Clause]] = []
    seen: set[Clause] = set()
    for variable in variables:
        if (variable, True) in left_set and (variable, False) in right_set:
            merged = (left_set - {(variable, True)}) | (right_set - {(variable, False)})
        elif (variable, False) in left_set and (variable, True) in right_set:
            merged = (left_set - {(variable, False)}) | (right_set - {(variable, True)})
        else:
            continue
        resolvent = _normalize_clause(merged)
        if resolvent is not None and resolvent not in seen:
            seen.add(resolvent)
            results.append((variable, resolvent))
    return results


class ResolutionProver:
    """Search bounded propositional entailments using classical resolution."""

    def __init__(
        self,
        *,
        max_variables: int = 12,
        max_formula_tokens: int = 256,
        max_clauses: int = 2048,
        max_clause_width: int = 128,
        max_resolution_steps: int = 10000,
        max_pair_checks: int = 250000,
    ) -> None:
        bounds = {
            "max_variables": (max_variables, 1, 16),
            "max_formula_tokens": (max_formula_tokens, 8, 1024),
            "max_clauses": (max_clauses, 1, 8192),
            "max_clause_width": (max_clause_width, 1, 512),
            "max_resolution_steps": (max_resolution_steps, 1, 100000),
            "max_pair_checks": (max_pair_checks, 1, 2000000),
        }
        for name, (value, lower, upper) in bounds.items():
            if (not isinstance(value, int) or isinstance(value, bool)
                    or not lower <= value <= upper):
                raise ValueError(f"{name} must be an integer from {lower} to {upper}")
        self.max_variables = max_variables
        self.max_formula_tokens = max_formula_tokens
        self.max_clauses = max_clauses
        self.max_clause_width = max_clause_width
        self.max_resolution_steps = max_resolution_steps
        self.max_pair_checks = max_pair_checks

    def _limits(self) -> dict[str, int]:
        return {
            "max_variables": self.max_variables,
            "max_formula_tokens": self.max_formula_tokens,
            "max_clauses": self.max_clauses,
            "max_clause_width": self.max_clause_width,
            "max_resolution_steps": self.max_resolution_steps,
            "max_pair_checks": self.max_pair_checks,
        }

    def _certificate(
        self,
        premises: list[str],
        conclusion: str,
        *,
        status: str,
        reason: str,
        variables: list[str] | None = None,
        input_clauses: list[list[list[Any]]] | None = None,
        derivations: list[dict[str, Any]] | None = None,
        pair_checks: int = 0,
        empty_clause_index: int | None = None,
        premises_consistent: bool | None = None,
        counterexample: dict[str, bool] | None = None,
        **details: Any,
    ) -> dict[str, Any]:
        return _seal({
            "format": _FORMAT,
            "version": 1,
            "method": "resolution_refutation",
            "premises": premises,
            "conclusion": conclusion,
            "limits": self._limits(),
            "status": status,
            "reason": reason,
            "variables": variables or [],
            "input_clauses": input_clauses or [],
            "derivations": derivations or [],
            "pair_checks": pair_checks,
            "empty_clause_index": empty_clause_index,
            "premises_consistent": premises_consistent,
            "counterexample": counterexample,
            **details,
        })

    def prove(
        self,
        premises: list[str] | tuple[str, ...],
        conclusion: str,
    ) -> dict[str, Any]:
        """Prove entailment, or return a concrete counterexample assignment.

        A proved result always includes a resolution refutation of premises
        AND NOT conclusion. Inconsistent premises are reported separately.
        """
        if (not isinstance(premises, (list, tuple)) or len(premises) > 64
                or any(not isinstance(item, str) for item in premises)):
            return self._certificate(
                [], conclusion if isinstance(conclusion, str) else "",
                status="unknown", reason="premises_must_be_at_most_64_formulas",
            )
        premise_text = list(premises)
        if not isinstance(conclusion, str) or not conclusion.strip():
            return self._certificate(
                premise_text, "", status="unknown",
                reason="conclusion_must_be_non_empty_text",
            )
        try:
            premise_parsers = [
                _FormulaParser(item, max_tokens=self.max_formula_tokens)
                for item in premise_text
            ]
            conclusion_parser = _FormulaParser(
                conclusion, max_tokens=self.max_formula_tokens
            )
            premise_asts = [parser.parse() for parser in premise_parsers]
            conclusion_ast = conclusion_parser.parse()
        except (TypeError, ValueError) as error:
            return self._certificate(
                premise_text, conclusion, status="unknown",
                reason="formula_parse_failed", detail=str(error)[:240],
            )

        variables = sorted(
            set().union(
                *(parser.variables for parser in premise_parsers),
                conclusion_parser.variables,
            )
        )
        if len(variables) > self.max_variables:
            return self._certificate(
                premise_text, conclusion, status="unknown",
                reason="variable_limit_exceeded", variables=variables,
                variable_count=len(variables),
            )

        premises_consistent = False
        counterexample: dict[str, bool] | None = None
        for values in itertools.product((False, True), repeat=len(variables)):
            assignment = dict(zip(variables, values))
            if all(_eval_formula(node, assignment) for node in premise_asts):
                premises_consistent = True
                if not _eval_formula(conclusion_ast, assignment):
                    counterexample = assignment
                    break

        if counterexample is not None:
            return self._certificate(
                premise_text, conclusion, status="disproved",
                reason="counterexample_assignment_found",
                variables=variables,
                premises_consistent=True,
                counterexample=counterexample,
            )

        try:
            clauses: list[Clause] = []
            for node in premise_asts:
                clauses.extend(_cnf_from_nnf(
                    _to_nnf(node),
                    max_clauses=self.max_clauses,
                    max_clause_width=self.max_clause_width,
                ))
                clauses = list(_normalize_cnf(
                    clauses, max_clauses=self.max_clauses,
                    max_clause_width=self.max_clause_width,
                ))
            clauses.extend(_cnf_from_nnf(
                _to_nnf(conclusion_ast, True),
                max_clauses=self.max_clauses,
                max_clause_width=self.max_clause_width,
            ))
            initial_cnf = _normalize_cnf(
                clauses,
                max_clauses=self.max_clauses,
                max_clause_width=self.max_clause_width,
            )
        except _ResolutionLimit as error:
            return self._certificate(
                premise_text, conclusion, status="unknown", reason=error.reason,
                variables=variables, premises_consistent=premises_consistent,
            )

        initial_data = _cnf_to_data(initial_cnf)
        all_clauses = list(initial_cnf)
        derivations: list[dict[str, Any]] = []
        empty_index = next(
            (index for index, clause in enumerate(all_clauses) if not clause), None
        )
        if empty_index is not None:
            status = "vacuously_proved" if not premises_consistent else "proved"
            return self._certificate(
                premise_text, conclusion, status=status,
                reason="initial_cnf_contains_empty_clause",
                variables=variables, input_clauses=initial_data,
                premises_consistent=premises_consistent,
                empty_clause_index=empty_index,
            )

        pair_checks = 0
        current_index = 0
        while current_index < len(all_clauses):
            for previous_index in range(current_index):
                pair_checks += 1
                if pair_checks > self.max_pair_checks:
                    return self._certificate(
                        premise_text, conclusion, status="unknown",
                        reason="resolution_pair_check_limit_exceeded",
                        variables=variables, input_clauses=initial_data,
                        derivations=derivations, pair_checks=pair_checks - 1,
                        premises_consistent=premises_consistent,
                    )
                resolvents = _resolve_pair(
                    all_clauses[previous_index], all_clauses[current_index]
                )
                for pivot, resolvent in resolvents:
                    if resolvent in all_clauses:
                        continue
                    if len(derivations) >= self.max_resolution_steps:
                        return self._certificate(
                            premise_text, conclusion, status="unknown",
                            reason="resolution_step_limit_exceeded",
                            variables=variables, input_clauses=initial_data,
                            derivations=derivations, pair_checks=pair_checks,
                            premises_consistent=premises_consistent,
                        )
                    if len(all_clauses) >= self.max_clauses:
                        return self._certificate(
                            premise_text, conclusion, status="unknown",
                            reason="clause_limit_exceeded",
                            variables=variables, input_clauses=initial_data,
                            derivations=derivations, pair_checks=pair_checks,
                            premises_consistent=premises_consistent,
                        )
                    index = len(all_clauses)
                    all_clauses.append(resolvent)
                    derivations.append({
                        "left": previous_index,
                        "right": current_index,
                        "pivot": pivot,
                        "clause": _clause_to_data(resolvent),
                    })
                    if not resolvent:
                        status = "vacuously_proved" if not premises_consistent else "proved"
                        return self._certificate(
                            premise_text, conclusion, status=status,
                            reason="empty_clause_derived",
                            variables=variables, input_clauses=initial_data,
                            derivations=derivations, pair_checks=pair_checks,
                            premises_consistent=premises_consistent,
                            empty_clause_index=index,
                        )
            current_index += 1

        return self._certificate(
            premise_text, conclusion, status="unknown",
            reason="resolution_saturated_without_empty_clause_or_counterexample",
            variables=variables, input_clauses=initial_data,
            derivations=derivations, pair_checks=pair_checks,
            premises_consistent=premises_consistent,
        )


def verify_resolution_certificate(certificate: Mapping[str, Any]) -> bool:
    """Independently check a countermodel or replay each resolution inference.

    For successful proofs, the verifier also compares the input CNF with a
    fresh conversion and exhaustively checks that it is equivalent to the
    original premises AND NOT conclusion over the bounded variable set.
    """
    try:
        if not isinstance(certificate, Mapping):
            return False
        payload = {
            key: value for key, value in certificate.items()
            if key != "certificate_sha256"
        }
        if certificate.get("format") != _FORMAT:
            return False
        if certificate.get("certificate_sha256") != _canonical_digest(payload):
            return False
        limits = payload["limits"]
        if not isinstance(limits, Mapping):
            return False
        prover = ResolutionProver(**dict(limits))
        premises = payload["premises"]
        conclusion = payload["conclusion"]
        status = payload["status"]

        # A bounded/invalid result is never accepted as a proof. Re-run it to
        # confirm that the reported reason and limits are reproducible.
        if status == "unknown":
            replay = prover.prove(premises, conclusion)
            return replay == dict(certificate)

        expected_keys = {
            "format", "version", "method", "premises", "conclusion", "limits",
            "status", "reason", "variables", "input_clauses", "derivations",
            "pair_checks", "empty_clause_index", "premises_consistent",
            "counterexample", "certificate_sha256",
        }
        if set(certificate) != expected_keys:
            return False
        if (payload["version"] != 1
                or payload["method"] != "resolution_refutation"
                or not isinstance(premises, list)
                or len(premises) > 64
                or any(not isinstance(item, str) for item in premises)
                or not isinstance(conclusion, str)
                or not conclusion.strip()):
            return False

        premise_parsers = [
            _FormulaParser(item, max_tokens=prover.max_formula_tokens)
            for item in premises
        ]
        conclusion_parser = _FormulaParser(
            conclusion, max_tokens=prover.max_formula_tokens
        )
        premise_asts = [parser.parse() for parser in premise_parsers]
        conclusion_ast = conclusion_parser.parse()
        variables = sorted(
            set().union(
                *(parser.variables for parser in premise_parsers),
                conclusion_parser.variables,
            )
        )
        if (len(variables) > prover.max_variables
                or payload["variables"] != variables):
            return False

        premise_consistent = False
        first_counterexample: dict[str, bool] | None = None
        for values in itertools.product((False, True), repeat=len(variables)):
            assignment = dict(zip(variables, values))
            if all(_eval_formula(node, assignment) for node in premise_asts):
                premise_consistent = True
                if not _eval_formula(conclusion_ast, assignment):
                    first_counterexample = assignment
                    break

        if status == "disproved":
            witness = payload["counterexample"]
            if (payload["reason"] != "counterexample_assignment_found"
                    or payload["premises_consistent"] is not True
                    or not isinstance(witness, Mapping)
                    or set(witness) != set(variables)
                    or any(not isinstance(value, bool) for value in witness.values())
                    or not all(_eval_formula(node, witness) for node in premise_asts)
                    or _eval_formula(conclusion_ast, witness)
                    or payload["input_clauses"] != []
                    or payload["derivations"] != []
                    or payload["pair_checks"] != 0
                    or payload["empty_clause_index"] is not None):
                return False
            return first_counterexample is not None

        if status not in {"proved", "vacuously_proved"}:
            return False
        if (payload["premises_consistent"] is not premise_consistent
                or payload["counterexample"] is not None
                or first_counterexample is not None
                or status != ("proved" if premise_consistent else "vacuously_proved")):
            return False

        # Rebuild the input clauses, then independently validate their meaning
        # against the original formulas over every bounded truth assignment.
        clauses: list[Clause] = []
        for node in premise_asts:
            clauses.extend(_cnf_from_nnf(
                _to_nnf(node),
                max_clauses=prover.max_clauses,
                max_clause_width=prover.max_clause_width,
            ))
            clauses = list(_normalize_cnf(
                clauses,
                max_clauses=prover.max_clauses,
                max_clause_width=prover.max_clause_width,
            ))
        clauses.extend(_cnf_from_nnf(
            _to_nnf(conclusion_ast, True),
            max_clauses=prover.max_clauses,
            max_clause_width=prover.max_clause_width,
        ))
        initial_cnf = _normalize_cnf(
            clauses,
            max_clauses=prover.max_clauses,
            max_clause_width=prover.max_clause_width,
        )
        if payload["input_clauses"] != _cnf_to_data(initial_cnf):
            return False
        for values in itertools.product((False, True), repeat=len(variables)):
            assignment = dict(zip(variables, values))
            source_value = (
                all(_eval_formula(node, assignment) for node in premise_asts)
                and not _eval_formula(conclusion_ast, assignment)
            )
            cnf_value = all(
                any(assignment[name] == positive for name, positive in clause)
                for clause in initial_cnf
            )
            if source_value != cnf_value:
                return False

        if (not isinstance(payload["derivations"], list)
                or len(payload["derivations"]) > prover.max_resolution_steps
                or len(initial_cnf) + len(payload["derivations"]) > prover.max_clauses):
            return False
        all_clauses = list(initial_cnf)
        used_pairs: set[tuple[int, int]] = set()
        for derivation in payload["derivations"]:
            if (not isinstance(derivation, Mapping)
                    or set(derivation) != {"left", "right", "pivot", "clause"}):
                return False
            left_index = derivation["left"]
            right_index = derivation["right"]
            pivot = derivation["pivot"]
            if (not isinstance(left_index, int) or isinstance(left_index, bool)
                    or not isinstance(right_index, int) or isinstance(right_index, bool)
                    or not 0 <= left_index < right_index < len(all_clauses)
                    or not isinstance(pivot, str)):
                return False
            matching = [
                clause for variable, clause in _resolve_pair(
                    all_clauses[left_index], all_clauses[right_index]
                )
                if variable == pivot
            ]
            if len(matching) != 1:
                return False
            resolvent = matching[0]
            if (derivation["clause"] != _clause_to_data(resolvent)
                    or resolvent in all_clauses):
                return False
            used_pairs.add((left_index, right_index))
            all_clauses.append(resolvent)

        empty_index = payload["empty_clause_index"]
        if (not isinstance(empty_index, int) or isinstance(empty_index, bool)
                or not 0 <= empty_index < len(all_clauses)
                or all_clauses[empty_index] != ()
                or empty_index != len(all_clauses) - 1):
            return False
        if initial_cnf and not initial_cnf[0] and len(initial_cnf) == 1:
            if (payload["reason"] != "initial_cnf_contains_empty_clause"
                    or payload["derivations"]
                    or empty_index != 0):
                return False
        elif (payload["reason"] != "empty_clause_derived"
                or not payload["derivations"]
                or payload["derivations"][-1]["clause"] != []):
            return False

        pair_checks = payload["pair_checks"]
        if (not isinstance(pair_checks, int) or isinstance(pair_checks, bool)
                or len(used_pairs) > pair_checks
                or not 0 <= pair_checks <= prover.max_pair_checks):
            return False
        return True
    except (KeyError, TypeError, ValueError, OverflowError, _ResolutionLimit):
        return False

__all__ = ["ResolutionProver", "verify_resolution_certificate"]
