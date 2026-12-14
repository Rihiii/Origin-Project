"""Bounded formal verification for a deliberately small, explicit logic subset.

This module verifies only claims expressed in its supported formal languages.
It never treats model confidence, prose, or an opaque evidence string as proof.
Certificates are deterministic and replayable; their hashes detect accidental
changes but are not digital signatures or proof of the source's authenticity.
"""
from __future__ import annotations

import ast
import hashlib
import itertools
import json
import operator
import re
from collections.abc import Callable, Mapping
from fractions import Fraction
from typing import Any


_TOKEN = re.compile(r"\s*(<->|->|[()!~&|]|[A-Za-z_][A-Za-z0-9_]*)")
_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_COMPARISONS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def _canonical_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _seal(payload: dict[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    result["certificate_sha256"] = _canonical_digest(payload)
    return result


class _FormulaParser:
    """Recursive-descent parser for !, &, |, -> and <-> propositional logic."""

    def __init__(self, formula: str, *, max_tokens: int = 256) -> None:
        if not isinstance(formula, str) or not formula.strip():
            raise ValueError("formula must be non-empty text")
        if len(formula) > 2048:
            raise ValueError("formula exceeds the 2048-character limit")
        self.tokens: list[str] = []
        position = 0
        while position < len(formula):
            if not formula[position:].strip():
                break
            match = _TOKEN.match(formula, position)
            if match is None:
                raise ValueError(f"unsupported token at character {position + 1}")
            self.tokens.append(match.group(1))
            if len(self.tokens) > max_tokens:
                raise ValueError("formula exceeds the token limit")
            position = match.end()
        self.index = 0
        self.variables: set[str] = set()

    def _peek(self) -> str | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def _take(self) -> str:
        token = self._peek()
        if token is None:
            raise ValueError("unexpected end of formula")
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
            raise ValueError("formula must contain a token")
        node = self._parse_iff()
        if self._peek() is not None:
            raise ValueError(f"unexpected token: {self._peek()}")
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
        token = self._take()
        if token == "(":
            node = self._parse_iff()
            if self._accept(")") is None:
                raise ValueError("missing closing parenthesis")
            return node
        if token in {"!", "~", "&", "|", "->", "<->", ")"}:
            raise ValueError(f"unexpected token: {token}")
        lowered = token.casefold()
        if lowered == "true":
            return ("constant", True)
        if lowered == "false":
            return ("constant", False)
        self.variables.add(token)
        return ("variable", token)


def _eval_formula(node: tuple[Any, ...], assignment: Mapping[str, bool]) -> bool:
    operation = node[0]
    if operation == "constant":
        return node[1]
    if operation == "variable":
        return assignment[node[1]]
    if operation == "not":
        return not _eval_formula(node[1], assignment)
    left = _eval_formula(node[1], assignment)
    if operation == "and":
        return left and _eval_formula(node[2], assignment)
    if operation == "or":
        return left or _eval_formula(node[2], assignment)
    right = _eval_formula(node[2], assignment)
    if operation == "implies":
        return (not left) or right
    if operation == "iff":
        return left == right
    raise ValueError("unknown internal formula operation")


def _fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else (
        f"{value.numerator}/{value.denominator}"
    )


def _bounded_fraction(value: Fraction) -> Fraction:
    if value.numerator.bit_length() > 4096 or value.denominator.bit_length() > 4096:
        raise ValueError("exact arithmetic result exceeds the size limit")
    return value


def _evaluate_numeric(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("only integer and decimal numeric literals are supported")
        return _bounded_fraction(Fraction(str(node.value)))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate_numeric(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _evaluate_numeric(node.left)
        right = _evaluate_numeric(node.right)
        if isinstance(node.op, ast.Pow):
            if right.denominator != 1 or abs(right.numerator) > 12:
                raise ValueError("power must be an integer between -12 and 12")
            return _bounded_fraction(left ** right.numerator)
        function = _BINARY_OPERATORS.get(type(node.op))
        if function is None:
            raise ValueError("unsupported arithmetic operator")
        return _bounded_fraction(function(left, right))
    raise ValueError("unsupported arithmetic expression")


class TruthVerificationEngine:
    """Verify bounded propositional entailments and exact rational statements."""

    def __init__(
        self,
        *,
        max_variables: int = 12,
        max_arithmetic_nodes: int = 64,
        max_claims: int = 16,
    ) -> None:
        if (not isinstance(max_variables, int) or isinstance(max_variables, bool)
                or not 1 <= max_variables <= 16):
            raise ValueError("max_variables must be an integer from 1 to 16")
        if (not isinstance(max_arithmetic_nodes, int)
                or isinstance(max_arithmetic_nodes, bool)
                or not 8 <= max_arithmetic_nodes <= 256):
            raise ValueError("max_arithmetic_nodes must be an integer from 8 to 256")
        if (not isinstance(max_claims, int) or isinstance(max_claims, bool)
                or not 1 <= max_claims <= 64):
            raise ValueError("max_claims must be an integer from 1 to 64")
        self.max_variables = max_variables
        self.max_arithmetic_nodes = max_arithmetic_nodes
        self.max_claims = max_claims

    def verify_propositional_entailment(
        self, premises: list[str] | tuple[str, ...], conclusion: str
    ) -> dict[str, Any]:
        if not isinstance(premises, (list, tuple)) or len(premises) > self.max_claims:
            raise ValueError("premises must be a list with a bounded number of formulas")
        if any(not isinstance(item, str) for item in premises):
            raise TypeError("every premise must be text")
        if not isinstance(conclusion, str):
            raise TypeError("conclusion must be text")
        try:
            parser_nodes = [_FormulaParser(item) for item in premises]
            conclusion_parser = _FormulaParser(conclusion)
            premise_asts = [parser.parse() for parser in parser_nodes]
            conclusion_ast = conclusion_parser.parse()
        except ValueError as error:
            return _seal({
                "format": "origin-propositional-certificate",
                "version": 1,
                "method": "exhaustive_truth_table",
                "premises": list(premises),
                "conclusion": conclusion,
                "max_variables": self.max_variables,
                "status": "unknown",
                "reason": str(error),
                "variables": [],
                "valuations_checked": 0,
                "premises_consistent": None,
                "counterexample": None,
            })

        variables = sorted(
            set().union(*(parser.variables for parser in parser_nodes),
                        conclusion_parser.variables)
        )
        base = {
            "format": "origin-propositional-certificate",
            "version": 1,
            "method": "exhaustive_truth_table",
            "premises": list(premises),
            "conclusion": conclusion,
            "max_variables": self.max_variables,
            "variables": variables,
        }
        if len(variables) > self.max_variables:
            return _seal({
                **base,
                "status": "unknown",
                "reason": "variable_limit_exceeded",
                "valuations_checked": 0,
                "premises_consistent": None,
                "counterexample": None,
            })

        checked = 0
        satisfying = 0
        counterexample = None
        for values in itertools.product((False, True), repeat=len(variables)):
            assignment = dict(zip(variables, values))
            checked += 1
            if all(_eval_formula(node, assignment) for node in premise_asts):
                satisfying += 1
                if not _eval_formula(conclusion_ast, assignment):
                    counterexample = assignment
                    break

        if counterexample is not None:
            status = "disproved"
            reason = "counterexample_found"
        elif satisfying == 0:
            status = "vacuously_proved"
            reason = "premises_are_inconsistent"
        else:
            status = "proved"
            reason = "all_satisfying_valuations_entail_the_conclusion"
        return _seal({
            **base,
            "status": status,
            "reason": reason,
            "valuations_checked": checked,
            "premise_satisfying_valuations_checked": satisfying,
            "premises_consistent": satisfying > 0,
            "counterexample": counterexample,
        })

    def verify_arithmetic_statement(self, statement: str) -> dict[str, Any]:
        base = {
            "format": "origin-arithmetic-certificate",
            "version": 1,
            "method": "exact_rational_arithmetic",
            "statement": statement if isinstance(statement, str) else None,
            "max_arithmetic_nodes": self.max_arithmetic_nodes,
        }
        if not isinstance(statement, str) or not statement.strip():
            return _seal({**base, "status": "unknown", "reason": "statement_must_be_text"})
        if len(statement) > 512:
            return _seal({**base, "status": "unknown", "reason": "statement_too_long"})
        try:
            expression = ast.parse(statement, mode="eval").body
            nodes = list(ast.walk(expression))
            if len(nodes) > self.max_arithmetic_nodes:
                raise ValueError("arithmetic expression exceeds the node limit")
            if not isinstance(expression, ast.Compare) or not expression.ops:
                raise ValueError("statement must be a numeric comparison")
            left = _evaluate_numeric(expression.left)
            comparisons = []
            passed = True
            for operation_node, comparator_node in zip(
                expression.ops, expression.comparators
            ):
                right = _evaluate_numeric(comparator_node)
                function = _COMPARISONS.get(type(operation_node))
                if function is None:
                    raise ValueError("unsupported comparison operator")
                outcome = bool(function(left, right))
                comparisons.append({
                    "left": _fraction_text(left),
                    "operator": type(operation_node).__name__,
                    "right": _fraction_text(right),
                    "passed": outcome,
                })
                passed = passed and outcome
                left = right
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as error:
            return _seal({**base, "status": "unknown", "reason": str(error)[:240]})
        return _seal({
            **base,
            "status": "proved" if passed else "disproved",
            "reason": "exact_comparison_passed" if passed else "exact_comparison_failed",
            "comparisons": comparisons,
        })

    def verify_claim(self, claim: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(claim, Mapping):
            return {"kind": "unknown", "status": "unknown", "reason": "claim_must_be_mapping"}
        kind = claim.get("kind")
        if kind == "propositional_entailment":
            result = self.verify_propositional_entailment(
                claim.get("premises"), claim.get("conclusion")
            )
            return {"kind": kind, **result}
        if kind == "arithmetic":
            result = self.verify_arithmetic_statement(claim.get("expression"))
            return {"kind": kind, **result}
        if kind == "finite_model_formula":
            from .finite_model_verification import FiniteModelVerificationEngine

            result = FiniteModelVerificationEngine().verify_formula(
                claim.get("formula"), claim.get("structure")
            )
            return {"kind": kind, **result}
        if kind == "natural_deduction_proof":
            from .natural_deduction import NaturalDeductionProofChecker

            result = NaturalDeductionProofChecker().verify_proof(
                claim.get("premises"),
                claim.get("conclusion"),
                claim.get("steps"),
            )
            return {"kind": kind, **result}
        if kind == "natural_deduction_search":
            from .natural_deduction_builder import NaturalDeductionProofBuilder

            result = NaturalDeductionProofBuilder().build_proof(
                claim.get("premises"),
                claim.get("conclusion"),
            )
            return {"kind": kind, **result}
        if kind == "resolution_entailment":
            from .resolution_prover import ResolutionProver

            result = ResolutionProver().prove(
                claim.get("premises"),
                claim.get("conclusion"),
            )
            return {"kind": kind, **result}
        if kind == "first_order_horn":
            from .first_order_horn import FirstOrderHornProver

            result = FirstOrderHornProver().prove(
                claim.get("clauses"),
                claim.get("query"),
            )
            return {"kind": kind, **result}
        return {
            "kind": str(kind)[:80] if kind is not None else "unknown",
            "status": "unknown",
            "reason": "unsupported_claim_kind",
        }

    def verify_claims(self, claims: list[Mapping[str, Any]]) -> dict[str, Any]:
        if not isinstance(claims, list):
            raise TypeError("formal_claims must be a list")
        if not claims:
            return {"status": "no_claims", "claim_count": 0, "results": []}
        if len(claims) > self.max_claims:
            return {
                "status": "unknown", "claim_count": len(claims), "results": [],
                "reason": "claim_limit_exceeded",
            }
        results = []
        for claim in claims:
            try:
                results.append(self.verify_claim(claim))
            except (TypeError, ValueError) as error:
                results.append({
                    "kind": "invalid",
                    "status": "unknown",
                    "reason": str(error)[:240],
                })
        statuses = [item["status"] for item in results]
        accepted_scoped_statuses = {"proved", "verified_in_model"}
        if "disproved" in statuses or "disproved_in_model" in statuses:
            status = "disproved"
        elif "unknown" in statuses:
            status = "unknown"
        elif "vacuously_proved" in statuses:
            status = "vacuously_proved"
        elif statuses and all(item == "proved" for item in statuses):
            status = "proved"
        elif statuses and all(item in accepted_scoped_statuses for item in statuses):
            status = "verified_with_scoped_claims"
        else:
            status = "unknown"
        return {
            "status": status,
            "claim_count": len(results),
            "proved_count": statuses.count("proved"),
            "verified_in_model_count": statuses.count("verified_in_model"),
            "disproved_count": statuses.count("disproved"),
            "disproved_in_model_count": statuses.count("disproved_in_model"),
            "unknown_count": statuses.count("unknown"),
            "vacuously_proved_count": statuses.count("vacuously_proved"),
            "results": results,
        }


def verify_propositional_certificate(certificate: Mapping[str, Any]) -> bool:
    """Replay a propositional certificate instead of trusting its stored status."""
    try:
        if not isinstance(certificate, Mapping):
            return False
        payload = {key: value for key, value in certificate.items()
                   if key != "certificate_sha256"}
        if certificate.get("format") != "origin-propositional-certificate":
            return False
        if certificate.get("certificate_sha256") != _canonical_digest(payload):
            return False
        engine = TruthVerificationEngine(max_variables=certificate["max_variables"])
        replay = engine.verify_propositional_entailment(
            certificate["premises"], certificate["conclusion"]
        )
        return replay == dict(certificate)
    except (KeyError, TypeError, ValueError):
        return False


def verify_arithmetic_certificate(certificate: Mapping[str, Any]) -> bool:
    """Re-evaluate the exact arithmetic statement and compare the full certificate."""
    try:
        if not isinstance(certificate, Mapping):
            return False
        payload = {key: value for key, value in certificate.items()
                   if key != "certificate_sha256"}
        if certificate.get("format") != "origin-arithmetic-certificate":
            return False
        if certificate.get("certificate_sha256") != _canonical_digest(payload):
            return False
        engine = TruthVerificationEngine(
            max_arithmetic_nodes=certificate["max_arithmetic_nodes"]
        )
        replay = engine.verify_arithmetic_statement(certificate["statement"])
        return replay == dict(certificate)
    except (KeyError, TypeError, ValueError):
        return False


def create_formal_verification_evaluator(
    evaluator: Callable[..., Mapping[str, Any]],
    *,
    verifier: TruthVerificationEngine | None = None,
) -> Callable[..., dict[str, Any]]:
    """Wrap a trusted evaluator so failed formal obligations block acceptance.

    Formal proofs can veto an evaluator decision, but cannot override a failed
    trusted evaluator. Candidates without formal_claims retain legacy behavior.
    """
    if not callable(evaluator):
        raise TypeError("evaluator must be callable")
    if verifier is None:
        verifier = TruthVerificationEngine()
    if not isinstance(verifier, TruthVerificationEngine):
        raise TypeError("verifier must be a TruthVerificationEngine")

    def wrapped(problem: str, plan: Mapping[str, Any],
                candidate: Mapping[str, Any]) -> dict[str, Any]:
        base = evaluator(problem, plan, candidate)
        if not isinstance(base, Mapping):
            raise TypeError("evaluator must return a mapping")
        result = dict(base)
        claims = candidate.get("formal_claims")
        if claims is None or claims == []:
            return result
        try:
            report = verifier.verify_claims(claims)
        except (TypeError, ValueError) as error:
            report = {
                "status": "unknown",
                "claim_count": 0,
                "results": [],
                "reason": str(error)[:240],
            }
        result["formal_verification"] = report
        accepted_statuses = {"proved", "verified_with_scoped_claims"}
        accepted_claim_statuses = {"proved", "verified_in_model"}
        if report["status"] not in accepted_statuses:
            issue = (
                "Formal verification blocked acceptance: "
                + str(report.get("reason", report["status"]))
            )
            for item in report.get("results", []):
                if item.get("status") not in accepted_claim_statuses:
                    issue += f"; {item.get('kind', 'claim')}: {item.get('status')}"
            existing = result.get("issues", [])
            if not isinstance(existing, list):
                existing = []
            result["issues"] = [*existing, issue]
            feedback = result.get("feedback", "")
            result["feedback"] = (
                (feedback + "\n") if isinstance(feedback, str) and feedback else ""
            ) + issue
            result["passed"] = False
            result["status"] = "formal_verification_blocked"
        return result

    return wrapped


__all__ = [
    "TruthVerificationEngine",
    "create_formal_verification_evaluator",
    "verify_arithmetic_certificate",
    "verify_propositional_certificate",
]
