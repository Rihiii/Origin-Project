"""Goal-directed proof construction for ORIGIN's propositional natural-deduction kernel.

The bounded search uses forward chaining for conjunction elimination and
modus ponens, plus goal decomposition for conjunction, disjunction, and
implication introduction. Every result marked proved passes the independent
NaturalDeductionProofChecker.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .natural_deduction import NaturalDeductionProofChecker
from .truth_verification import _FormulaParser, _canonical_digest, _seal


_FORMAT = "origin-natural-deduction-search-certificate"


class _ProofNotFound(Exception):
    pass


class _SearchLimit(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _render_formula(node: tuple[Any, ...]) -> str:
    operation = node[0]
    if operation == "variable":
        return node[1]
    if operation == "constant":
        return "true" if node[1] else "false"
    if operation == "not":
        return f"!({_render_formula(node[1])})"
    symbols = {"and": "&", "or": "|", "implies": "->", "iff": "<->"}
    if operation in symbols:
        return f"({_render_formula(node[1])} {symbols[operation]} {_render_formula(node[2])})"
    raise ValueError("unsupported formula node")


class NaturalDeductionProofBuilder:
    """Construct bounded proofs in the supported natural-deduction fragment."""

    def __init__(
        self, *, max_steps: int = 256, max_depth: int = 8,
        max_formula_tokens: int = 256,
    ) -> None:
        if (not isinstance(max_steps, int) or isinstance(max_steps, bool)
                or not 1 <= max_steps <= 4096):
            raise ValueError("max_steps must be an integer from 1 to 4096")
        if (not isinstance(max_depth, int) or isinstance(max_depth, bool)
                or not 1 <= max_depth <= 16):
            raise ValueError("max_depth must be an integer from 1 to 16")
        if (not isinstance(max_formula_tokens, int)
                or isinstance(max_formula_tokens, bool)
                or not 8 <= max_formula_tokens <= 1024):
            raise ValueError("max_formula_tokens must be an integer from 8 to 1024")
        self.max_steps = max_steps
        self.max_depth = max_depth
        self.max_formula_tokens = max_formula_tokens
        self.checker = NaturalDeductionProofChecker(
            max_steps=max_steps, max_depth=max_depth,
            max_formula_tokens=max_formula_tokens,
        )

    def _limits(self) -> dict[str, int]:
        return {
            "max_steps": self.max_steps,
            "max_depth": self.max_depth,
            "max_formula_tokens": self.max_formula_tokens,
        }

    def _certificate(
        self, premises: list[str], conclusion: str, status: str, reason: str,
        *, proof: Mapping[str, Any] | None = None,
        stats: Mapping[str, int] | None = None,
    ) -> dict[str, Any]:
        return _seal({
            "format": _FORMAT, "version": 1,
            "method": "goal_directed_natural_deduction_search",
            "premises": premises, "conclusion": conclusion,
            "limits": self._limits(), "status": status, "reason": reason,
            "proof": dict(proof) if proof is not None else None,
            "search_stats": dict(stats or {}),
        })

    def build_proof(
        self, premises: list[str] | tuple[str, ...], conclusion: str,
    ) -> dict[str, Any]:
        if (not isinstance(premises, (list, tuple)) or len(premises) > 64
                or any(not isinstance(value, str) for value in premises)):
            return self._certificate(
                [], conclusion if isinstance(conclusion, str) else "",
                "unknown", "premises_must_be_at_most_64_formulas",
            )
        premise_text = list(premises)
        if not isinstance(conclusion, str) or not conclusion.strip():
            return self._certificate(
                premise_text, "", "unknown", "conclusion_must_be_non_empty_text",
            )
        try:
            premise_parsers = [
                _FormulaParser(value, max_tokens=self.max_formula_tokens)
                for value in premise_text
            ]
            goal_parser = _FormulaParser(
                conclusion, max_tokens=self.max_formula_tokens,
            )
            premise_asts = [parser.parse() for parser in premise_parsers]
            goal_ast = goal_parser.parse()
        except (TypeError, ValueError) as error:
            return self._certificate(
                premise_text, conclusion, "unknown", "formula_parse_failed",
            )

        state = {"next_id": 1, "steps": 0, "forward_steps": 0, "max_depth": 0}

        def new_id(prefix: str) -> str:
            result = f"{prefix}{state['next_id']}"
            state["next_id"] += 1
            return result

        def append_step(
            block: list[dict[str, Any]],
            context: dict[tuple[Any, ...], tuple[str, str]],
            step: dict[str, Any],
            formula: tuple[Any, ...],
            rendered: str,
        ) -> str:
            state["steps"] += 1
            if state["steps"] > self.max_steps:
                raise _SearchLimit("proof_step_limit_exceeded")
            block.append(step)
            context.setdefault(formula, (step["id"], rendered))
            return step["id"]

        def saturate(
            context: dict[tuple[Any, ...], tuple[str, str]],
            block: list[dict[str, Any]],
        ) -> None:
            changed = True
            while changed:
                changed = False
                for formula, (source_id, _) in list(context.items()):
                    if formula[0] != "and":
                        continue
                    for side, rule in ((1, "and_elim_left"), (2, "and_elim_right")):
                        derived = formula[side]
                        if derived in context:
                            continue
                        rendered = _render_formula(derived)
                        append_step(block, context, {
                            "id": new_id("s"), "rule": rule,
                            "formula": rendered, "references": [source_id],
                        }, derived, rendered)
                        state["forward_steps"] += 1
                        changed = True

                for implication, (implication_id, _) in list(context.items()):
                    if implication[0] != "implies":
                        continue
                    antecedent = context.get(implication[1])
                    consequent = implication[2]
                    if antecedent is None or consequent in context:
                        continue
                    rendered = _render_formula(consequent)
                    append_step(block, context, {
                        "id": new_id("s"), "rule": "implies_elim",
                        "formula": rendered,
                        "references": [antecedent[0], implication_id],
                    }, consequent, rendered)
                    state["forward_steps"] += 1
                    changed = True

        def derive(
            target: tuple[Any, ...],
            context: dict[tuple[Any, ...], tuple[str, str]],
            block: list[dict[str, Any]],
            depth: int,
        ) -> str:
            if depth > self.max_depth:
                raise _SearchLimit("subproof_depth_limit_exceeded")
            state["max_depth"] = max(state["max_depth"], depth)
            saturate(context, block)
            existing = context.get(target)
            if existing is not None:
                return existing[0]

            operation = target[0]
            if operation == "and":
                left_id = derive(target[1], context, block, depth)
                right_id = derive(target[2], context, block, depth)
                rendered = _render_formula(target)
                return append_step(block, context, {
                    "id": new_id("s"), "rule": "and_intro",
                    "formula": rendered, "references": [left_id, right_id],
                }, target, rendered)

            if operation == "or":
                saved_context = dict(context)
                saved_len = len(block)
                saved_state = dict(state)
                for side, rule in ((1, "or_intro_left"), (2, "or_intro_right")):
                    if side == 2:
                        context.clear()
                        context.update(saved_context)
                        del block[saved_len:]
                        state.update(saved_state)
                    try:
                        disjunct_id = derive(target[side], context, block, depth)
                    except _ProofNotFound:
                        if side == 1:
                            continue
                        raise
                    rendered = _render_formula(target)
                    return append_step(block, context, {
                        "id": new_id("s"), "rule": rule,
                        "formula": rendered, "references": [disjunct_id],
                    }, target, rendered)
                raise _ProofNotFound("neither_disjunct_is_derivable")

            if operation == "implies":
                assumption_id = new_id("a")
                assumption_ast = target[1]
                assumption_text = _render_formula(assumption_ast)
                inner_context = dict(context)
                inner_context[assumption_ast] = (assumption_id, assumption_text)
                inner_steps: list[dict[str, Any]] = []
                consequent_id = derive(
                    target[2], inner_context, inner_steps, depth + 1,
                )
                consequent_text = _render_formula(target[2])
                append_step(inner_steps, inner_context, {
                    "id": new_id("s"), "rule": "reiteration",
                    "formula": consequent_text, "references": [consequent_id],
                }, target[2], consequent_text)
                rendered = _render_formula(target)
                return append_step(block, context, {
                    "id": new_id("s"), "rule": "implies_intro",
                    "formula": rendered,
                    "assumption": {"id": assumption_id, "formula": assumption_text},
                    "subproof": inner_steps,
                }, target, rendered)

            raise _ProofNotFound("goal_not_derivable_with_supported_rules")

        root_steps: list[dict[str, Any]] = []
        root_context: dict[tuple[Any, ...], tuple[str, str]] = {}
        try:
            for index, (formula, original) in enumerate(zip(premise_asts, premise_text)):
                append_step(root_steps, root_context, {
                    "id": new_id("p"), "rule": "premise",
                    "formula": original, "premise_index": index,
                }, formula, original)
            goal_id = derive(goal_ast, root_context, root_steps, 0)
            goal_text = _render_formula(goal_ast)
            append_step(root_steps, root_context, {
                "id": new_id("s"), "rule": "reiteration",
                "formula": goal_text, "references": [goal_id],
            }, goal_ast, goal_text)
        except _SearchLimit as error:
            return self._certificate(
                premise_text, conclusion, "unknown", error.reason,
                stats={
                    "generated_steps": state["steps"],
                    "forward_steps": state["forward_steps"],
                    "max_depth_reached": state["max_depth"],
                },
            )
        except _ProofNotFound as error:
            return self._certificate(
                premise_text, conclusion, "unknown", str(error),
                stats={
                    "generated_steps": state["steps"],
                    "forward_steps": state["forward_steps"],
                    "max_depth_reached": state["max_depth"],
                },
            )

        checked = self.checker.verify_proof(premise_text, conclusion, root_steps)
        if checked.get("status") != "proved":
            return self._certificate(
                premise_text, conclusion, "unknown",
                "independent_checker_rejected_generated_proof",
                proof=checked,
                stats={
                    "generated_steps": state["steps"],
                    "forward_steps": state["forward_steps"],
                    "max_depth_reached": state["max_depth"],
                },
            )
        return self._certificate(
            premise_text, conclusion, "proved",
            "generated_proof_passed_independent_checker",
            proof=checked,
            stats={
                "generated_steps": state["steps"],
                "forward_steps": state["forward_steps"],
                "max_depth_reached": state["max_depth"],
            },
        )


def verify_natural_deduction_search_certificate(
    certificate: Mapping[str, Any],
) -> bool:
    """Replay bounded search and compare all fields of the sealed result."""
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
        builder = NaturalDeductionProofBuilder(**dict(limits))
        replay = builder.build_proof(payload["premises"], payload["conclusion"])
        return replay == dict(certificate)
    except (KeyError, TypeError, ValueError):
        return False


__all__ = [
    "NaturalDeductionProofBuilder",
    "verify_natural_deduction_search_certificate",
]
