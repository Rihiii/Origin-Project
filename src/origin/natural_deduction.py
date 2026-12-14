"""Independent checker for bounded propositional natural-deduction proofs.

This module checks every inference rule from prior lines and explicit discharged
assumptions. A successful certificate is scoped to the supported propositional
rules; it is not a general first-order theorem prover.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from .truth_verification import _FormulaParser, _canonical_digest, _seal


_IDENTIFIER = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_FORMAT = "origin-natural-deduction-certificate"


class _InvalidProof(Exception):
    def __init__(self, reason: str, step_id: str | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.step_id = step_id


class _UnknownProof(Exception):
    pass


class NaturalDeductionProofChecker:
    """Check a small sound rule set for classical propositional formulas."""

    def __init__(
        self,
        *,
        max_steps: int = 256,
        max_depth: int = 16,
        max_formula_tokens: int = 256,
    ) -> None:
        if (not isinstance(max_steps, int) or isinstance(max_steps, bool)
                or not 1 <= max_steps <= 4096):
            raise ValueError("max_steps must be an integer from 1 to 4096")
        if (not isinstance(max_depth, int) or isinstance(max_depth, bool)
                or not 1 <= max_depth <= 32):
            raise ValueError("max_depth must be an integer from 1 to 32")
        if (not isinstance(max_formula_tokens, int)
                or isinstance(max_formula_tokens, bool)
                or not 8 <= max_formula_tokens <= 1024):
            raise ValueError("max_formula_tokens must be an integer from 8 to 1024")
        self.max_steps = max_steps
        self.max_depth = max_depth
        self.max_formula_tokens = max_formula_tokens

    def _limits(self) -> dict[str, int]:
        return {
            "max_steps": self.max_steps,
            "max_depth": self.max_depth,
            "max_formula_tokens": self.max_formula_tokens,
        }

    def _certificate(
        self,
        premises: list[str],
        conclusion: str,
        steps: list[dict[str, Any]],
        status: str,
        reason: str,
        **details: Any,
    ) -> dict[str, Any]:
        return _seal({
            "format": _FORMAT,
            "version": 1,
            "method": "independent_natural_deduction_rule_check",
            "premises": premises,
            "conclusion": conclusion,
            "steps": steps,
            "limits": self._limits(),
            "status": status,
            "reason": reason,
            **details,
        })

    def verify_proof(
        self,
        premises: list[str] | tuple[str, ...],
        conclusion: str,
        steps: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    ) -> dict[str, Any]:
        """Check a proof whose final line must equal the requested conclusion.

        References can point only to earlier visible lines. An implication
        subproof sees outer lines plus its assumption, but its inner lines do
        not escape the subproof.
        """
        if (not isinstance(premises, (list, tuple))
                or len(premises) > 64
                or any(not isinstance(item, str) for item in premises)):
            return self._certificate(
                [], conclusion if isinstance(conclusion, str) else "",
                [], "unknown", "premises_must_be_at_most_64_formulas",
            )
        premise_text = list(premises)
        if not isinstance(conclusion, str) or not conclusion.strip():
            return self._certificate(
                premise_text, "", [], "unknown", "conclusion_must_be_non_empty_text"
            )
        if not isinstance(steps, (list, tuple)):
            return self._certificate(
                premise_text, conclusion, [], "unknown", "steps_must_be_a_list"
            )
        try:
            safe_steps = json.loads(json.dumps(
                list(steps), ensure_ascii=False, allow_nan=False
            ))
        except (TypeError, ValueError, OverflowError):
            return self._certificate(
                premise_text, conclusion, [], "unknown", "steps_must_be_json_compatible"
            )
        if not all(isinstance(item, dict) for item in safe_steps):
            return self._certificate(
                premise_text, conclusion, safe_steps, "disproved",
                "every_step_must_be_an_object",
            )

        try:
            premise_asts = [
                _FormulaParser(item, max_tokens=self.max_formula_tokens).parse()
                for item in premise_text
            ]
            goal_ast = _FormulaParser(
                conclusion, max_tokens=self.max_formula_tokens
            ).parse()
        except ValueError as error:
            return self._certificate(
                premise_text, conclusion, safe_steps, "unknown",
                "formula_parse_failed", detail=str(error)[:240],
            )

        seen_ids: set[str] = set()
        processed_steps = 0

        def parse_step_formula(value: Any) -> tuple[Any, ...]:
            if not isinstance(value, str) or not value.strip():
                raise _InvalidProof("step_formula_must_be_non_empty_text")
            try:
                return _FormulaParser(
                    value, max_tokens=self.max_formula_tokens
                ).parse()
            except ValueError as error:
                raise _UnknownProof(str(error)[:240]) from error

        def check_block(
            block: list[dict[str, Any]],
            inherited: dict[str, tuple[Any, ...]],
            depth: int,
        ) -> tuple[Any, ...] | None:
            nonlocal processed_steps
            if depth > self.max_depth:
                raise _UnknownProof("subproof_depth_limit_exceeded")
            visible = dict(inherited)
            last_formula: tuple[Any, ...] | None = None

            for step in block:
                processed_steps += 1
                if processed_steps > self.max_steps:
                    raise _UnknownProof("proof_step_limit_exceeded")
                step_id = step.get("id")
                rule = step.get("rule")
                if (not isinstance(step_id, str)
                        or _IDENTIFIER.fullmatch(step_id) is None):
                    raise _InvalidProof("invalid_step_id")
                if step_id in seen_ids:
                    raise _InvalidProof("duplicate_step_id", step_id)
                seen_ids.add(step_id)
                if not isinstance(rule, str):
                    raise _InvalidProof("missing_or_invalid_rule", step_id)

                allowed = {
                    "premise": {"id", "rule", "formula", "premise_index"},
                    "reiteration": {"id", "rule", "formula", "references"},
                    "and_intro": {"id", "rule", "formula", "references"},
                    "and_elim_left": {"id", "rule", "formula", "references"},
                    "and_elim_right": {"id", "rule", "formula", "references"},
                    "implies_elim": {"id", "rule", "formula", "references"},
                    "or_intro_left": {"id", "rule", "formula", "references"},
                    "or_intro_right": {"id", "rule", "formula", "references"},
                    "implies_intro": {"id", "rule", "formula", "assumption", "subproof"},
                }
                if rule not in allowed:
                    raise _InvalidProof("unsupported_inference_rule", step_id)
                if set(step) != allowed[rule]:
                    raise _InvalidProof("step_fields_do_not_match_rule", step_id)

                declared_formula = parse_step_formula(step.get("formula"))
                expected: tuple[Any, ...] | None = None

                if rule == "premise":
                    index = step.get("premise_index")
                    if (not isinstance(index, int) or isinstance(index, bool)
                            or not 0 <= index < len(premise_asts)):
                        raise _InvalidProof("premise_index_out_of_range", step_id)
                    expected = premise_asts[index]
                elif rule == "implies_intro":
                    assumption = step.get("assumption")
                    subproof = step.get("subproof")
                    if (not isinstance(assumption, dict)
                            or set(assumption) != {"id", "formula"}
                            or not isinstance(subproof, list)
                            or not subproof
                            or not all(isinstance(item, dict) for item in subproof)):
                        raise _InvalidProof("invalid_implication_subproof", step_id)
                    assumption_id = assumption.get("id")
                    if (not isinstance(assumption_id, str)
                            or _IDENTIFIER.fullmatch(assumption_id) is None):
                        raise _InvalidProof("invalid_assumption_id", step_id)
                    if assumption_id in seen_ids:
                        raise _InvalidProof("duplicate_assumption_id", step_id)
                    seen_ids.add(assumption_id)
                    assumption_ast = parse_step_formula(assumption.get("formula"))
                    child_visible = dict(visible)
                    child_visible[assumption_id] = assumption_ast
                    subproof_result = check_block(subproof, child_visible, depth + 1)
                    if subproof_result is None:
                        raise _InvalidProof("empty_implication_subproof", step_id)
                    expected = ("implies", assumption_ast, subproof_result)
                else:
                    references = step.get("references")
                    if (not isinstance(references, list)
                            or not references
                            or any(not isinstance(item, str) for item in references)):
                        raise _InvalidProof("invalid_references", step_id)
                    referenced: list[tuple[Any, ...]] = []
                    for reference in references:
                        if reference not in visible:
                            raise _InvalidProof(
                                "reference_not_visible_or_not_earlier", step_id
                            )
                        referenced.append(visible[reference])

                    if rule == "reiteration":
                        if len(referenced) != 1:
                            raise _InvalidProof(
                                "reiteration_requires_one_reference", step_id
                            )
                        expected = referenced[0]
                    elif rule == "and_intro":
                        if len(referenced) != 2:
                            raise _InvalidProof(
                                "and_intro_requires_two_references", step_id
                            )
                        expected = ("and", referenced[0], referenced[1])
                    elif rule in {"and_elim_left", "and_elim_right"}:
                        if len(referenced) != 1 or referenced[0][0] != "and":
                            raise _InvalidProof(
                                "and_elimination_requires_a_conjunction", step_id
                            )
                        expected = referenced[0][1 if rule == "and_elim_left" else 2]
                    elif rule == "implies_elim":
                        if len(referenced) != 2 or referenced[1][0] != "implies":
                            raise _InvalidProof(
                                "modus_ponens_requires_antecedent_then_implication",
                                step_id,
                            )
                        if referenced[0] != referenced[1][1]:
                            raise _InvalidProof(
                                "modus_ponens_antecedent_mismatch", step_id
                            )
                        expected = referenced[1][2]
                    elif rule in {"or_intro_left", "or_intro_right"}:
                        if len(referenced) != 1 or declared_formula[0] != "or":
                            raise _InvalidProof(
                                "or_introduction_requires_a_disjunction", step_id
                            )
                        side = 1 if rule == "or_intro_left" else 2
                        if declared_formula[side] != referenced[0]:
                            raise _InvalidProof(
                                "or_introduction_disjunct_mismatch", step_id
                            )
                        expected = declared_formula

                if declared_formula != expected:
                    raise _InvalidProof("derived_formula_mismatch", step_id)
                visible[step_id] = declared_formula
                last_formula = declared_formula

            return last_formula

        try:
            if not safe_steps:
                raise _InvalidProof("proof_has_no_steps")
            final_formula = check_block(safe_steps, {}, 0)
            if final_formula != goal_ast:
                return self._certificate(
                    premise_text, conclusion, safe_steps, "disproved",
                    "final_line_does_not_match_conclusion",
                    processed_steps=processed_steps,
                )
            return self._certificate(
                premise_text, conclusion, safe_steps, "proved",
                "all_inference_rules_checked",
                processed_steps=processed_steps,
            )
        except _InvalidProof as error:
            details = {"step_id": error.step_id} if error.step_id else {}
            return self._certificate(
                premise_text, conclusion, safe_steps, "disproved",
                error.reason, processed_steps=processed_steps, **details,
            )
        except _UnknownProof as error:
            return self._certificate(
                premise_text, conclusion, safe_steps, "unknown",
                "proof_could_not_be_checked", detail=str(error),
                processed_steps=processed_steps,
            )


def verify_natural_deduction_certificate(
    certificate: Mapping[str, Any],
) -> bool:
    """Replay a certificate and compare every field with the fresh result."""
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
        checker = NaturalDeductionProofChecker(
            max_steps=limits["max_steps"],
            max_depth=limits["max_depth"],
            max_formula_tokens=limits["max_formula_tokens"],
        )
        replay = checker.verify_proof(
            payload["premises"], payload["conclusion"], payload["steps"]
        )
        return replay == dict(certificate)
    except (KeyError, TypeError, ValueError):
        return False
