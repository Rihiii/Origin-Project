"""Bounded model and countermodel search for finite predicate structures.

A found structure is a concrete witness for one fixed finite domain and
predicate signature. Exhausting interpretations for that domain does not prove
satisfiability or validity over arbitrary domains.
"""
from __future__ import annotations

import itertools
import json
import re
from collections.abc import Mapping
from typing import Any

from .finite_model_verification import (
    FiniteModelVerificationEngine,
    _FiniteFormulaParser,
    _normalize_structure,
)
from .truth_verification import _canonical_digest, _seal


def _safe_json(value: Any) -> Any:
    try:
        return json.loads(json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ))
    except (TypeError, ValueError, OverflowError):
        return None


def _collect_predicate_arities(node: tuple[Any, ...], found: dict[str, int]) -> None:
    operation = node[0]
    if operation == "predicate":
        name, terms = node[1], node[2]
        arity = len(terms)
        previous = found.get(name)
        if previous is not None and previous != arity:
            raise ValueError(f"predicate_used_with_multiple_arities:{name}")
        found[name] = arity
        return
    if operation in {"not"}:
        _collect_predicate_arities(node[1], found)
        return
    if operation in {"forall", "exists"}:
        _collect_predicate_arities(node[2], found)
        return
    if operation in {"and", "or", "implies", "iff"}:
        _collect_predicate_arities(node[1], found)
        _collect_predicate_arities(node[2], found)


class FiniteModelSearchEngine:
    """Enumerate all interpretations up to explicit finite search budgets."""

    def __init__(
        self,
        *,
        max_domain_size: int = 8,
        max_ground_atoms: int = 16,
        max_models: int = 4096,
        max_formula_tokens: int = 256,
        max_predicate_arity: int = 8,
        max_evaluation_steps_per_model: int = 20000,
        max_total_evaluation_steps: int = 250000,
    ) -> None:
        limits = (
            ("max_domain_size", max_domain_size, 1, 16),
            ("max_ground_atoms", max_ground_atoms, 0, 20),
            ("max_models", max_models, 1, 65536),
            ("max_formula_tokens", max_formula_tokens, 16, 512),
            ("max_predicate_arity", max_predicate_arity, 1, 16),
            ("max_evaluation_steps_per_model", max_evaluation_steps_per_model, 32, 250000),
            ("max_total_evaluation_steps", max_total_evaluation_steps, 32, 10000000),
        )
        for name, value, minimum, maximum in limits:
            if (not isinstance(value, int) or isinstance(value, bool)
                    or not minimum <= value <= maximum):
                raise ValueError(
                    f"{name} must be an integer from {minimum} to {maximum}"
                )
        self.max_domain_size = max_domain_size
        self.max_ground_atoms = max_ground_atoms
        self.max_models = max_models
        self.max_formula_tokens = max_formula_tokens
        self.max_predicate_arity = max_predicate_arity
        self.max_evaluation_steps_per_model = max_evaluation_steps_per_model
        self.max_total_evaluation_steps = max_total_evaluation_steps

    def search_formula(
        self,
        formula: str,
        domain: list[Any],
        *,
        predicate_arities: Mapping[str, int],
        constants: Mapping[str, Any] | None = None,
        target_truth: bool = True,
    ) -> dict[str, Any]:
        """Find a model (target_truth=True) or countermodel (False).

        Search is exhaustive only over the supplied domain and declared
        predicate signature, and only when every interpretation fits the
        configured model budget.
        """
        safe_domain = _safe_json(domain) if isinstance(domain, list) else None
        safe_constants = _safe_json(constants if constants is not None else {})
        safe_signature = _safe_json(predicate_arities)
        base = {
            "format": "origin-finite-model-search-certificate",
            "version": 1,
            "method": "bounded_exhaustive_finite_interpretation_search",
            "proof_scope": "fixed_finite_domain_and_predicate_signature",
            "formula": formula if isinstance(formula, str) else None,
            "domain": safe_domain,
            "constants": safe_constants,
            "predicate_arities": safe_signature,
            "target_truth": target_truth,
            "limits": {
                "max_domain_size": self.max_domain_size,
                "max_ground_atoms": self.max_ground_atoms,
                "max_models": self.max_models,
                "max_formula_tokens": self.max_formula_tokens,
                "max_predicate_arity": self.max_predicate_arity,
                "max_evaluation_steps_per_model": self.max_evaluation_steps_per_model,
                "max_total_evaluation_steps": self.max_total_evaluation_steps,
            },
        }

        def unknown(reason: str, **extra: Any) -> dict[str, Any]:
            return _seal({
                **base,
                "status": "unknown",
                "reason": reason[:240],
                "models_examined": extra.get("models_examined", 0),
                **{
                    key: value for key, value in extra.items()
                    if key != "models_examined"
                },
            })

        if not isinstance(formula, str) or not formula.strip():
            return unknown("formula_must_be_non_empty_text")
        if not isinstance(target_truth, bool):
            return unknown("target_truth_must_be_boolean")
        if not isinstance(predicate_arities, Mapping):
            return unknown("predicate_arities_must_be_a_mapping")
        if constants is not None and not isinstance(constants, Mapping):
            return unknown("constants_must_be_a_mapping")
        if not isinstance(domain, list) or not domain:
            return unknown("domain_must_be_a_non_empty_list")

        try:
            normalized_base, _ = _normalize_structure(
                {
                    "domain": domain,
                    "constants": dict(constants or {}),
                    "predicates": {},
                },
                max_domain_size=self.max_domain_size,
                max_predicate_arity=self.max_predicate_arity,
            )
            parser = _FiniteFormulaParser(
                formula, max_tokens=self.max_formula_tokens
            )
            tree = parser.parse()
            used_predicates: dict[str, int] = {}
            _collect_predicate_arities(tree, used_predicates)

            signature: dict[str, int] = {}
            for name, arity in predicate_arities.items():
                if (not isinstance(name, str)
                        or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None):
                    raise ValueError("predicate_signature_names_must_be_identifiers")
                if (not isinstance(arity, int) or isinstance(arity, bool)
                        or not 1 <= arity <= self.max_predicate_arity):
                    raise ValueError(f"invalid_predicate_signature_arity:{name}")
                signature[name] = arity
            if signature != used_predicates:
                missing = sorted(set(used_predicates) - set(signature))
                extra = sorted(set(signature) - set(used_predicates))
                mismatched = sorted(
                    name for name in set(signature) & set(used_predicates)
                    if signature[name] != used_predicates[name]
                )
                raise ValueError(
                    "predicate_signature_mismatch:"
                    f"missing={missing};extra={extra};arity={mismatched}"
                )
        except (TypeError, ValueError) as error:
            return unknown(str(error))

        domain_values = normalized_base["domain"]
        normalized_constants = normalized_base["constants"]
        ground_atom_count = sum(
            len(domain_values) ** arity for arity in signature.values()
        )
        if ground_atom_count > self.max_ground_atoms:
            return unknown(
                "ground_atom_limit_exceeded",
                ground_atom_count=ground_atom_count,
                maximum_ground_atoms=self.max_ground_atoms,
            )
        ground_atoms: list[tuple[str, tuple[Any, ...]]] = []
        for name, arity in sorted(signature.items()):
            for arguments in itertools.product(domain_values, repeat=arity):
                ground_atoms.append((name, tuple(arguments)))

        total_models = 1 << len(ground_atoms)
        verifier = FiniteModelVerificationEngine(
            max_domain_size=self.max_domain_size,
            max_formula_tokens=self.max_formula_tokens,
            max_evaluation_steps=self.max_evaluation_steps_per_model,
            max_predicate_arity=self.max_predicate_arity,
        )
        models_examined = 0
        total_evaluation_steps = 0
        for mask in range(min(total_models, self.max_models)):
            extensions: dict[str, list[list[Any]]] = {
                name: [] for name in signature
            }
            for bit, (name, arguments) in enumerate(ground_atoms):
                if mask & (1 << bit):
                    extensions[name].append(list(arguments))
            structure = {
                "domain": list(domain_values),
                "constants": dict(normalized_constants),
                "predicates": {
                    name: {
                        "arity": arity,
                        "tuples": extensions[name],
                    }
                    for name, arity in sorted(signature.items())
                },
            }
            evaluation = verifier.verify_formula(formula, structure)
            models_examined += 1
            total_evaluation_steps += evaluation.get("evaluation_steps", 0)
            if evaluation["status"] == "unknown":
                return unknown(
                    "model_evaluation_unknown:" + str(evaluation.get("reason", "unknown")),
                    models_examined=models_examined,
                    total_models=total_models,
                    total_evaluation_steps=total_evaluation_steps,
                )
            found_truth = evaluation["status"] == "verified_in_model"
            if found_truth is target_truth:
                status = "model_found" if target_truth else "countermodel_found"
                return _seal({
                    **base,
                    "domain": list(domain_values),
                    "constants": dict(normalized_constants),
                    "predicate_arities": dict(sorted(signature.items())),
                    "status": status,
                    "models_examined": models_examined,
                    "total_models": total_models,
                    "total_evaluation_steps": total_evaluation_steps,
                    "complete_enumeration": models_examined == total_models,
                    "model": structure,
                    "model_certificate": evaluation,
                })
            if total_evaluation_steps >= self.max_total_evaluation_steps:
                break

        complete = models_examined == total_models
        if not complete:
            return _seal({
                **base,
                "domain": list(domain_values),
                "constants": dict(normalized_constants),
                "predicate_arities": dict(sorted(signature.items())),
                "status": "search_limit_exceeded",
                "reason": (
                    "total_evaluation_budget_exhausted"
                    if total_evaluation_steps >= self.max_total_evaluation_steps
                    else "model_search_budget_exhausted"
                ),
                "models_examined": models_examined,
                "total_models": total_models,
                "total_evaluation_steps": total_evaluation_steps,
                "complete_enumeration": False,
            })
        return _seal({
            **base,
            "domain": list(domain_values),
            "constants": dict(normalized_constants),
            "predicate_arities": dict(sorted(signature.items())),
            "status": (
                "no_model_for_given_domain"
                if target_truth else "no_countermodel_for_given_domain"
            ),
            "reason": "all_interpretations_for_the_supplied_domain_were_checked",
            "models_examined": models_examined,
            "total_models": total_models,
            "total_evaluation_steps": total_evaluation_steps,
            "complete_enumeration": True,
        })

    def find_model(
        self,
        formula: str,
        domain: list[Any],
        *,
        predicate_arities: Mapping[str, int],
        constants: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.search_formula(
            formula, domain,
            predicate_arities=predicate_arities,
            constants=constants,
            target_truth=True,
        )

    def find_countermodel(
        self,
        formula: str,
        domain: list[Any],
        *,
        predicate_arities: Mapping[str, int],
        constants: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.search_formula(
            formula, domain,
            predicate_arities=predicate_arities,
            constants=constants,
            target_truth=False,
        )


def verify_finite_model_search_certificate(certificate: Mapping[str, Any]) -> bool:
    """Replay the bounded enumeration and compare the complete search certificate."""
    try:
        if not isinstance(certificate, Mapping):
            return False
        payload = {
            key: value for key, value in certificate.items()
            if key != "certificate_sha256"
        }
        if certificate.get("format") != "origin-finite-model-search-certificate":
            return False
        if certificate.get("certificate_sha256") != _canonical_digest(payload):
            return False
        engine = FiniteModelSearchEngine(**certificate["limits"])
        replay = engine.search_formula(
            certificate["formula"],
            certificate["domain"],
            predicate_arities=certificate["predicate_arities"],
            constants=certificate["constants"],
            target_truth=certificate["target_truth"],
        )
        return replay == dict(certificate)
    except (KeyError, TypeError, ValueError):
        return False


__all__ = [
    "FiniteModelSearchEngine",
    "verify_finite_model_search_certificate",
]
