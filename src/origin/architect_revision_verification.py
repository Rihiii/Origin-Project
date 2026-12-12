"""Explicit, adapter-driven verification for Architect principle revisions.

This module never executes candidate source code itself. Trusted host adapters
own test materialization, sandboxing, timeouts, and independent-evaluator
identity. The coordinator binds adapter output to the candidate and case.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

from .architect_principle_review import compare_principle_revision_candidates

_HEX = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_STATUSES = {"supports", "counterexample_found", "inconclusive"}
_REQUIRED_SPLIT = "principle_revision_validation"


def _validate_candidates(candidates: list[Mapping[str, Any]]) -> None:
    if not isinstance(candidates, list):
        raise TypeError("candidates must be a list")
    seen: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise TypeError("each candidate must be a mapping")
        candidate_id = candidate.get("candidate_id")
        cases = candidate.get("validation_cases")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id must be non-empty text")
        if candidate_id in seen:
            raise ValueError("candidate IDs must be unique")
        seen.add(candidate_id)
        if candidate.get("is_verified") is not False:
            raise ValueError("only explicitly unverified candidates may be evaluated")
        if candidate.get("automatic_knowledge_promotion") is not False:
            raise ValueError("automatic knowledge promotion must remain disabled")
        if candidate.get("proposal_status", "proposed_unverified") != "proposed_unverified":
            raise ValueError("candidate is not a proposed_unverified revision")
        if not isinstance(cases, list) or not cases:
            raise ValueError("candidate must define validation cases")
        case_keys: set[tuple[str, str, str]] = set()
        for case in cases:
            if not isinstance(case, Mapping):
                raise ValueError("validation case must be a mapping")
            language, case_id = case.get("language"), case.get("case_id")
            split = case.get("evaluation_split")
            if not all(isinstance(value, str) and value.strip() for value in (language, case_id, split)):
                raise ValueError("validation case requires language, case_id, and evaluation_split")
            if split != _REQUIRED_SPLIT:
                raise ValueError("revision cases must use principle_revision_validation")
            key = (language, case_id, split)
            if key in case_keys:
                raise ValueError("candidate validation cases must be unique")
            case_keys.add(key)


def run_principle_revision_verification(
    candidates: list[Mapping[str, Any]],
    evaluators: Mapping[str, Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]]],
    *,
    min_independent_evaluators: int = 2,
) -> dict[str, Any]:
    """Run explicitly requested candidate cases through configured host adapters.

    Each adapter receives a candidate and one structured case definition. It
    must materialize fresh executable tests and enforce its own sandbox and
    timeout. The adapter returns only status, task_set_sha256, and result_digest.
    Evaluator IDs are assigned by this coordinator from the configured mapping
    key; adapters cannot self-assign another evaluator identity.
    """
    if not isinstance(evaluators, Mapping):
        raise TypeError("evaluators must map trusted evaluator IDs to adapter callables")
    _validate_candidates(candidates)
    if isinstance(min_independent_evaluators, bool) or not isinstance(min_independent_evaluators, int) or not 2 <= min_independent_evaluators <= 10:
        raise ValueError("min_independent_evaluators must be between 2 and 10")

    configured: list[tuple[str, Callable[..., Any]]] = []
    for evaluator_id, adapter in evaluators.items():
        if not isinstance(evaluator_id, str) or not evaluator_id.strip():
            raise ValueError("evaluator IDs must be non-empty strings")
        if not callable(adapter):
            raise TypeError(f"adapter for {evaluator_id!r} must be callable")
        configured.append((evaluator_id, adapter))

    evaluations: list[dict[str, Any]] = []
    adapter_errors: list[dict[str, str]] = []
    for candidate in candidates:
        for case in candidate["validation_cases"]:
            for evaluator_id, adapter in configured:
                context = {
                    "candidate_id": candidate["candidate_id"],
                    "evaluator_id": evaluator_id,
                    "language": case["language"],
                    "case_id": case["case_id"],
                }
                try:
                    raw = adapter(candidate, case)
                except TimeoutError:
                    adapter_errors.append(context | {"error": "adapter_timeout"})
                    continue
                except Exception as error:
                    adapter_errors.append(context | {"error": "adapter_error", "detail": type(error).__name__})
                    continue
                if not isinstance(raw, Mapping):
                    adapter_errors.append(context | {"error": "invalid_adapter_result"})
                    continue
                status = raw.get("status")
                task_digest = raw.get("task_set_sha256")
                result_digest = raw.get("result_digest")
                if not isinstance(status, str) or status not in _ALLOWED_STATUSES:
                    adapter_errors.append(context | {"error": "invalid_status"})
                    continue
                if not isinstance(task_digest, str) or not _HEX.fullmatch(task_digest):
                    adapter_errors.append(context | {"error": "invalid_task_set_digest"})
                    continue
                if not isinstance(result_digest, str) or not _HEX.fullmatch(result_digest):
                    adapter_errors.append(context | {"error": "invalid_result_digest"})
                    continue
                evaluations.append({
                    "candidate_id": candidate["candidate_id"],
                    "evaluation_source": "host_independent",
                    "evaluator_id": evaluator_id,
                    "language": case["language"],
                    "case_id": case["case_id"],
                    "evaluation_split": case["evaluation_split"],
                    "status": status,
                    "task_set_sha256": task_digest,
                    "result_digest": result_digest,
                })

    comparison = compare_principle_revision_candidates(
        candidates, evaluations,
        min_independent_evaluators=min_independent_evaluators,
    )
    return {
        "format": "origin-architect-principle-revision-verification",
        "version": 1,
        "execution_mode": "explicit_adapter_invocation",
        "candidate_count": len(candidates),
        "configured_evaluator_count": len(configured),
        "evaluation_count": len(evaluations),
        "adapter_error_count": len(adapter_errors),
        "evaluations": evaluations,
        "adapter_errors": adapter_errors,
        "comparison": comparison,
        "is_verified": False,
        "automatic_execution": False,
        "automatic_knowledge_promotion": False,
        "security_boundary": (
            "The coordinator does not execute source code or authenticate evaluator identities. "
            "Configured adapter IDs are trusted labels; adapter owners must enforce evaluator "
            "independence, fresh test definitions, sandbox isolation, and execution timeouts."
        ),
    }
