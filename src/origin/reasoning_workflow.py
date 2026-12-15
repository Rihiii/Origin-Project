"""Dependency-aware, evidence-gated multi-step reasoning workflows.

The host injects its model-backed executor and trusted verifier. This module
manages a bounded task graph and exposes only verified outputs to dependents.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
from collections.abc import Callable, Mapping
from typing import Any


_STEP_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")


def _text(value: Any, name: str, *, limit: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    result = value.strip()
    if len(result) > limit:
        raise ValueError(f"{name} exceeds {limit} characters")
    return result


def _text_list(value: Any, name: str, *, min_items: int = 0,
               max_items: int, item_limit: int) -> list[str]:
    if not isinstance(value, list) or not min_items <= len(value) <= max_items:
        raise ValueError(f"{name} must contain {min_items}..{max_items} items")
    result = [
        _text(item, f"{name}[{index}]", limit=item_limit)
        for index, item in enumerate(value)
    ]
    if len(result) != len(set(result)):
        raise ValueError(f"{name} must not contain duplicates")
    return result


def _topological_order(steps: list[dict[str, Any]]) -> list[str]:
    """Return a stable topological order, preserving declaration order on ties."""
    by_id = {step["id"]: step for step in steps}
    positions = {step["id"]: index for index, step in enumerate(steps)}
    indegree = {step["id"]: len(step["depends_on"]) for step in steps}
    dependents: dict[str, list[str]] = {step["id"]: [] for step in steps}
    for step in steps:
        for dependency in step["depends_on"]:
            if dependency not in by_id:
                raise ValueError(
                    f"step {step['id']!r} references unknown dependency {dependency!r}"
                )
            if dependency == step["id"]:
                raise ValueError(f"step {step['id']!r} cannot depend on itself")
            dependents[dependency].append(step["id"])

    ready = [
        (positions[step_id], step_id)
        for step_id, count in indegree.items() if count == 0
    ]
    heapq.heapify(ready)
    ordered: list[str] = []
    while ready:
        _, step_id = heapq.heappop(ready)
        ordered.append(step_id)
        for dependent in dependents[step_id]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(ready, (positions[dependent], dependent))

    if len(ordered) != len(steps):
        cyclic = [step_id for step_id, count in indegree.items() if count > 0]
        raise ValueError("workflow dependencies contain a cycle: " + ", ".join(cyclic))
    return ordered


def validate_reasoning_workflow_plan(plan: Any, *, max_steps: int = 32) -> dict[str, Any]:
    """Validate and normalize a bounded dependency graph."""
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or not 1 <= max_steps <= 128:
        raise ValueError("max_steps must be an integer between 1 and 128")
    if not isinstance(plan, Mapping):
        raise TypeError("workflow plan must be a mapping")
    objective = _text(plan.get("objective"), "plan.objective", limit=2000)
    raw_steps = plan.get("steps")
    if not isinstance(raw_steps, list) or not 1 <= len(raw_steps) <= max_steps:
        raise ValueError(f"plan.steps must contain 1..{max_steps} steps")

    steps: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_steps):
        if not isinstance(raw, Mapping):
            raise TypeError(f"plan.steps[{index}] must be a mapping")
        step_id = _text(raw.get("id"), f"plan.steps[{index}].id", limit=64)
        if not _STEP_ID.fullmatch(step_id):
            raise ValueError(f"plan.steps[{index}].id has an invalid format")
        if step_id in seen:
            raise ValueError(f"duplicate workflow step id: {step_id}")
        seen.add(step_id)
        description = _text(raw.get("description"), f"step {step_id}.description", limit=1000)
        depends_on = _text_list(
            raw.get("depends_on", []), f"step {step_id}.depends_on",
            max_items=12, item_limit=64,
        )
        if any(not _STEP_ID.fullmatch(item) for item in depends_on):
            raise ValueError(f"step {step_id}.depends_on contains an invalid id")
        criteria = _text_list(
            raw.get("acceptance_criteria"), f"step {step_id}.acceptance_criteria",
            min_items=1, max_items=12, item_limit=500,
        )
        steps.append({
            "id": step_id,
            "description": description,
            "depends_on": depends_on,
            "acceptance_criteria": criteria,
        })

    order = _topological_order(steps)
    canonical = {"objective": objective, "steps": steps}
    encoded = json.dumps(
        canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        **canonical,
        "workflow_id": hashlib.sha256(encoded).hexdigest(),
        "execution_order": order,
    }


def topological_reasoning_step_order(plan: Any, *, max_steps: int = 32) -> list[str]:
    """Return the deterministic, dependency-safe order for a validated plan."""
    return validate_reasoning_workflow_plan(plan, max_steps=max_steps)["execution_order"]


def _unit_score(value: Any, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    try:
        score = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number between 0 and 1") from error
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    return score


def _validate_verification(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("verifier must return a mapping")
    passed = value.get("passed")
    if not isinstance(passed, bool):
        raise ValueError("verification.passed must be a boolean")
    score = _unit_score(value.get("score"), "verification.score")
    evidence = _text_list(
        value.get("evidence", []), "verification.evidence",
        max_items=20, item_limit=500,
    )
    issues = _text_list(
        value.get("issues", []), "verification.issues",
        max_items=20, item_limit=500,
    )
    return {"passed": passed, "score": score, "evidence": evidence, "issues": issues}


class ReasoningWorkflowEngine:
    """Execute a dependency graph while quarantining unverified outputs.

    executor(step, verified_dependencies) -> {"result": "..."}
    verifier(step, result, verified_dependencies) -> {
        "passed": bool, "score": 0..1, "evidence": [...], "issues": [...]
    }

    Independent branches continue after a failure. A dependent step is blocked
    whenever one of its direct dependencies did not pass the trusted verifier.
    """

    def __init__(
        self,
        executor: Callable[..., Mapping[str, Any]],
        verifier: Callable[..., Mapping[str, Any]],
        *,
        minimum_score: float = 0.75,
        max_steps: int = 32,
        max_result_chars: int = 8000,
    ) -> None:
        if not callable(executor):
            raise TypeError("executor must be callable")
        if not callable(verifier):
            raise TypeError("verifier must be callable")
        minimum_score = _unit_score(minimum_score, "minimum_score")
        if not isinstance(max_steps, int) or isinstance(max_steps, bool) or not 1 <= max_steps <= 128:
            raise ValueError("max_steps must be an integer between 1 and 128")
        if (not isinstance(max_result_chars, int)
                or isinstance(max_result_chars, bool)
                or not 1 <= max_result_chars <= 50000):
            raise ValueError("max_result_chars must be an integer between 1 and 50000")
        self.executor = executor
        self.verifier = verifier
        self.minimum_score = float(minimum_score)
        self.max_steps = max_steps
        self.max_result_chars = max_result_chars

    def run(self, plan: Any) -> dict[str, Any]:
        """Run eligible nodes and return a compact, machine-readable report."""
        normalized = validate_reasoning_workflow_plan(plan, max_steps=self.max_steps)
        by_id = {step["id"]: step for step in normalized["steps"]}
        records: dict[str, dict[str, Any]] = {}

        for execution_index, step_id in enumerate(normalized["execution_order"], start=1):
            step = by_id[step_id]
            failed_dependencies = [
                dependency for dependency in step["depends_on"]
                if records[dependency]["status"] != "verified"
            ]
            if failed_dependencies:
                records[step_id] = {
                    "step_id": step_id,
                    "status": "blocked",
                    "execution_index": execution_index,
                    "blocked_by": failed_dependencies,
                    "score": 0.0,
                    "evidence": [],
                    "issues": ["One or more required dependencies were not verified."],
                }
                continue

            def dependency_snapshot() -> dict[str, dict[str, Any]]:
                return {
                    dependency: {
                        "result": records[dependency]["result"],
                        "score": records[dependency]["score"],
                        "evidence": list(records[dependency]["evidence"]),
                    }
                    for dependency in step["depends_on"]
                }

            def step_snapshot() -> dict[str, Any]:
                return {
                    **step,
                    "depends_on": list(step["depends_on"]),
                    "acceptance_criteria": list(step["acceptance_criteria"]),
                }

            try:
                execution = self.executor(step_snapshot(), dependency_snapshot())
            except Exception as error:
                records[step_id] = {
                    "step_id": step_id,
                    "status": "execution_error",
                    "execution_index": execution_index,
                    "error_type": type(error).__name__,
                    "score": 0.0,
                    "evidence": [],
                    "issues": ["Step executor failed; dependent steps are blocked."],
                }
                continue

            if not isinstance(execution, Mapping):
                records[step_id] = {
                    "step_id": step_id,
                    "status": "execution_contract_error",
                    "execution_index": execution_index,
                    "score": 0.0,
                    "evidence": [],
                    "issues": ["Step executor must return a mapping."],
                }
                continue
            try:
                result_text = _text(
                    execution.get("result"), f"executor result for {step_id}",
                    limit=self.max_result_chars,
                )
            except (TypeError, ValueError):
                records[step_id] = {
                    "step_id": step_id,
                    "status": "execution_contract_error",
                    "execution_index": execution_index,
                    "score": 0.0,
                    "evidence": [],
                    "issues": ["Step executor returned an empty or oversized result."],
                }
                continue

            try:
                verification = _validate_verification(
                    self.verifier(step_snapshot(), result_text, dependency_snapshot())
                )
            except Exception as error:
                status = (
                    "verification_unavailable"
                    if not isinstance(error, (TypeError, ValueError))
                    else "verification_contract_error"
                )
                records[step_id] = {
                    "step_id": step_id,
                    "status": status,
                    "execution_index": execution_index,
                    "result": result_text,
                    "error_type": type(error).__name__,
                    "score": 0.0,
                    "evidence": [],
                    "issues": ["Trusted verification did not complete; result is unverified."],
                }
                continue

            verified = verification["passed"] and verification["score"] >= self.minimum_score
            issues = list(verification["issues"])
            if verification["passed"] and not verified:
                issues.append(
                    f"Verification score is below the required threshold ({self.minimum_score:.3f})."
                )
            records[step_id] = {
                "step_id": step_id,
                "status": "verified" if verified else "rejected",
                "execution_index": execution_index,
                "result": result_text,
                "score": verification["score"],
                "evidence": verification["evidence"],
                "issues": issues,
            }

        ordered_records = [records[step_id] for step_id in normalized["execution_order"]]
        counts: dict[str, int] = {}
        for record in ordered_records:
            counts[record["status"]] = counts.get(record["status"], 0) + 1
        verified_count = counts.get("verified", 0)
        blocked_count = counts.get("blocked", 0)
        status = "completed" if verified_count == len(ordered_records) else (
            "blocked" if verified_count == 0 and blocked_count == len(ordered_records)
            else "incomplete"
        )
        return {
            "format": "origin-reasoning-workflow",
            "version": 1,
            "workflow_id": normalized["workflow_id"],
            "status": status,
            "objective": normalized["objective"],
            "execution_order": list(normalized["execution_order"]),
            "summary": {
                "total_steps": len(ordered_records),
                "verified": verified_count,
                "rejected": counts.get("rejected", 0),
                "blocked": blocked_count,
                "execution_errors": counts.get("execution_error", 0)
                + counts.get("execution_contract_error", 0),
                "verification_errors": counts.get("verification_unavailable", 0)
                + counts.get("verification_contract_error", 0),
            },
            "steps": ordered_records,
            "limitations": [
                "The workflow engine orchestrates injected callbacks; it does not create model capability by itself.",
                "Only direct dependencies that passed the trusted verifier are supplied to a step.",
                "A verifier is only as reliable as its independently controlled checks and evidence.",
            ],
        }
