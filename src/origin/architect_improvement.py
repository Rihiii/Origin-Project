"""Controlled, evidence-gated improvement cycles for Origin Architect.

The planner proposes distinct hypotheses; an implementer creates isolated
candidate projects; a host-owned evaluator decides whether each candidate is
acceptable. Model self-ratings are never used as verification evidence.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from .code_tasks import validate_code_tasks
from .polyglot_runner import TEST_PREFIX, validate_polyglot_project

MAX_CANDIDATES = 5
MAX_PLAN_TEXT = 800
_INFRASTRUCTURE_STATES = {
    "sandbox_unavailable", "resource_limit_or_timeout", "timeout",
    "evaluation_error", "cancelled",
}


def _required_text(value: Any, field: str, *, maximum: int = MAX_PLAN_TEXT) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    value = value.strip()
    if len(value) > maximum:
        raise ValueError(f"{field} exceeds {maximum} characters")
    return value


def _validate_plans(value: Any, maximum: int) -> list[dict[str, str]]:
    if not isinstance(value, list) or not value:
        raise ValueError("planner must return a non-empty list of improvement plans")
    if len(value) > maximum:
        raise ValueError(f"planner may return at most {maximum} plans")
    fields = ("title", "hypothesis", "change", "expected_benefit", "risk", "validation_focus")
    plans = []
    seen = set()
    for index, raw in enumerate(value):
        if not isinstance(raw, Mapping):
            raise TypeError(f"plan {index} must be a mapping")
        plan = {
            field: _required_text(raw.get(field), f"plan[{index}].{field}")
            for field in fields
        }
        signature = tuple(plan[field].casefold() for field in ("title", "hypothesis", "change"))
        if signature in seen:
            raise ValueError("planner returned duplicate improvement plans")
        seen.add(signature)
        plans.append(plan)
    return plans


def _evaluation_summary(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} evaluator must return a mapping")
    passed = value.get("passed")
    status = value.get("status")
    if not isinstance(passed, bool) or not isinstance(status, str) or not status:
        raise ValueError(f"{label} evaluator must return boolean passed and non-empty status")
    score = value.get("quality_score")
    if score is not None:
        if (not isinstance(score, (int, float)) or isinstance(score, bool)
                or not math.isfinite(score) or not 0.0 <= score <= 1.0):
            raise ValueError(f"{label} quality_score must be between 0 and 1")
        score = float(score)
    return {
        "passed": passed and status == "passed",
        "reported_passed": passed,
        "status": status,
        "quality_score": score,
        "return_code": value.get("return_code"),
        "diagnostic": str(value.get("stderr", ""))[:2000],
    }


def run_architect_improvement_cycle(
    task: Mapping[str, Any],
    project_files: Mapping[str, str],
    *,
    planner: Callable[[Mapping[str, Any], Mapping[str, Any]], Any],
    implementer: Callable[[Mapping[str, Any], Mapping[str, str], Mapping[str, Any], int], Mapping[str, str]],
    evaluator: Callable[..., Mapping[str, Any]],
    max_candidates: int = 3,
    timeout_seconds: float = 20.0,
) -> dict[str, Any]:
    """Plan, implement, and independently evaluate isolated project alternatives.

    Each candidate starts from the same immutable baseline. The protected test
    harness is copied from the host's baseline and cannot be supplied by the
    planner or implementer. A passing candidate replaces a failing baseline.
    If the baseline already passes, a candidate is adopted only when the host
    evaluator supplies a strictly higher quality_score. Without such a score,
    an already-passing baseline is preserved.
    """
    if not callable(planner) or not callable(implementer) or not callable(evaluator):
        raise TypeError("planner, implementer, and evaluator must be callable")
    if (isinstance(max_candidates, bool) or not isinstance(max_candidates, int)
            or not 1 <= max_candidates <= MAX_CANDIDATES):
        raise ValueError(f"max_candidates must be between 1 and {MAX_CANDIDATES}")
    if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 300):
        raise ValueError("timeout_seconds must be finite and between 0 and 300")

    records = validate_code_tasks([dict(task)])
    normalized_task = records[0]
    language = normalized_task["language"]
    baseline = validate_polyglot_project(language, dict(project_files))
    harness_paths = [path for path in baseline if path.startswith(TEST_PREFIX)]
    if len(harness_paths) != 1:
        raise ValueError("baseline must contain exactly one host-provided test harness")
    harness_path = harness_paths[0]
    baseline_result = _evaluation_summary(
        evaluator(language, dict(baseline), timeout_seconds=timeout_seconds),
        "baseline",
    )
    base_report = {
        "format": "origin-architect-improvement",
        "version": 1,
        "task_id": normalized_task["id"],
        "language": language,
        "baseline": baseline_result,
        "plans": [],
        "candidates": [],
        "accepted": False,
        "selected_candidate": None,
        "project_files": dict(baseline),
        "limitations": [
            "Passing tests establish only the supplied evaluator's coverage.",
            "Quality-score comparisons are meaningful only when the host evaluator defines a stable, trusted metric.",
            "This cycle changes project code; it does not update model weights or prove general intelligence gains.",
        ],
    }
    if baseline_result["status"] in _INFRASTRUCTURE_STATES:
        base_report["stop_reason"] = "baseline_evaluation_unavailable"
        return base_report

    plans = _validate_plans(planner(dict(normalized_task), dict(baseline_result)), max_candidates)
    base_report["plans"] = [
        {"candidate_id": f"candidate-{index + 1}", **plan}
        for index, plan in enumerate(plans)
    ]
    evaluated = []
    for index, plan in enumerate(plans):
        candidate_id = f"candidate-{index + 1}"
        row: dict[str, Any] = {"candidate_id": candidate_id, "plan_title": plan["title"]}
        try:
            proposed = implementer(
                dict(plan), dict(baseline), dict(baseline_result), index
            )
            if not isinstance(proposed, Mapping) or not proposed:
                raise ValueError("implementer must return a non-empty source-file mapping")
            if any(not isinstance(path, str) or path.startswith(TEST_PREFIX) for path in proposed):
                raise ValueError("candidate must not provide or modify protected test files")
            candidate_files = dict(proposed)
            candidate_files[harness_path] = baseline[harness_path]
            candidate_files = validate_polyglot_project(language, candidate_files)
            result = _evaluation_summary(
                evaluator(language, dict(candidate_files), timeout_seconds=timeout_seconds),
                candidate_id,
            )
            row["evaluation"] = result
            if result["status"] in _INFRASTRUCTURE_STATES:
                row["status"] = "evaluation_unavailable"
                base_report["candidates"].append(row)
                base_report["stop_reason"] = "candidate_evaluation_unavailable"
                break
            row["status"] = "passed" if result["passed"] else "rejected"
            if result["passed"]:
                evaluated.append((index, candidate_id, candidate_files, result))
        except (TypeError, ValueError) as error:
            row["status"] = "invalid_candidate"
            row["diagnostic"] = str(error)[:1000]
        except Exception as error:
            row["status"] = "evaluation_or_implementation_error"
            row["diagnostic"] = f"{type(error).__name__}: {error}"[:1000]
            base_report["candidates"].append(row)
            base_report["stop_reason"] = "candidate_execution_error"
            break
        base_report["candidates"].append(row)

    baseline_passed = baseline_result["passed"]
    eligible = []
    for item in evaluated:
        index, candidate_id, files, result = item
        score = result["quality_score"]
        if not baseline_passed:
            eligible.append(item)
        elif (baseline_result["quality_score"] is not None and score is not None
              and score > baseline_result["quality_score"]):
            eligible.append(item)

    if eligible:
        if baseline_passed:
            selected = max(eligible, key=lambda item: (item[3]["quality_score"], -item[0]))
        else:
            selected = max(
                eligible,
                key=lambda item: (
                    item[3]["quality_score"] if item[3]["quality_score"] is not None else -1.0,
                    -item[0],
                ),
            )
        _, candidate_id, selected_files, selected_result = selected
        base_report["accepted"] = True
        base_report["selected_candidate"] = {
            "candidate_id": candidate_id,
            "evaluation": selected_result,
        }
        base_report["project_files"] = dict(selected_files)
        base_report["stop_reason"] = "verified_improvement_selected"
    elif base_report.get("stop_reason") is None:
        base_report["stop_reason"] = (
            "baseline_preserved_no_verified_improvement"
            if baseline_passed else "no_candidate_passed"
        )
    return base_report
