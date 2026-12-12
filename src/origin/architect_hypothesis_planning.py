"""Plan and interpret discriminating checks for Architect hypotheses.

This module ranks caller-supplied checks and interprets caller-reported results.
It never executes checks or authenticates their results.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

MAX_CHECKS = 100
MAX_PLAN_SIZE = 10
MAX_COST = 10000.0
MAX_RESULTS = 100


def _validated_hypothesis_ids(analysis: Mapping[str, Any]) -> list[str]:
    if not isinstance(analysis, Mapping):
        raise ValueError("analysis must be a mapping")
    hypotheses = analysis.get("hypotheses")
    if not isinstance(hypotheses, list) or not hypotheses:
        raise ValueError("analysis must contain hypotheses")
    identifiers = []
    for hypothesis in hypotheses:
        if not isinstance(hypothesis, Mapping):
            raise ValueError("each hypothesis must be a mapping")
        identifier = hypothesis.get("hypothesis_id")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("hypothesis_id must be non-empty text")
        if identifier in identifiers:
            raise ValueError("duplicate hypothesis_id")
        identifiers.append(identifier)
    return identifiers


def plan_discriminating_checks(
    analysis: Mapping[str, Any],
    candidate_checks: list[Mapping[str, Any]],
    *,
    max_plan_size: int = 5,
) -> dict[str, Any]:
    """Greedily choose low-cost checks that separate the most hypothesis pairs."""
    hypothesis_ids = _validated_hypothesis_ids(analysis)
    if isinstance(max_plan_size, bool) or not isinstance(max_plan_size, int) or not 1 <= max_plan_size <= MAX_PLAN_SIZE:
        raise ValueError("max_plan_size must be between 1 and 10")
    if not isinstance(candidate_checks, list) or len(candidate_checks) > MAX_CHECKS:
        raise ValueError("candidate_checks must be a list of at most 100 checks")

    validated = []
    seen_ids = set()
    for check in candidate_checks:
        if not isinstance(check, Mapping):
            raise ValueError("each check must be a mapping")
        check_id = check.get("check_id")
        description = check.get("description")
        cost = check.get("estimated_cost")
        outcomes = check.get("expected_outcomes")
        if not isinstance(check_id, str) or not check_id.strip() or len(check_id) > 100:
            raise ValueError("check_id must be non-empty text up to 100 characters")
        if check_id in seen_ids:
            raise ValueError("duplicate check_id")
        seen_ids.add(check_id)
        if not isinstance(description, str) or not description.strip() or len(description) > 500:
            raise ValueError("description must be non-empty text up to 500 characters")
        if isinstance(cost, bool) or not isinstance(cost, (int, float)):
            raise ValueError("estimated_cost must be finite and between 0 and 10000")
        try:
            numeric_cost = float(cost)
        except (OverflowError, ValueError):
            raise ValueError("estimated_cost must be finite and between 0 and 10000") from None
        if not math.isfinite(numeric_cost) or not 0 < numeric_cost <= MAX_COST:
            raise ValueError("estimated_cost must be finite and between 0 and 10000")
        if not isinstance(outcomes, Mapping) or len(outcomes) < 2:
            raise ValueError("expected_outcomes must map at least two hypotheses")
        normalized = {}
        for identifier, outcome in outcomes.items():
            if identifier not in hypothesis_ids:
                raise ValueError("check references unknown hypothesis")
            if not isinstance(outcome, str) or not outcome.strip() or len(outcome) > 120:
                raise ValueError("expected outcomes must be non-empty text up to 120 characters")
            normalized[identifier] = outcome.strip()
        if len(set(normalized.values())) < 2:
            raise ValueError("check must distinguish at least two hypotheses")
        validated.append({
            "check_id": check_id,
            "description": description.strip(),
            "estimated_cost": numeric_cost,
            "expected_outcomes": normalized,
        })

    all_pairs = {
        (left, right)
        for index, left in enumerate(hypothesis_ids)
        for right in hypothesis_ids[index + 1:]
    }
    if not validated or not all_pairs:
        return {
            "planning_state": "insufficient_evidence",
            "selected_checks": [],
            "separable_pair_count": 0,
            "total_hypothesis_pairs": len(all_pairs),
            "pair_coverage": 0.0,
            "execution_authorized": False,
            "cause_proven": False,
        }

    remaining = list(validated)
    separated = set()
    selected = []
    while remaining and len(selected) < max_plan_size:
        ranked = []
        for check in remaining:
            outcomes = check["expected_outcomes"]
            newly_separated = {
                pair for pair in all_pairs - separated
                if pair[0] in outcomes and pair[1] in outcomes
                and outcomes[pair[0]] != outcomes[pair[1]]
            }
            gain = len(newly_separated)
            if gain:
                ranked.append((-(gain / check["estimated_cost"]), -gain, check["estimated_cost"], check["check_id"], check, newly_separated))
        if not ranked:
            break
        ranked.sort(key=lambda item: item[:4])
        chosen = ranked[0]
        check, new_pairs = chosen[4], chosen[5]
        selected.append({
            **check,
            "newly_separated_pair_count": len(new_pairs),
            "selection_basis": "maximum_new_pair_separation_per_estimated_cost",
        })
        separated.update(new_pairs)
        remaining.remove(check)

    coverage = len(separated) / len(all_pairs)
    return {
        "planning_state": "plan_only" if selected else "insufficient_evidence",
        "selected_checks": selected,
        "separable_pair_count": len(separated),
        "total_hypothesis_pairs": len(all_pairs),
        "pair_coverage": round(coverage, 6),
        "unseparated_pairs": [list(pair) for pair in sorted(all_pairs - separated)],
        "execution_authorized": False,
        "cause_proven": False,
        "evidence_authority": "caller_supplied_check_estimates_not_authenticated",
        "human_review_required": True,
    }


def evaluate_discriminating_check_results(
    analysis: Mapping[str, Any],
    plan: Mapping[str, Any],
    check_results: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare caller-reported outcomes with predictions; this is not authentication."""
    from .architect_lessons import evaluate_failure_hypothesis_evidence

    hypothesis_ids = _validated_hypothesis_ids(analysis)
    if not isinstance(plan, Mapping) or plan.get("planning_state") != "plan_only":
        raise ValueError("plan must be a generated plan_only result")
    planned = plan.get("selected_checks")
    if not isinstance(planned, list) or not planned:
        raise ValueError("plan must contain selected checks")
    expected_by_check = {}
    for item in planned:
        if not isinstance(item, Mapping):
            raise ValueError("planned check must be a mapping")
        check_id = item.get("check_id")
        expected = item.get("expected_outcomes")
        if not isinstance(check_id, str) or check_id in expected_by_check:
            raise ValueError("planned check IDs must be unique text")
        if not isinstance(expected, Mapping):
            raise ValueError("planned check expected_outcomes must be a mapping")
        expected_by_check[check_id] = expected

    if not isinstance(check_results, list) or len(check_results) > MAX_RESULTS:
        raise ValueError("check_results must be a list of at most 100 results")
    seen_results = set()
    observations = []
    matched = 0
    mismatched = 0
    inconclusive = 0
    for result in check_results:
        if not isinstance(result, Mapping):
            raise ValueError("each check result must be a mapping")
        check_id = result.get("check_id")
        actual = result.get("actual_outcome")
        evidence_ref = result.get("evidence_ref")
        if not isinstance(check_id, str) or check_id not in expected_by_check:
            raise ValueError("result references an unknown or unplanned check")
        if check_id in seen_results:
            raise ValueError("duplicate check result")
        seen_results.add(check_id)
        if not isinstance(actual, str) or not actual.strip() or len(actual) > 120:
            raise ValueError("actual_outcome must be non-empty text up to 120 characters")
        if not isinstance(evidence_ref, str) or not evidence_ref.strip() or len(evidence_ref) > 160:
            raise ValueError("evidence_ref must be non-empty text up to 160 characters")
        expected = expected_by_check[check_id]
        if actual.strip().casefold() in {"unknown", "inconclusive", "not_run", "error"}:
            inconclusive += 1
            continue
        for hypothesis_id, predicted in expected.items():
            if hypothesis_id not in hypothesis_ids:
                raise ValueError("planned check references unknown hypothesis")
            outcome = "supports" if actual.strip() == predicted else "contradicts"
            matched += outcome == "supports"
            mismatched += outcome == "contradicts"
            observations.append({
                "hypothesis_id": hypothesis_id,
                "outcome": outcome,
                "evidence_ref": f"{evidence_ref}:{hypothesis_id}",
            })

    evaluation = evaluate_failure_hypothesis_evidence(analysis, observations)
    return {
        "evaluation_state": evaluation["evaluation_state"],
        "ranked_hypotheses": evaluation["ranked_hypotheses"],
        "result_summary": {
            "checks_reported": len(seen_results),
            "checks_planned": len(expected_by_check),
            "predictions_matched": matched,
            "predictions_mismatched": mismatched,
            "inconclusive_checks": inconclusive,
            "not_reported_check_ids": sorted(set(expected_by_check) - seen_results),
        },
        "cause_proven": False,
        "repair_authorized": False,
        "evidence_authority": "caller_reported_results_not_authenticated",
        "human_review_required": True,
    }
