"""Plan discriminating checks for competing Architect hypotheses.

This module ranks caller-supplied checks only. It never executes checks or
authenticates their results.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

MAX_CHECKS = 100
MAX_PLAN_SIZE = 10
MAX_COST = 10000.0


def plan_discriminating_checks(
    analysis: Mapping[str, Any],
    candidate_checks: list[Mapping[str, Any]],
    *,
    max_plan_size: int = 5,
) -> dict[str, Any]:
    """Greedily choose low-cost checks that separate the most hypothesis pairs."""
    if not isinstance(analysis, Mapping):
        raise ValueError("analysis must be a mapping")
    hypotheses = analysis.get("hypotheses")
    if not isinstance(hypotheses, list) or not hypotheses:
        raise ValueError("analysis must contain hypotheses")
    hypothesis_ids: list[str] = []
    for hypothesis in hypotheses:
        if not isinstance(hypothesis, Mapping):
            raise ValueError("each hypothesis must be a mapping")
        identifier = hypothesis.get("hypothesis_id")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("hypothesis_id must be non-empty text")
        if identifier in hypothesis_ids:
            raise ValueError("duplicate hypothesis_id")
        hypothesis_ids.append(identifier)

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
        if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or not 0 < cost <= MAX_COST:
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
        distinct = set(normalized.values())
        if len(distinct) < 2:
            raise ValueError("check must distinguish at least two hypotheses")
        validated.append({
            "check_id": check_id,
            "description": description.strip(),
            "estimated_cost": float(cost),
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
