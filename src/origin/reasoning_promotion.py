"""Evidence gate for selecting ORIGIN reasoning checkpoints.

This module makes a validation-only promotion decision. It never copies or
activates weights; deployment remains an explicit host-side operation.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping

from .reasoning_benchmark import compare_reasoning_benchmarks


_SHA256 = re.compile(r"[0-9a-f]{64}")


def evaluate_reasoning_checkpoint_promotion(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    minimum_improvement: float = 0.01,
    maximum_regressions: int = 0,
    minimum_tasks: int = 20,
) -> dict[str, Any]:
    """Return a conservative checkpoint promotion decision from validation runs.

    The test split is deliberately rejected. A promotion requires distinct,
    identifiable checkpoints, complete runs, a sufficiently large frozen task
    set, enough aggregate improvement, and no more than the allowed regressions.
    """
    if (not isinstance(minimum_improvement, (int, float))
            or isinstance(minimum_improvement, bool)
            or not math.isfinite(minimum_improvement)):
        raise TypeError("minimum_improvement must be a finite number")
    if not 0.0 <= minimum_improvement <= 1.0:
        raise ValueError("minimum_improvement must be between 0 and 1")
    if (not isinstance(maximum_regressions, int)
            or isinstance(maximum_regressions, bool)
            or maximum_regressions < 0):
        raise ValueError("maximum_regressions must be a non-negative integer")
    if (not isinstance(minimum_tasks, int)
            or isinstance(minimum_tasks, bool)
            or minimum_tasks < 1):
        raise ValueError("minimum_tasks must be a positive integer")

    comparison = compare_reasoning_benchmarks(baseline, candidate)
    reasons: list[str] = []
    if comparison["evaluation_split"] != "validation":
        reasons.append("promotion decisions must use the validation split, never test")

    baseline_hash = comparison["baseline_checkpoint_sha256"]
    candidate_hash = comparison["candidate_checkpoint_sha256"]
    if not isinstance(baseline_hash, str) or not _SHA256.fullmatch(baseline_hash):
        reasons.append("baseline checkpoint hash must be a 64-character lowercase SHA-256")
    if not isinstance(candidate_hash, str) or not _SHA256.fullmatch(candidate_hash):
        reasons.append("candidate checkpoint hash must be a 64-character lowercase SHA-256")
    if (
        isinstance(baseline_hash, str)
        and isinstance(candidate_hash, str)
        and _SHA256.fullmatch(baseline_hash)
        and _SHA256.fullmatch(candidate_hash)
        and baseline_hash == candidate_hash
    ):
        reasons.append("baseline and candidate checkpoint hashes must differ")

    baseline_tasks = baseline.get("summary", {}).get("tasks", 0)
    candidate_tasks = candidate.get("summary", {}).get("tasks", 0)
    if (not isinstance(baseline_tasks, int) or isinstance(baseline_tasks, bool)
            or baseline_tasks < minimum_tasks):
        reasons.append(f"validation task count is below the required minimum ({minimum_tasks})")
    if candidate_tasks != baseline_tasks:
        reasons.append("baseline and candidate validation task counts differ")

    regressions = len(comparison["regressed_tasks"])
    if regressions > maximum_regressions:
        reasons.append(
            f"regressions ({regressions}) exceed the allowed maximum ({maximum_regressions})"
        )
    if comparison["pass_rate_delta"] < minimum_improvement:
        reasons.append(
            f"pass-rate improvement ({comparison['pass_rate_delta']:.4f}) "
            f"is below the required minimum ({minimum_improvement:.4f})"
        )

    approved = not reasons
    return {
        "format": "origin-reasoning-promotion-gate",
        "version": 1,
        "decision": "eligible_for_promotion" if approved else "rejected",
        "approved": approved,
        "evaluation_split": comparison["evaluation_split"],
        "task_set_sha256": comparison["task_set_sha256"],
        "baseline_checkpoint_sha256": baseline_hash,
        "candidate_checkpoint_sha256": candidate_hash,
        "task_count": baseline_tasks,
        "baseline_pass_rate": comparison["baseline_pass_rate"],
        "candidate_pass_rate": comparison["candidate_pass_rate"],
        "pass_rate_delta": comparison["pass_rate_delta"],
        "improved_tasks": comparison["improved_tasks"],
        "regressed_tasks": comparison["regressed_tasks"],
        "unchanged_tasks": comparison["unchanged_tasks"],
        "regression_count": regressions,
        "policy": {
            "minimum_improvement": float(minimum_improvement),
            "maximum_regressions": maximum_regressions,
            "minimum_tasks": minimum_tasks,
        },
        "reasons": reasons,
        "limitations": [
            "Eligibility is not automatic deployment or proof of general reasoning improvement.",
            "The decision is valid only for the recorded frozen validation task set and scoring rule.",
            "Checkpoint hashes identify files but do not prove the benchmark solver loaded those files.",
            "A separate untouched test evaluation and human review are still required before release.",
        ],
    }
