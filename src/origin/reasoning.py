"""Bounded, evidence-driven reasoning orchestration for ORIGIN.

The engine coordinates planning, independent candidate generation, evaluation,
and bounded revision. It records a concise decision trace, not private
chain-of-thought. Real capability depends on the injected model and tools.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from .memory import MemoryStore


def _non_empty_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _string_list(value: Any, name: str, *, allow_empty: bool = True) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ValueError(f"{name} must be a list of non-empty strings")
    if not allow_empty and not value:
        raise ValueError(f"{name} must not be empty")
    return [item.strip() for item in value]


def _validate_plan(plan: Any) -> dict[str, Any]:
    if not isinstance(plan, Mapping):
        raise TypeError("planner must return a mapping")
    objective = _non_empty_text(plan.get("objective"), "plan.objective")
    constraints = _string_list(plan.get("constraints", []), "plan.constraints")
    unknowns = _string_list(plan.get("unknowns", []), "plan.unknowns")
    criteria = _string_list(
        plan.get("acceptance_criteria"), "plan.acceptance_criteria",
        allow_empty=False,
    )
    steps = _string_list(plan.get("steps"), "plan.steps", allow_empty=False)
    return {
        "objective": objective,
        "constraints": constraints,
        "unknowns": unknowns,
        "acceptance_criteria": criteria,
        "steps": steps,
    }


def _validate_formal_claims(claims: Any, name: str) -> list[dict[str, Any]]:
    if not isinstance(claims, list) or len(claims) > 16:
        raise ValueError(f"{name} must be a list of at most 16 claims")
    if any(not isinstance(item, Mapping) for item in claims):
        raise TypeError(f"every {name} item must be a mapping")
    return [dict(item) for item in claims]


def _validate_candidate(candidate: Any, attempt: int, index: int) -> dict[str, Any]:
    if not isinstance(candidate, Mapping):
        raise TypeError("solver must return a mapping")
    answer = _non_empty_text(candidate.get("answer"), "candidate.answer")
    approach = _non_empty_text(
        candidate.get("approach", f"approach-{index + 1}"),
        "candidate.approach",
    )
    result = {
        "candidate_id": f"a{attempt}-c{index + 1}",
        "approach": approach,
        "answer": answer,
    }
    formal_claims = candidate.get("formal_claims")
    if formal_claims is not None:
        result["formal_claims"] = _validate_formal_claims(
            formal_claims, "candidate.formal_claims"
        )
    return result


def _evaluation_failure_category(evaluation: Mapping[str, Any]) -> str:
    """Classify evaluation outcomes using structured status, never issue wording."""
    if evaluation.get("passed") is True:
        return "none"
    status = evaluation.get("status")
    if status == "evaluator_unavailable":
        return "evaluator_unavailable"
    if status == "invalid_evaluator_response":
        return "evaluator_contract_error"
    formal = evaluation.get("formal_verification")
    if isinstance(formal, Mapping) and formal.get("status") not in {
        "proved", "verified_with_scoped_claims", "no_claims"
    }:
        return "formal_verification_failed"
    if evaluation.get("retryable") is False:
        return "non_retryable_rejection"
    return "candidate_quality_failure"


def _evaluate_candidate_safely(
    evaluator: Callable[..., Mapping[str, Any]],
    problem: str,
    plan: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the trusted gate without allowing evaluator outages to crash or pass."""
    try:
        raw = evaluator(problem, plan, candidate)
    except Exception as error:
        result = {
            "passed": False,
            "score": 0.0,
            "evidence": [],
            "issues": ["Trusted evaluator failed; candidate was blocked."],
            "feedback": "Evaluation was unavailable. No candidate can be accepted.",
            "status": "evaluator_unavailable",
            "retryable": False,
            "error_type": type(error).__name__,
        }
        result["failure_category"] = "evaluator_unavailable"
        return result

    try:
        result = _validate_evaluation(raw)
    except (TypeError, ValueError) as error:
        result = {
            "passed": False,
            "score": 0.0,
            "evidence": [],
            "issues": ["Trusted evaluator returned an invalid response; candidate was blocked."],
            "feedback": "The evaluator response did not satisfy the required contract.",
            "status": "invalid_evaluator_response",
            "retryable": False,
            "error_type": type(error).__name__,
        }
        result["failure_category"] = "evaluator_contract_error"
        return result

    result["failure_category"] = _evaluation_failure_category(result)
    return result


def _validate_evaluation(evaluation: Any) -> dict[str, Any]:
    if not isinstance(evaluation, Mapping):
        raise TypeError("evaluator must return a mapping")
    passed = evaluation.get("passed")
    score = evaluation.get("score")
    if not isinstance(passed, bool):
        raise ValueError("evaluation.passed must be a boolean")
    if (not isinstance(score, (int, float)) or isinstance(score, bool)
            or not math.isfinite(score) or not 0.0 <= score <= 1.0):
        raise ValueError("evaluation.score must be finite and between 0 and 1")
    evidence = _string_list(evaluation.get("evidence", []), "evaluation.evidence")
    issues = _string_list(evaluation.get("issues", []), "evaluation.issues")
    feedback = evaluation.get("feedback", "")
    if not isinstance(feedback, str):
        raise ValueError("evaluation.feedback must be text")
    retryable = evaluation.get("retryable", True)
    if not isinstance(retryable, bool):
        raise ValueError("evaluation.retryable must be a boolean")
    status = evaluation.get("status", "unknown")
    if not isinstance(status, str) or not status.strip():
        raise ValueError("evaluation.status must be non-empty text")
    result = {
        "passed": passed,
        "score": float(score),
        "evidence": evidence,
        "issues": issues,
        "feedback": feedback.strip(),
        "status": status.strip(),
        "retryable": retryable,
    }
    formal_verification = evaluation.get("formal_verification")
    if formal_verification is not None:
        if not isinstance(formal_verification, Mapping):
            raise ValueError("evaluation.formal_verification must be a mapping")
        result["formal_verification"] = dict(formal_verification)
    return result


def _validate_review(review: Any) -> dict[str, Any]:
    """Normalize advisory critique; it is never proof of correctness."""
    if not isinstance(review, Mapping):
        raise TypeError("reviewer must return a mapping")
    return {
        "strengths": _string_list(review.get("strengths", []), "review.strengths"),
        "concerns": _string_list(review.get("concerns", []), "review.concerns"),
        "assumptions": _string_list(review.get("assumptions", []), "review.assumptions"),
        "suggested_checks": _string_list(
            review.get("suggested_checks", []), "review.suggested_checks"
        ),
    }


class ReasoningEngine:
    """Run a bounded plan -> critique -> candidates -> evaluate -> revise workflow.

    Callbacks are deliberately injected:
      planner(problem, context) -> structured plan
      solver(problem, plan, approach_index, attempt, feedback) -> candidate
      reviewer(problem, plan, candidate) -> advisory critique (optional)
      evaluator(problem, plan, candidate) -> evidence-backed evaluation

    Reviewer output is untrusted advice, never verification. The evaluator
    remains the sole acceptance gate and should use trusted tests or tools.
    """

    def __init__(
        self,
        planner: Callable[..., Mapping[str, Any]],
        solver: Callable[..., Mapping[str, Any]],
        evaluator: Callable[..., Mapping[str, Any]],
        *,
        max_attempts: int = 2,
        candidate_count: int = 2,
        minimum_score: float = 0.7,
        reviewer: Callable[..., Mapping[str, Any]] | None = None,
        memory_store: MemoryStore | None = None,
        memory_limit: int = 3,
    ) -> None:
        for name, callback in (
            ("planner", planner), ("solver", solver), ("evaluator", evaluator)
        ):
            if not callable(callback):
                raise TypeError(f"{name} must be callable")
        if (not isinstance(max_attempts, int) or isinstance(max_attempts, bool)
                or not 1 <= max_attempts <= 5):
            raise ValueError("max_attempts must be an integer between 1 and 5")
        if (not isinstance(candidate_count, int) or isinstance(candidate_count, bool)
                or not 1 <= candidate_count <= 5):
            raise ValueError("candidate_count must be an integer between 1 and 5")
        if (not isinstance(minimum_score, (int, float))
                or isinstance(minimum_score, bool)
                or not math.isfinite(minimum_score)
                or not 0.0 <= minimum_score <= 1.0):
            raise ValueError("minimum_score must be between 0 and 1")
        self.planner = planner
        self.solver = solver
        self.evaluator = evaluator
        self.max_attempts = max_attempts
        self.candidate_count = candidate_count
        if reviewer is not None and not callable(reviewer):
            raise TypeError("reviewer must be callable or None")
        self.reviewer = reviewer
        if memory_store is not None and not isinstance(memory_store, MemoryStore):
            raise TypeError("memory_store must be a MemoryStore or None")
        if (not isinstance(memory_limit, int) or isinstance(memory_limit, bool)
                or not 0 <= memory_limit <= 10):
            raise ValueError("memory_limit must be between 0 and 10")
        self.memory_store = memory_store
        self.memory_limit = memory_limit
        self.minimum_score = float(minimum_score)

    def solve(
        self,
        problem: str,
        *,
        context: Mapping[str, Any] | None = None,
        required_formal_claims: list[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Solve one task; caller-required formal claims are attached to every candidate."""
        problem = _non_empty_text(problem, "problem")
        if context is None:
            context = {}
        if not isinstance(context, Mapping):
            raise TypeError("context must be a mapping")
        required_claims = (
            _validate_formal_claims(required_formal_claims, "required_formal_claims")
            if required_formal_claims is not None else []
        )

        planning_context = dict(context)
        retrieved_memories = (
            self.memory_store.search(
                problem, limit=self.memory_limit, category="reasoning_verified"
            )
            if self.memory_store is not None and self.memory_limit else []
        )
        planning_context["verified_experiences"] = [
            {
                "content": item["content"],
                "tags": item["tags"],
                "importance": item["importance"],
                "metadata": item["metadata"],
            }
            for item in retrieved_memories
        ]
        if required_claims:
            planning_context["required_formal_claims"] = [
                dict(item) for item in required_claims
            ]
        plan = _validate_plan(self.planner(problem, planning_context))
        if required_claims:
            # The planner and solver see the caller's obligations, while the
            # evaluator still independently checks the same immutable inputs.
            plan["required_formal_claims"] = [dict(item) for item in required_claims]
        rounds: list[dict[str, Any]] = []
        feedback = ""
        best: dict[str, Any] | None = None
        stop_reason = "attempt_limit_reached"

        for attempt in range(1, self.max_attempts + 1):
            evaluated: list[dict[str, Any]] = []
            for index in range(self.candidate_count):
                raw_candidate = self.solver(
                    problem, dict(plan), index, attempt, feedback
                )
                candidate = _validate_candidate(raw_candidate, attempt, index)
                if required_claims:
                    optional_claims = candidate.get("formal_claims", [])
                    optional_budget = max(0, 16 - len(required_claims))
                    candidate["formal_claims"] = [
                        *optional_claims[:optional_budget],
                        *required_claims,
                    ]
                review: dict[str, Any] = {
                    "strengths": [], "concerns": [], "assumptions": [],
                    "suggested_checks": [], "status": "not_configured",
                }
                if self.reviewer is not None:
                    try:
                        review = {
                            **_validate_review(
                                self.reviewer(problem, dict(plan), dict(candidate))
                            ),
                            "status": "completed",
                        }
                    except Exception as error:
                        # Critique is advisory. A reviewer outage must not
                        # bypass or replace the trusted evaluator.
                        review["status"] = "unavailable"
                        review["error"] = f"{type(error).__name__}: {error}"[:500]
                evaluation = _evaluate_candidate_safely(
                    self.evaluator, problem, dict(plan), dict(candidate)
                )
                row = {**candidate, "review": review, "evaluation": evaluation}
                evaluated.append(row)
                if best is None or (
                    evaluation["passed"], evaluation["score"]
                ) > (
                    best["evaluation"]["passed"], best["evaluation"]["score"]
                ):
                    best = row

                # Infrastructure failures cannot be repaired by generating
                # more candidates. Stop immediately instead of wasting model
                # calls and repeating the same unavailable evaluation.
                if not evaluation["retryable"]:
                    break

            rounds.append({
                "attempt": attempt,
                "candidates": [
                    {
                        "candidate_id": row["candidate_id"],
                        "approach": row["approach"],
                        "passed": row["evaluation"]["passed"],
                        "score": row["evaluation"]["score"],
                        "status": row["evaluation"]["status"],
                        "retryable": row["evaluation"]["retryable"],
                        "failure_category": row["evaluation"]["failure_category"],
                        "issues": row["evaluation"]["issues"],
                        "evidence": row["evaluation"]["evidence"],
                        **(
                            {"formal_verification": row["evaluation"]["formal_verification"]}
                            if "formal_verification" in row["evaluation"] else {}
                        ),
                        "review": row["review"],
                    }
                    for row in evaluated
                ],
            })
            accepted = [
                row for row in evaluated
                if row["evaluation"]["passed"]
                and row["evaluation"]["score"] >= self.minimum_score
            ]
            if accepted:
                stop_reason = "verified_candidate_found"
                break
            if any(not row["evaluation"]["retryable"] for row in evaluated):
                stop_reason = "evaluation_not_retryable"
                break

            feedback_items = []
            for row in evaluated:
                issues = row["evaluation"]["issues"]
                if issues:
                    feedback_items.extend(issues)
                if row["evaluation"]["feedback"]:
                    feedback_items.append(row["evaluation"]["feedback"])
                if row["evaluation"]["failure_category"] != "none":
                    feedback_items.append(
                        "Failure category: " + row["evaluation"]["failure_category"]
                    )
                feedback_items.extend(
                    "Reviewer concern: " + item
                    for item in row["review"]["concerns"]
                )
                feedback_items.extend(
                    "Reviewer suggested check: " + item
                    for item in row["review"]["suggested_checks"]
                )
            feedback = "\n".join(dict.fromkeys(feedback_items))[:4000]
            if not feedback:
                feedback = (
                    "No candidate met the acceptance threshold. Reconsider the "
                    "approach and explicitly address the acceptance criteria."
                )

        if best is None:
            raise RuntimeError("reasoning engine produced no candidates")
        accepted = (
            best["evaluation"]["passed"]
            and best["evaluation"]["score"] >= self.minimum_score
        )
        memory_record = None
        if accepted and self.memory_store is not None:
            evidence_text = "; ".join(best["evaluation"]["evidence"])[:1200]
            memory_content = (
                f"Problem: {problem[:1200]}\n"
                f"Verified answer: {best['answer'][:2000]}\n"
                f"Evaluator evidence: {evidence_text}"
            )[:4000]
            memory_record = self.memory_store.add(
                memory_content,
                category="reasoning_verified",
                tags=["verified", "reasoning", best["approach"][:80]],
                importance=4,
                metadata={
                    "verification_status": "passed",
                    "evaluation_score": best["evaluation"]["score"],
                    "evidence": best["evaluation"]["evidence"][:5],
                },
            )
        elif self.memory_store is not None:
            # Failures are retained separately as diagnostics, never retrieved
            # as verified experience or treated as correct training targets.
            diagnostics = best["evaluation"]["issues"] or [best["evaluation"]["feedback"]]
            diagnostic_text = "; ".join(item for item in diagnostics if item)[:1000]
            if diagnostic_text:
                self.memory_store.add(
                    f"Unverified problem: {problem[:800]}\nDiagnostic: {diagnostic_text}",
                    category="reasoning_diagnostics",
                    tags=["unverified", "diagnostic"],
                    importance=2,
                    metadata={"verification_status": "unverified"},
                )

        return {
            "format": "origin-reasoning-result",
            "version": 1,
            "status": "accepted" if accepted else "unverified",
            "answer": best["answer"],
            "selected_candidate": {
                "candidate_id": best["candidate_id"],
                "approach": best["approach"],
            },
            "plan": plan,
            "evaluation": best["evaluation"],
            "review": best["review"],
            "memory": {
                "enabled": self.memory_store is not None,
                "retrieved_count": len(retrieved_memories),
                "saved_verified_experience": memory_record is not None,
                "saved_memory_id": memory_record["id"] if memory_record else None,
            },
            "attempts_used": len(rounds),
            "candidate_count_per_attempt": self.candidate_count,
            "stop_reason": stop_reason,
            "decision_trace": rounds,
            "limitations": [
                "The engine coordinates callbacks; it does not create reasoning ability by itself.",
                "Evaluation quality depends on the evaluator and its evidence.",
                "An unverified result must not be presented as proven correct.",
                "The trace summarizes decisions and evidence; it is not private chain-of-thought.",
            ],
        }
