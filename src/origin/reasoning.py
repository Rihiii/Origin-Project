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
    hypotheses = _string_list(plan.get("hypotheses", []), "plan.hypotheses")
    counterexamples = _string_list(plan.get("counterexamples", []), "plan.counterexamples")
    verification_steps = _string_list(plan.get("verification_steps", []), "plan.verification_steps")
    for field, items in (("hypotheses", hypotheses), ("counterexamples", counterexamples), ("verification_steps", verification_steps)):
        if len(items) > 20 or any(len(item) > 2000 for item in items):
            raise ValueError(f"plan.{field} must contain at most 20 items of at most 2000 characters")
    return {
        "objective": objective,
        "constraints": constraints,
        "unknowns": unknowns,
        "acceptance_criteria": criteria,
        "steps": steps,
        "hypotheses": hypotheses,
        "counterexamples": counterexamples,
        "verification_steps": verification_steps,
    }


def _copy_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Give each callback independent list values so one cannot mutate another's input."""
    return {
        "objective": plan["objective"],
        "constraints": list(plan["constraints"]),
        "unknowns": list(plan["unknowns"]),
        "acceptance_criteria": list(plan["acceptance_criteria"]),
        "steps": list(plan["steps"]),
        "hypotheses": list(plan.get("hypotheses", [])),
        "counterexamples": list(plan.get("counterexamples", [])),
        "verification_steps": list(plan.get("verification_steps", [])),
    }


def _candidate_rank(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
    """Rank by host evaluation first; reviewer advice is only a final tie-breaker."""
    evaluation = candidate["evaluation"]
    review = candidate["review"]
    return (
        evaluation["passed"],
        evaluation["score"],
        -len(evaluation["issues"]),
        -len(review["concerns"]),
        -len(review["suggested_checks"]),
    )


def _validate_candidate(candidate: Any, attempt: int, index: int) -> dict[str, Any]:
    if not isinstance(candidate, Mapping):
        raise TypeError("solver must return a mapping")
    answer = _non_empty_text(candidate.get("answer"), "candidate.answer")
    approach = _non_empty_text(
        candidate.get("approach", f"approach-{index + 1}"),
        "candidate.approach",
    )
    return {
        "candidate_id": f"a{attempt}-c{index + 1}",
        "approach": approach,
        "answer": answer,
    }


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
    status = _non_empty_text(evaluation.get("status", "unknown"), "evaluation.status")
    retryable = evaluation.get("retryable", True)
    if not isinstance(retryable, bool):
        raise ValueError("evaluation.retryable must be a boolean")
    diagnosis = evaluation.get("diagnosis")
    if diagnosis is not None:
        if not isinstance(diagnosis, Mapping):
            raise ValueError("evaluation.diagnosis must be a mapping or None")
        diagnosis = {
            "failure_class": _non_empty_text(diagnosis.get("failure_class"), "diagnosis.failure_class"),
            "suspected_root_cause": _non_empty_text(diagnosis.get("suspected_root_cause"), "diagnosis.suspected_root_cause"),
            "confidence": _non_empty_text(diagnosis.get("confidence"), "diagnosis.confidence"),
            "supporting_signals": _string_list(diagnosis.get("supporting_signals", []), "diagnosis.supporting_signals"),
            "recommended_checks": _string_list(diagnosis.get("recommended_checks", []), "diagnosis.recommended_checks"),
            "is_proven": diagnosis.get("is_proven") is True,
        }
    return {
        "passed": passed,
        "score": float(score),
        "evidence": evidence,
        "issues": issues,
        "feedback": feedback.strip(),
        "status": status,
        "retryable": retryable,
        "diagnosis": diagnosis,
    }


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
    ) -> dict[str, Any]:
        """Solve one task and return the selected answer plus an audit trace."""
        problem = _non_empty_text(problem, "problem")
        if context is None:
            context = {}
        if not isinstance(context, Mapping):
            raise TypeError("context must be a mapping")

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
                "tags": list(item["tags"]),
                "importance": item["importance"],
                "metadata": dict(item["metadata"]),
            }
            for item in retrieved_memories
        ]
        plan = _validate_plan(self.planner(problem, planning_context))
        rounds: list[dict[str, Any]] = []
        feedback = ""
        all_candidates: list[dict[str, Any]] = []
        stop_reason = "attempt_limit_reached"

        for attempt in range(1, self.max_attempts + 1):
            evaluated: list[dict[str, Any]] = []
            for index in range(self.candidate_count):
                raw_candidate = self.solver(
                    problem, _copy_plan(plan), index, attempt, feedback
                )
                candidate = _validate_candidate(raw_candidate, attempt, index)
                review: dict[str, Any] = {
                    "strengths": [], "concerns": [], "assumptions": [],
                    "suggested_checks": [], "status": "not_configured",
                }
                if self.reviewer is not None:
                    try:
                        review = {
                            **_validate_review(
                                self.reviewer(problem, _copy_plan(plan), dict(candidate))
                            ),
                            "status": "completed",
                        }
                    except Exception as error:
                        review["status"] = "unavailable"
                        review["error"] = f"{type(error).__name__}: {error}"[:500]
                evaluation = _validate_evaluation(
                    self.evaluator(problem, _copy_plan(plan), dict(candidate))
                )
                row = {**candidate, "review": review, "evaluation": evaluation}
                evaluated.append(row)
                all_candidates.append(row)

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
                        "issues": row["evaluation"]["issues"],
                        "evidence": row["evaluation"]["evidence"],
                        "diagnosis": row["evaluation"]["diagnosis"],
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

        if not all_candidates:
            raise RuntimeError("reasoning engine produced no candidates")
        ranked_candidates = sorted(
            all_candidates, key=_candidate_rank, reverse=True
        )
        best = ranked_candidates[0]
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

        candidate_comparison = [
            {
                "rank": rank,
                "candidate_id": row["candidate_id"],
                "approach": row["approach"],
                "evaluator_passed": row["evaluation"]["passed"],
                "evaluator_score": row["evaluation"]["score"],
                "evaluator_issue_count": len(row["evaluation"]["issues"]),
                "reviewer_concern_count": len(row["review"]["concerns"]),
                "reviewer_suggested_check_count": len(row["review"]["suggested_checks"]),
                "selected": row is best,
            }
            for rank, row in enumerate(ranked_candidates, start=1)
        ]
        return {
            "format": "origin-reasoning-result",
            "version": 1,
            "status": "accepted" if accepted else "unverified",
            "answer": best["answer"],
            "selected_candidate": {
                "candidate_id": best["candidate_id"],
                "approach": best["approach"],
                "selection_policy": (
                    "evaluator_pass_then_score_then_issue_count_then_advisory_review"
                ),
            },
            "candidate_comparison": candidate_comparison,
            "plan": _copy_plan(plan),
            "evaluation": dict(best["evaluation"]),
            "review": dict(best["review"]),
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
