"""Evidence-gated self-improvement proposals for ORIGIN reasoning.

This orchestration layer connects benchmark failures to candidate generation and
checkpoint promotion. It never trains weights itself and never deploys a
candidate. Candidate generators receive failure diagnostics without answer keys.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from .reasoning_feedback import build_reasoning_review_queue
from .reasoning_promotion import evaluate_reasoning_checkpoint_promotion


def _canonical_hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _review_signals(
    feedback: Iterable[Mapping[str, Any]] | None,
    failed_task_ids: set[str],
) -> list[dict[str, Any]]:
    signals: list[dict[str, Any]] = []
    for index, item in enumerate(feedback or []):
        if not isinstance(item, Mapping):
            raise TypeError(f"review feedback {index} must be a mapping")
        task_id = item.get("task_id")
        if task_id not in failed_task_ids:
            continue
        concerns = item.get("concerns", [])
        checks = item.get("suggested_checks", [])
        if (not isinstance(concerns, list) or any(not isinstance(v, str) for v in concerns)
                or not isinstance(checks, list) or any(not isinstance(v, str) for v in checks)):
            raise ValueError("review concerns and suggested_checks must be string lists")
        signals.append({
            "task_id": task_id,
            "concerns": [v[:500] for v in concerns[:10]],
            "suggested_checks": [v[:500] for v in checks[:10]],
        })
    return signals


def _write_proposals(records: list[dict[str, Any]], path: str | Path) -> Path:
    """Persist proposals idempotently while rejecting identity/content collisions."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    known: dict[str, str] = {}
    if destination.exists():
        for line_number, line in enumerate(destination.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid proposal JSONL at line {line_number}") from error
            if not isinstance(record, dict):
                raise ValueError(f"proposal JSONL line {line_number} must be an object")
            proposal_id = record.get("proposal_id")
            if not isinstance(proposal_id, str) or not proposal_id.strip():
                raise ValueError(f"proposal JSONL line {line_number} requires a non-empty proposal_id")
            if proposal_id in known:
                raise ValueError(f"duplicate proposal_id in existing store: {proposal_id}")
            known[proposal_id] = _canonical_hash(record)
            existing.append(record)

    new_ids: set[str] = set()
    for record in records:
        proposal_id = record.get("proposal_id")
        if not isinstance(proposal_id, str) or not proposal_id.strip():
            raise ValueError("new proposal requires a non-empty proposal_id")
        fingerprint = _canonical_hash(record)
        if proposal_id in known:
            if known[proposal_id] != fingerprint:
                raise ValueError(
                    f"proposal_id collision: stored content differs for {proposal_id}"
                )
            continue
        if proposal_id in new_ids:
            raise ValueError(f"duplicate proposal_id in current batch: {proposal_id}")
        existing.append(record)
        known[proposal_id] = fingerprint
        new_ids.add(proposal_id)

    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
                for item in existing),
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination


def run_reasoning_improvement_cycle(
    baseline_report: Mapping[str, Any],
    tasks: Iterable[Mapping[str, Any]],
    candidate_generator: Callable[[Mapping[str, Any]], Iterable[Mapping[str, Any]]],
    *,
    reviewer_feedback: Iterable[Mapping[str, Any]] | None = None,
    proposal_store_path: str | Path | None = None,
    max_candidates: int = 3,
    minimum_improvement: float = 0.01,
    maximum_regressions: int = 0,
    minimum_tasks: int = 20,
) -> dict[str, Any]:
    """Generate and evaluate bounded improvement proposals against one frozen baseline.

    Each generated item must contain candidate_id, change_summary, and a complete
    candidate_report produced on the same frozen validation task set. The
    generator receives no expected answers. Even an approved gate result is only
    eligible for human review; activation/deployment is deliberately external.
    """
    if not isinstance(candidate_generator, Callable):
        raise TypeError("candidate_generator must be callable")
    if (not isinstance(max_candidates, int) or isinstance(max_candidates, bool)
            or not 1 <= max_candidates <= 10):
        raise ValueError("max_candidates must be an integer between 1 and 10")
    if baseline_report.get("format") != "origin-reasoning-benchmark":
        raise ValueError("baseline_report must be an ORIGIN reasoning benchmark")
    if baseline_report.get("evaluation_split") != "validation":
        raise ValueError("self-improvement selection must use validation, never test")
    if not baseline_report.get("summary", {}).get("complete"):
        raise ValueError("baseline benchmark must be complete")

    queue = build_reasoning_review_queue(baseline_report, tasks)
    failed_ids = {item["task_id"] for item in queue["items"]}
    feedback_signals = _review_signals(reviewer_feedback, failed_ids)
    # Deliberately omit reference_answer and acceptable_reference_answers.
    failure_signals = [
        {
            "task_id": item["task_id"],
            "prompt": item["prompt"],
            "category": item["category"],
            "difficulty": item["difficulty"],
            "model_answer_diagnostic_only": item["model_answer"][:1000],
        }
        for item in queue["items"]
    ]
    generation_context = {
        "baseline_checkpoint_sha256": baseline_report.get("checkpoint_sha256"),
        "task_set_sha256": baseline_report["task_set_sha256"],
        "evaluation_split": "validation",
        "baseline_pass_rate": baseline_report["summary"]["pass_rate"],
        "failure_signals": failure_signals,
        "reviewer_feedback": feedback_signals,
        "candidate_limit": max_candidates,
        "instruction": (
            "Generate candidate improvements and evaluate them on exactly this frozen "
            "validation task set. Do not infer or fabricate reference answers. "
            "Return checkpoint identity and benchmark evidence."
        ),
    }

    generated = candidate_generator(generation_context)
    if isinstance(generated, (str, bytes, Mapping)) or not isinstance(generated, Iterable):
        raise TypeError("candidate_generator must return an iterable of candidate mappings")

    proposals: list[dict[str, Any]] = []
    seen_candidate_ids: set[str] = set()
    for index, item in enumerate(generated):
        if index >= max_candidates:
            break
        if not isinstance(item, Mapping):
            raise TypeError(f"candidate {index} must be a mapping")
        candidate_id = item.get("candidate_id")
        summary = item.get("change_summary")
        report = item.get("candidate_report")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError(f"candidate {index} requires a non-empty candidate_id")
        candidate_id = candidate_id.strip()
        if candidate_id in seen_candidate_ids:
            raise ValueError(f"duplicate candidate_id: {candidate_id}")
        seen_candidate_ids.add(candidate_id)
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError(f"candidate {candidate_id} requires a change_summary")
        if not isinstance(report, Mapping):
            raise ValueError(f"candidate {candidate_id} requires a candidate_report")

        try:
            gate = evaluate_reasoning_checkpoint_promotion(
                baseline_report,
                report,
                minimum_improvement=minimum_improvement,
                maximum_regressions=maximum_regressions,
                minimum_tasks=minimum_tasks,
            )
            reasons = list(gate["reasons"])
            approved = gate["approved"]
        except (TypeError, ValueError) as error:
            gate = None
            approved = False
            reasons = [f"invalid_candidate_evidence: {type(error).__name__}: {error}"]

        proposal_id = _canonical_hash({
            "baseline": baseline_report.get("checkpoint_sha256"),
            "task_set": baseline_report.get("task_set_sha256"),
            "candidate": candidate_id,
            "candidate_checkpoint": report.get("checkpoint_sha256"),
        })
        proposals.append({
            "format": "origin-reasoning-improvement-proposal",
            "version": 1,
            "proposal_id": proposal_id,
            "candidate_id": candidate_id,
            "change_summary": summary.strip()[:2000],
            "status": "eligible_pending_human_review" if approved else "rejected",
            "approved_by_gate": approved,
            "gate": gate,
            "reasons": reasons,
            "baseline_checkpoint_sha256": baseline_report.get("checkpoint_sha256"),
            "candidate_checkpoint_sha256": report.get("checkpoint_sha256"),
            "task_set_sha256": baseline_report.get("task_set_sha256"),
        })

    eligible = [item for item in proposals if item["approved_by_gate"]]
    best = max(
        eligible,
        key=lambda item: item["gate"]["pass_rate_delta"],
        default=None,
    )
    persisted_path = (
        str(_write_proposals(proposals, proposal_store_path))
        if proposal_store_path is not None else None
    )
    return {
        "format": "origin-reasoning-improvement-cycle",
        "version": 1,
        "baseline_checkpoint_sha256": baseline_report.get("checkpoint_sha256"),
        "task_set_sha256": baseline_report.get("task_set_sha256"),
        "failed_task_count": len(failure_signals),
        "review_signal_count": len(feedback_signals),
        "candidates_evaluated": len(proposals),
        "eligible_count": len(eligible),
        "rejected_count": len(proposals) - len(eligible),
        "recommended_proposal_id": best["proposal_id"] if best else None,
        "proposals": proposals,
        "proposal_store_path": persisted_path,
        "deployment_performed": False,
        "weights_modified": False,
        "limitations": [
            "Candidate generation and benchmark execution are supplied by the host; this function does not train weights.",
            "Only exact-match results on the frozen validation task set are used by this gate.",
            "An eligible proposal still requires human review, a separate untouched test run, and explicit deployment.",
            "Reviewer feedback is advisory and is never treated as a verified answer or training label.",
            "The proposal store rejects duplicate IDs and refuses to overwrite a stored ID with different content.",
        ],
    }
}
