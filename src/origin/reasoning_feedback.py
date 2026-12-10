"""Human-reviewed feedback pipeline for ORIGIN reasoning failures.

Model outputs are retained as diagnostic evidence only. They are never used as
training targets. A reviewer must explicitly approve a reference answer and
record supporting evidence before an item can enter an approved dataset.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .reasoning_benchmark import validate_reasoning_tasks, _hash, _normalize_answer


def build_reasoning_review_queue(
    benchmark_report: Mapping[str, Any],
    tasks: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Create pending-review items for failed benchmark tasks."""
    if benchmark_report.get("format") != "origin-reasoning-benchmark":
        raise ValueError("not an ORIGIN reasoning benchmark report")
    if not benchmark_report.get("summary", {}).get("complete"):
        raise ValueError("incomplete benchmark reports cannot create feedback queues")

    records = validate_reasoning_tasks(tasks)
    manifest = [
        {key: task[key] for key in (
            "id", "prompt", "category", "difficulty",
            "expected_answer", "acceptable_answers"
        )}
        for task in records
    ]
    task_hash = _hash(manifest)
    if task_hash != benchmark_report.get("task_set_sha256"):
        raise ValueError("task dataset does not match the benchmark manifest")

    task_by_id = {task["id"]: task for task in records}
    result_rows = benchmark_report.get("results")
    if not isinstance(result_rows, list):
        raise ValueError("benchmark results must be a list")
    queue_items = []
    seen: set[str] = set()
    for row in result_rows:
        if not isinstance(row, Mapping) or row.get("id") not in task_by_id:
            raise ValueError("benchmark contains an unknown or malformed task result")
        task_id = row["id"]
        if task_id in seen:
            raise ValueError(f"duplicate benchmark result: {task_id}")
        seen.add(task_id)
        if row.get("passed") is True:
            continue
        task = task_by_id[task_id]
        queue_items.append({
            "source_task_set_sha256": task_hash,
            "feedback_id": hashlib.sha256(
                f'{task_hash}:{benchmark_report.get("checkpoint_sha256")}:{task_id}'.encode("utf-8")
            ).hexdigest(),
            "task_id": task_id,
            "prompt": task["prompt"],
            "category": task["category"],
            "difficulty": task["difficulty"],
            "model_answer": row.get("answer", ""),
            "reference_answer": task["expected_answer"],
            "acceptable_reference_answers": task["acceptable_answers"],
            "status": "pending_review",
            "review": None,
        })
    if seen != set(task_by_id):
        raise ValueError("benchmark results do not cover the complete task set")
    return {
        "format": "origin-reasoning-review-queue",
        "version": 1,
        "task_set_sha256": task_hash,
        "checkpoint_sha256": benchmark_report.get("checkpoint_sha256"),
        "evaluation_split": benchmark_report.get("evaluation_split"),
        "items": queue_items,
        "summary": {"failed_items": len(queue_items), "approved_items": 0},
        "policy": "Model answers are diagnostic only and must never become training targets.",
    }


def approve_reasoning_feedback_item(
    item: Mapping[str, Any],
    *,
    reviewer: str,
    verified_answer: str,
    evidence: str,
) -> dict[str, Any]:
    """Approve a feedback item only with explicit human review and evidence."""
    if item.get("status") != "pending_review":
        raise ValueError("only pending review items can be approved")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("reviewer must be non-empty text")
    if not isinstance(evidence, str) or len(evidence.strip()) < 12:
        raise ValueError("evidence must contain at least 12 non-whitespace characters")
    if not isinstance(verified_answer, str) or not verified_answer.strip():
        raise ValueError("verified_answer must be non-empty text")

    accepted = {
        _normalize_answer(item.get("reference_answer", "")),
        *(
            _normalize_answer(value)
            for value in item.get("acceptable_reference_answers", [])
        ),
    }
    if _normalize_answer(verified_answer) not in accepted:
        raise ValueError("verified answer must match a trusted reference answer")
    approved = dict(item)
    approved["status"] = "approved"
    approved["training_target"] = verified_answer.strip()
    approved["review"] = {
        "reviewer": reviewer.strip(),
        "evidence": evidence.strip(),
        "decision": "approved",
    }
    # Explicitly omit the model's failed answer from the training target.
    return approved


def collect_approved_reasoning_feedback(
    items: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return only approved, evidence-backed training records."""
    approved = []
    seen: set[str] = set()
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise TypeError(f"feedback item {index} must be a mapping")
        if item.get("status") != "approved":
            continue
        review = item.get("review")
        target = item.get("training_target")
        if (
            not isinstance(review, Mapping)
            or review.get("decision") != "approved"
            or not isinstance(review.get("reviewer"), str)
            or not review["reviewer"].strip()
            or not isinstance(review.get("evidence"), str)
            or len(review["evidence"].strip()) < 12
            or not isinstance(target, str)
            or not target.strip()
        ):
            raise ValueError(f"approved feedback item {index} lacks valid review evidence")
        feedback_id = item.get("feedback_id")
        if not isinstance(feedback_id, str) or not feedback_id:
            raise ValueError(f"approved feedback item {index} lacks feedback_id")
        if feedback_id in seen:
            raise ValueError(f"duplicate approved feedback id: {feedback_id}")
        seen.add(feedback_id)
        approved.append({
            "id": feedback_id,
            "prompt": item["prompt"],
            "category": item["category"],
            "difficulty": item["difficulty"],
            "expected_answer": target.strip(),
            "source_task_id": item["task_id"],
            "source_task_set_sha256": item.get("source_task_set_sha256"),
            "reviewed_by": review["reviewer"],
            "review_evidence": review["evidence"],
        })
    return approved


def write_approved_reasoning_feedback(
    items: Iterable[Mapping[str, Any]],
    path: str | Path,
) -> Path:
    """Atomically write approved feedback as JSONL; pending items are excluded."""
    records = collect_approved_reasoning_feedback(items)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    payload = "".join(
        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        for record in records
    )
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(destination)
    return destination
