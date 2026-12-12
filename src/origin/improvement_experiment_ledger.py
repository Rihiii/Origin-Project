"""Unified, provenance-aware ledger for ORIGIN improvement experiments.

The ledger stores evidence references and evaluation provenance, not prompts,
private datasets, model weights, or executable candidate code. Human and
model-reported signals remain advisory and cannot authorize acceptance.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Iterable, Mapping
from typing import Any

_COMPONENTS = {"architect", "reasoning", "oracle"}
_EVALUATION_SOURCES = {"host_independent", "model_self_report", "human_subjective", "not_run"}
_STATUSES = {"proposed", "evaluated", "accepted", "rejected"}
_REVIEW_STATUSES = {"pending", "advisory_only", "approved", "rejected"}
_HASH_FIELDS = (
    "baseline_sha256", "task_sha256", "evaluation_sha256", "candidate_sha256"
)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    )


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _validate_hash(value: Any, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{field} must be a 64-character SHA-256 hex digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{field} must be a 64-character SHA-256 hex digest") from error
    return value.lower()


def _validate_metrics(value: Any) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise TypeError("evaluation.metrics must be a mapping")
    metrics: dict[str, float] = {}
    for name, raw in value.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("metric names must be non-empty strings")
        if (isinstance(raw, bool) or not isinstance(raw, (int, float))
                or not math.isfinite(raw)):
            raise ValueError(f"metric {name!r} must be a finite number")
        metrics[name] = float(raw)
    return metrics


def build_experiment_record(
    *,
    experiment_id: str,
    component: str,
    evidence: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    status: str,
    rejection_reasons: Iterable[str] = (),
    human_review_status: str = "pending",
    created_at: str | None = None,
) -> dict[str, Any]:
    """Validate and normalize one experiment without assigning trust implicitly.

    evidence must contain SHA-256 digests for baseline, task, evaluation, and
    candidate artifacts. evaluation.source explicitly identifies who/what
    produced the signal. Only a passing host_independent evaluation can have
    status='accepted'.
    """
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("experiment_id must be non-empty text")
    if component not in _COMPONENTS:
        raise ValueError(f"component must be one of {sorted(_COMPONENTS)}")
    if status not in _STATUSES:
        raise ValueError(f"status must be one of {sorted(_STATUSES)}")
    if human_review_status not in _REVIEW_STATUSES:
        raise ValueError(f"human_review_status must be one of {sorted(_REVIEW_STATUSES)}")
    if not isinstance(evidence, Mapping):
        raise TypeError("evidence must be a mapping")
    normalized_evidence = {
        field: _validate_hash(evidence.get(field), field) for field in _HASH_FIELDS
    }
    if not isinstance(evaluation, Mapping):
        raise TypeError("evaluation must be a mapping")
    source = evaluation.get("source")
    if source not in _EVALUATION_SOURCES:
        raise ValueError(f"evaluation.source must be one of {sorted(_EVALUATION_SOURCES)}")
    metrics = _validate_metrics(evaluation.get("metrics", {}))
    passed = evaluation.get("passed")
    if passed is not None and not isinstance(passed, bool):
        raise ValueError("evaluation.passed must be boolean when provided")
    summary = evaluation.get("summary", "")
    if not isinstance(summary, str) or len(summary) > 2000:
        raise ValueError("evaluation.summary must be text of at most 2000 characters")
    reasons = list(rejection_reasons)
    if any(not isinstance(reason, str) or not reason.strip() for reason in reasons):
        raise ValueError("rejection_reasons must contain non-empty strings")
    if status == "rejected" and not reasons:
        raise ValueError("rejected experiments require at least one rejection reason")
    if status != "rejected" and reasons:
        raise ValueError("rejection_reasons are only valid for rejected experiments")
    if status == "accepted" and (source != "host_independent" or passed is not True):
        raise ValueError("only a passing host_independent evaluation can be accepted")
    if source == "human_subjective" and human_review_status != "advisory_only":
        raise ValueError("human subjective evaluation must remain advisory_only")
    if source == "model_self_report" and human_review_status != "pending":
        raise ValueError("model self-reports cannot set human review status")
    if source == "not_run" and passed is not None:
        raise ValueError("not_run evaluations must not claim a pass/fail result")
    if source == "not_run" and human_review_status != "pending":
        raise ValueError("not_run evaluations must remain pending")
    timestamp = created_at or datetime.now(timezone.utc).isoformat()
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as error:
        raise ValueError("created_at must be an ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise ValueError("created_at must include a timezone")
    return {
        "schema": "origin-improvement-experiment",
        "version": 1,
        "experiment_id": experiment_id.strip(),
        "created_at": timestamp,
        "component": component,
        "evidence": normalized_evidence,
        "evaluation": {
            "source": source,
            "passed": passed,
            "metrics": metrics,
            "summary": summary,
        },
        "status": status,
        "rejection_reasons": reasons,
        "human_review_status": human_review_status,
        "trust_policy": {
            "human_subjective_is_ground_truth": False,
            "model_self_report_is_independent_evidence": False,
            "automatic_deployment_performed": False,
        },
    }


def read_experiment_ledger(path: str | Path) -> list[dict[str, Any]]:
    """Read and validate JSONL ledger structure and experiment identity uniqueness."""
    source = Path(path)
    if not source.exists():
        return []
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid experiment ledger JSONL at line {line_number}") from error
        if not isinstance(record, dict):
            raise ValueError(f"experiment ledger line {line_number} must be an object")
        if record.get("schema") != "origin-improvement-experiment" or record.get("version") != 1:
            raise ValueError(f"unsupported experiment ledger record at line {line_number}")
        experiment_id = record.get("experiment_id")
        if not isinstance(experiment_id, str) or not experiment_id.strip():
            raise ValueError(f"missing experiment_id at line {line_number}")
        if experiment_id in seen:
            raise ValueError(f"duplicate experiment_id in ledger: {experiment_id}")
        seen.add(experiment_id)
        records.append(record)
    return records


def append_experiment_record(
    path: str | Path, record: Mapping[str, Any]
) -> bool:
    """Append a validated record; identical replays are idempotent.

    Returns True when appended and False when the exact same ID/content already
    exists. Reusing an ID for different content is rejected.
    """
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    normalized = build_experiment_record(
        experiment_id=record.get("experiment_id"),
        component=record.get("component"),
        evidence=record.get("evidence"),
        evaluation=record.get("evaluation"),
        status=record.get("status"),
        rejection_reasons=record.get("rejection_reasons", []),
        human_review_status=record.get("human_review_status", "pending"),
        created_at=record.get("created_at"),
    )
    destination = Path(path)
    existing = read_experiment_ledger(destination)
    for prior in existing:
        if prior["experiment_id"] == normalized["experiment_id"]:
            if _fingerprint(prior) != _fingerprint(normalized):
                raise ValueError(
                    f"experiment_id collision: stored content differs for {normalized['experiment_id']}"
                )
            return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(_canonical_json(normalized) + "\n")
    return True


def query_experiment_ledger(
    records: Iterable[Mapping[str, Any]],
    *,
    component: str | None = None,
    status: str | None = None,
    evaluation_source: str | None = None,
) -> list[dict[str, Any]]:
    """Filter already-read ledger records without changing their provenance."""
    if component is not None and component not in _COMPONENTS:
        raise ValueError(f"unknown component: {component}")
    if status is not None and status not in _STATUSES:
        raise ValueError(f"unknown status: {status}")
    if evaluation_source is not None and evaluation_source not in _EVALUATION_SOURCES:
        raise ValueError(f"unknown evaluation_source: {evaluation_source}")
    return [
        dict(record) for record in records
        if (component is None or record.get("component") == component)
        and (status is None or record.get("status") == status)
        and (evaluation_source is None
             or record.get("evaluation", {}).get("source") == evaluation_source)
    ]
