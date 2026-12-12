"""Evidence-based capability diagnostics for Origin Architect.

This module summarizes host-evaluated benchmark reports. It does not infer
general intelligence, use model self-ratings, or treat missing evidence as failure.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

SUPPORTED_LANGUAGES = ("python", "java", "csharp", "cpp")
SUPPORTED_REPORTS = {
    "origin-architect-benchmark",
    "origin-architect-polyglot-evaluation",
}
MINIMUM_EVIDENCE = 3


def _fingerprint(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sample_confidence(count: int) -> str:
    if count < 5:
        return "low"
    if count < 20:
        return "moderate"
    return "higher"


def _validate_report(report: Mapping[str, Any], index: int) -> list[dict[str, Any]]:
    label = f"reports[{index}]"
    report_format = report.get("format")
    if report_format not in SUPPORTED_REPORTS:
        raise ValueError(f"{label} has an unsupported Architect report format")
    if report.get("version", 1) != 1:
        raise ValueError(f"{label} has an unsupported report version")
    summary = report.get("summary")
    if not isinstance(summary, Mapping) or summary.get("complete") is not True:
        raise ValueError(f"{label} must be a complete benchmark report")
    split = report.get("evaluation_split")
    if split is not None and split not in {"validation", "test"}:
        raise ValueError(f"{label} has an unsupported evaluation split")
    task_hash = report.get("task_set_sha256")
    if task_hash is not None and (
        not isinstance(task_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", task_hash)
    ):
        raise ValueError(f"{label} task_set_sha256 must be a lowercase SHA-256")
    rows = report.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{label} must contain non-empty results")
    normalized = []
    seen = set()
    for row_index, raw in enumerate(rows):
        if not isinstance(raw, Mapping):
            raise ValueError(f"{label}.results[{row_index}] must be a mapping")
        task_id = raw.get("id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"{label}.results[{row_index}] has an invalid task ID")
        if task_id in seen:
            raise ValueError(f"{label} contains duplicate task IDs")
        seen.add(task_id)
        language = "python" if report_format == "origin-architect-benchmark" else raw.get("language")
        if language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"{label}.results[{row_index}] has an unsupported language")
        passed = raw.get("passed")
        status = raw.get("status")
        if not isinstance(passed, bool) or not isinstance(status, str) or not status.strip():
            raise ValueError(f"{label}.results[{row_index}] requires boolean passed and status")
        normalized.append({
            "id": task_id,
            "language": language,
            "category": str(raw.get("category") or "unspecified"),
            "difficulty": str(raw.get("difficulty") or "unspecified"),
            "task_type": str(raw.get("task_type") or "unspecified"),
            "passed": passed and status == "passed",
            "status": status,
            "task_set_sha256": task_hash,
            "evaluation_split": split,
        })
    return normalized


def _dimension_summary(rows: list[dict[str, Any]], dimension: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row[dimension]].append(row)
    return {
        key: {
            "tasks": len(items),
            "passed": sum(item["passed"] for item in items),
            "failed": sum(not item["passed"] for item in items),
            "pass_rate": sum(item["passed"] for item in items) / len(items),
        }
        for key, items in sorted(groups.items())
    }


def _recommendations(language: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    failures: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if not row["passed"]:
            failures[row["status"]].append(row)
    plans = []
    for status, items in failures.items():
        count = len(items)
        rate = count / len(rows)
        severity = "critical" if count >= MINIMUM_EVIDENCE and rate >= 0.5 else (
            "high" if count >= MINIMUM_EVIDENCE else "moderate"
        )
        status_guidance = {
            "compile_or_test_failed": "Inspect compiler diagnostics and failing assertions; add boundary-focused repair tasks.",
            "failed": "Trace failing assertions to the smallest incorrect behavior and add regression coverage.",
            "timeout": "Profile algorithmic complexity and add bounded performance tests.",
            "resource_limit_or_timeout": "Reduce resource use and verify with a controlled timeout budget.",
            "sandbox_unavailable": "Repair or provision the host evaluator before judging code capability.",
            "missing_solution": "Improve task-to-generation coverage and verify that every requested task receives source.",
        }
        action = status_guidance.get(
            status,
            "Cluster the failing diagnostics, reproduce the failure, and add a focused regression task.",
        )
        plans.append({
            "language": language,
            "failure_status": status,
            "severity": severity,
            "affected_tasks": count,
            "evidence_task_ids": sorted(item["id"] for item in items),
            "confidence": _sample_confidence(count),
            "action": action,
            "rationale": f"{count} of {len(rows)} evaluated tasks have status '{status}'.",
        })
    severity_order = {"critical": 0, "high": 1, "moderate": 2}
    return sorted(
        plans,
        key=lambda item: (
            severity_order[item["severity"]],
            -item["affected_tasks"],
            item["failure_status"],
        ),
    )


def assess_architect_capabilities(
    reports: Sequence[Mapping[str, Any]],
    *,
    minimum_evidence: int = MINIMUM_EVIDENCE,
) -> dict[str, Any]:
    """Build a cautious, evidence-linked capability profile from complete host reports.

    Python benchmark reports and four-language polyglot evaluation reports are
    supported. A language with fewer than minimum_evidence tasks is marked
    insufficient_evidence; an absent language is marked not_evaluated.
    """
    if isinstance(reports, (str, bytes)) or not isinstance(reports, Sequence):
        raise TypeError("reports must be a sequence of benchmark report mappings")
    if isinstance(minimum_evidence, bool) or not isinstance(minimum_evidence, int) or minimum_evidence < 1:
        raise ValueError("minimum_evidence must be a positive integer")
    if not reports:
        raise ValueError("at least one benchmark report is required")

    rows = []
    source_fingerprints = []
    for index, report in enumerate(reports):
        if not isinstance(report, Mapping):
            raise TypeError(f"reports[{index}] must be a mapping")
        normalized = _validate_report(report, index)
        rows.extend(normalized)
        source_fingerprints.append(_fingerprint({
            "format": report["format"],
            "task_set_sha256": report.get("task_set_sha256"),
            "results": normalized,
        }))

    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("task IDs must be unique across supplied reports")

    languages = {}
    improvement_plans = []
    for language in SUPPORTED_LANGUAGES:
        subset = [row for row in rows if row["language"] == language]
        count = len(subset)
        if not count:
            languages[language] = {
                "status": "not_evaluated",
                "tasks": 0,
                "passed": 0,
                "failed": 0,
                "pass_rate": None,
                "confidence": "none",
                "breakdown": {"category": {}, "difficulty": {}, "task_type": {}},
                "failure_statuses": {},
            }
            continue
        passed = sum(row["passed"] for row in subset)
        failures: dict[str, int] = defaultdict(int)
        for row in subset:
            if not row["passed"]:
                failures[row["status"]] += 1
        status = "assessed" if count >= minimum_evidence else "insufficient_evidence"
        languages[language] = {
            "status": status,
            "tasks": count,
            "passed": passed,
            "failed": count - passed,
            "pass_rate": passed / count,
            "confidence": _sample_confidence(count),
            "breakdown": {
                "category": _dimension_summary(subset, "category"),
                "difficulty": _dimension_summary(subset, "difficulty"),
                "task_type": _dimension_summary(subset, "task_type"),
            },
            "failure_statuses": dict(sorted(failures.items())),
        }
        if count >= minimum_evidence:
            improvement_plans.extend(_recommendations(language, subset))

    return {
        "format": "origin-architect-capability-assessment",
        "version": 1,
        "status": "completed",
        "evidence_source": "host_evaluated_benchmark_reports",
        "minimum_evidence_per_language": minimum_evidence,
        "total_tasks": len(rows),
        "total_passed": sum(row["passed"] for row in rows),
        "total_failed": sum(not row["passed"] for row in rows),
        "languages": languages,
        "prioritized_improvement_plans": improvement_plans,
        "evidence": {
            "report_count": len(reports),
            "report_fingerprints_sha256": source_fingerprints,
            "task_ids": sorted(ids),
        },
        "limitations": [
            "This profile measures only supplied host-evaluated tasks and their test coverage.",
            "A low sample count is insufficient evidence, not proof of weak capability.",
            "No evaluated language is not_evaluated; no capability score is fabricated.",
            "Pass rates are not an IQ score or a measure of general intelligence.",
            "This diagnostic creates plans only; it does not train weights, edit code, or deploy changes.",
        ],
    }
