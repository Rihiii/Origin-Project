"""Evidence-gated trend analysis for persisted Architect benchmark history."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .architect_capability import assess_architect_capabilities

DEFAULT_MINIMUM_PAIRED_TASKS = 3
DEFAULT_MINIMUM_RATE_DELTA = 0.05


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _verified_entries(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    verified = []
    seen = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise TypeError(f"entries[{index}] must be a mapping")
        if (entry.get("format") != "origin-architect-capability-store-entry"
                or entry.get("version") != 1
                or entry.get("evaluation_source") != "host_independent"):
            raise ValueError(f"entries[{index}] is not a host-evaluated capability entry")
        report = entry.get("report")
        report_id = entry.get("report_id")
        evaluator_id = entry.get("evaluator_id")
        if not isinstance(report, Mapping):
            raise ValueError(f"entries[{index}].report must be a mapping")
        if not isinstance(report_id, str) or len(report_id) != 64:
            raise ValueError(f"entries[{index}].report_id must be a SHA-256")
        if not isinstance(evaluator_id, str) or not evaluator_id.strip():
            raise ValueError(f"entries[{index}].evaluator_id is required")
        expected = hashlib.sha256(_canonical(dict(report)).encode("utf-8")).hexdigest()
        if report_id != expected:
            raise ValueError(f"entries[{index}] report hash mismatch")
        if report_id in seen:
            raise ValueError("duplicate capability report ID")
        seen.add(report_id)
        # Reuse the canonical capability validator; no model-generated scores.
        assess_architect_capabilities([report], minimum_evidence=1)
        verified.append({
            "report_id": report_id,
            "evaluator_id": evaluator_id.strip(),
            "report": dict(report),
        })
    return verified


def _rows_by_id(report: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {row["id"]: row for row in report["results"]}


def _summarize_group(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    passed = sum(row["passed"] is True and row.get("status") == "passed" for row in rows)
    return {"tasks": count, "passed": passed, "pass_rate": passed / count}


def _classify(delta: float, threshold: float) -> str:
    if delta >= threshold:
        return "improved"
    if delta <= -threshold:
        return "regressed"
    return "stable"


def analyze_architect_capability_trends(
    entries: Sequence[Mapping[str, Any]],
    *,
    minimum_paired_tasks: int = DEFAULT_MINIMUM_PAIRED_TASKS,
    minimum_rate_delta: float = DEFAULT_MINIMUM_RATE_DELTA,
) -> dict[str, Any]:
    """Compare only adjacent reports with identical task-set hash, split and task IDs.

    Reports without a task-set hash are deliberately excluded. A changed task
    set is never interpreted as growth or regression.
    """
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Sequence):
        raise TypeError("entries must be a sequence of persisted capability entries")
    if (isinstance(minimum_paired_tasks, bool)
            or not isinstance(minimum_paired_tasks, int) or minimum_paired_tasks < 2):
        raise ValueError("minimum_paired_tasks must be an integer of at least 2")
    if (isinstance(minimum_rate_delta, bool)
            or not isinstance(minimum_rate_delta, (int, float))
            or not 0 < minimum_rate_delta <= 1):
        raise ValueError("minimum_rate_delta must be greater than 0 and at most 1")

    verified = _verified_entries(entries)
    comparable: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    excluded_missing_hash = 0
    for entry in verified:
        report = entry["report"]
        task_hash = report.get("task_set_sha256")
        split = report.get("evaluation_split")
        if not isinstance(task_hash, str) or split not in {"validation", "test"}:
            excluded_missing_hash += 1
            continue
        comparable[(task_hash, split)].append(entry)

    comparisons = []
    insufficient = []
    for (task_hash, split), history in sorted(comparable.items()):
        if len(history) < 2:
            insufficient.append({
                "task_set_sha256": task_hash,
                "evaluation_split": split,
                "reports": len(history),
                "reason": "at_least_two_reports_required",
            })
            continue
        previous, latest = history[-2], history[-1]
        before = _rows_by_id(previous["report"])
        after = _rows_by_id(latest["report"])
        if set(before) != set(after):
            insufficient.append({
                "task_set_sha256": task_hash,
                "evaluation_split": split,
                "reports": len(history),
                "reason": "task_ids_do_not_match",
                "previous_report_id": previous["report_id"],
                "latest_report_id": latest["report_id"],
            })
            continue

        # A task's language/category/type must remain identical across runs.
        metadata_fields = ("language", "category", "task_type")
        if any(any(before[task_id].get(field) != after[task_id].get(field)
                   for field in metadata_fields) for task_id in before):
            insufficient.append({
                "task_set_sha256": task_hash,
                "evaluation_split": split,
                "reports": len(history),
                "reason": "task_metadata_changed",
                "previous_report_id": previous["report_id"],
                "latest_report_id": latest["report_id"],
            })
            continue

        for dimension in ("language", "category", "task_type"):
            groups: dict[str, list[str]] = defaultdict(list)
            for task_id, row in before.items():
                groups[str(row.get(dimension) or "unspecified")].append(task_id)
            for group, task_ids in sorted(groups.items()):
                old_rows = [before[task_id] for task_id in task_ids]
                new_rows = [after[task_id] for task_id in task_ids]
                old_summary = _summarize_group(old_rows)
                new_summary = _summarize_group(new_rows)
                delta = round(new_summary["pass_rate"] - old_summary["pass_rate"], 6)
                enough = len(task_ids) >= minimum_paired_tasks
                comparisons.append({
                    "dimension": dimension,
                    "group": group,
                    "status": _classify(delta, float(minimum_rate_delta)) if enough
                              else "insufficient_evidence",
                    "paired_tasks": len(task_ids),
                    "previous": old_summary,
                    "latest": new_summary,
                    "pass_rate_delta": delta if enough else None,
                    "task_ids": sorted(task_ids),
                    "task_set_sha256": task_hash,
                    "evaluation_split": split,
                    "previous_report_id": previous["report_id"],
                    "latest_report_id": latest["report_id"],
                    "previous_evaluator_id": previous["evaluator_id"],
                    "latest_evaluator_id": latest["evaluator_id"],
                })

    counts = {key: sum(item["status"] == key for item in comparisons)
              for key in ("improved", "regressed", "stable", "insufficient_evidence")}
    return {
        "format": "origin-architect-capability-trends",
        "version": 1,
        "status": "completed" if comparisons else "insufficient_history",
        "comparison_count": len(comparisons),
        "counts": counts,
        "comparisons": comparisons,
        "insufficient_comparisons": insufficient,
        "excluded_reports_without_comparable_identity": excluded_missing_hash,
        "policy": {
            "minimum_paired_tasks": minimum_paired_tasks,
            "minimum_rate_delta": float(minimum_rate_delta),
            "comparison_rule": "same task_set_sha256, evaluation_split and exact task IDs; adjacent stored reports only",
            "model_self_report_used": False,
            "changed_task_sets_count_as_growth": False,
        },
        "limitations": [
            "Pass-rate changes describe only the supplied host-evaluated benchmark tasks.",
            "A stable result is not proof of general capability stability.",
            "Different task sets, splits, or task metadata are not compared.",
            "A trend is diagnostic context only; it cannot independently authorize code changes.",
        ],
    }
