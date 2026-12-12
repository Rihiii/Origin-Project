"""Persistent store for independently host-evaluated Architect benchmark reports."""
from __future__ import annotations
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from .architect_capability import assess_architect_capabilities

FORMAT = "origin-architect-capability-store-entry"
VERSION = 1

def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)

def _sanitize_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only diagnostic evidence; never persist generated source or raw logs."""
    assess_architect_capabilities([report], minimum_evidence=1)
    clean = {
        "format": report["format"],
        "version": report.get("version", 1),
        "summary": {"complete": True},
        "results": [],
    }
    for key in ("evaluation_split", "task_set_sha256"):
        if key in report:
            clean[key] = report[key]
    for row in report["results"]:
        clean["results"].append({
            key: row.get(key)
            for key in ("id", "language", "category", "difficulty", "task_type", "passed", "status")
            if key in row
        })
    return clean


def _id(report: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(dict(report)).encode("utf-8")).hexdigest()

def _validate(entry: Any, line: int) -> dict[str, Any]:
    if not isinstance(entry, Mapping) or entry.get("format") != FORMAT or entry.get("version") != VERSION:
        raise ValueError(f"line {line}: unsupported capability store entry")
    if entry.get("evaluation_source") != "host_independent":
        raise ValueError(f"line {line}: only host_independent reports are eligible")
    evaluator = entry.get("evaluator_id")
    report = entry.get("report")
    if not isinstance(evaluator, str) or not evaluator.strip() or not isinstance(report, Mapping):
        raise ValueError(f"line {line}: evaluator_id and report are required")
    clean_report = _sanitize_report(report)
    report_id = _id(clean_report)
    if entry.get("report_id") != report_id:
        raise ValueError(f"line {line}: report_id does not match report contents")
    return {"format": FORMAT, "version": VERSION, "evaluation_source": "host_independent",
            "evaluator_id": evaluator.strip(), "report_id": report_id, "report": clean_report}

def read_host_evaluated_capability_entries(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    entries, seen = [], set()
    with source.open("r", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                entry = _validate(json.loads(line), number)
            except json.JSONDecodeError as error:
                raise ValueError(f"line {number}: invalid JSON") from error
            if entry["report_id"] in seen:
                raise ValueError(f"line {number}: duplicate report ID")
            seen.add(entry["report_id"])
            entries.append(entry)
    return entries

def read_host_evaluated_capability_reports(path: str | Path) -> list[dict[str, Any]]:
    return [entry["report"] for entry in read_host_evaluated_capability_entries(path)]

def append_host_evaluated_capability_report(
    path: str | Path, report: Mapping[str, Any], *, evaluator_id: str,
    evaluation_source: str = "host_independent",
) -> dict[str, Any]:
    if evaluation_source != "host_independent":
        raise ValueError("evaluation_source must be host_independent")
    if not isinstance(evaluator_id, str) or not evaluator_id.strip():
        raise ValueError("evaluator_id must be non-empty text")
    if not isinstance(report, Mapping):
        raise TypeError("report must be a mapping")
    payload = _sanitize_report(report)
    report_id = _id(payload)
    existing = read_host_evaluated_capability_entries(path)
    if any(row["report_id"] == report_id for row in existing):
        return {"appended": False, "duplicate": True, "report_id": report_id}
    entry = {"format": FORMAT, "version": VERSION, "evaluation_source": "host_independent",
             "evaluator_id": evaluator_id.strip(), "report_id": report_id, "report": payload}
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as stream:
        stream.write(_canonical(entry) + "\n")
    return {"appended": True, "duplicate": False, "report_id": report_id}
