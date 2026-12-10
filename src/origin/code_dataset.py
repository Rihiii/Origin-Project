"""Leakage-aware preparation and auditing for Origin Architect task datasets."""
from __future__ import annotations

import ast
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .code_tasks import validate_code_tasks
from .dialogue_data import save_dialogue_dataset

_SPLITS = ("train", "validation", "test")


def _canonical(record: dict[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _fingerprint(record: dict[str, Any]) -> str:
    # IDs are bookkeeping, not task content: renaming a task must not hide leakage.
    content = {key: value for key, value in record.items() if key not in {"id", "provenance", "reference_solution"}}
    return hashlib.sha256(_canonical(content).encode("utf-8")).hexdigest()


def load_source_code_tasks(path: str | Path) -> list[dict[str, Any]]:
    """Load tasks and retain provenance fields after normal task validation."""
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on line {line_number}") from error
            if not isinstance(raw, dict):
                raise ValueError(f"task on line {line_number} must be a JSON object")
            normalized = validate_code_tasks([raw])[0]
            if normalized["id"] in seen_ids:
                raise ValueError(f"duplicate task id: {normalized['id']}")
            seen_ids.add(normalized["id"])
            provenance = raw.get("provenance", {})
            reference_solution = raw.get("reference_solution")
            if not isinstance(reference_solution, str) or not reference_solution.strip():
                raise ValueError(f"task {normalized['id']} reference_solution must be non-empty text")
            if normalized["language"] == "python":
                try:
                    ast.parse(reference_solution)
                except SyntaxError as error:
                    raise ValueError(f"task {normalized['id']} reference_solution has invalid Python syntax") from error
            # Java/C#/C++ syntax is checked by the corresponding compiler-backed
            # project evaluator; Python's AST parser must not reject those languages.
            normalized["reference_solution"] = reference_solution
            if not isinstance(provenance, dict):
                raise ValueError(f"task {normalized['id']} provenance must be an object")
            normalized["provenance"] = {
                "source": provenance.get("source", "unspecified"),
                "license": provenance.get("license", "unspecified"),
                "authoring_method": provenance.get("authoring_method", "unspecified"),
                "review_status": provenance.get("review_status", "unreviewed"),
            }
            for key, value in normalized["provenance"].items():
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"task {normalized['id']} provenance.{key} must be non-empty text")
                normalized["provenance"][key] = value.strip()
            records.append(normalized)
    if not records:
        raise ValueError("source code task dataset must not be empty")
    return records


def prepare_code_task_splits(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Create deterministic task-level splits; exact duplicates stay together."""
    if isinstance(train_ratio, bool) or not isinstance(train_ratio, (int, float)):
        raise TypeError("train_ratio must be numeric")
    if isinstance(validation_ratio, bool) or not isinstance(validation_ratio, (int, float)):
        raise TypeError("validation_ratio must be numeric")
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1:
        raise ValueError("split ratios must be between 0 and 1")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio + validation_ratio must be less than 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    source = load_source_code_tasks(input_path)
    by_fingerprint: dict[str, dict[str, Any]] = {}
    duplicates_removed = 0
    for record in source:
        fingerprint = _fingerprint(record)
        if fingerprint in by_fingerprint:
            duplicates_removed += 1
        else:
            by_fingerprint[fingerprint] = record
    unique = list(by_fingerprint.items())
    if len(unique) < 3:
        raise ValueError("at least three unique tasks are required for train/validation/test splits")

    ordered = sorted(
        unique,
        key=lambda item: hashlib.sha256(f"{seed}:{item[0]}".encode("utf-8")).hexdigest(),
    )
    total = len(ordered)
    train_count = max(1, int(total * train_ratio))
    validation_count = max(1, int(total * validation_ratio))
    if train_count + validation_count >= total:
        train_count, validation_count = total - 2, 1

    assignments = {
        "train": ordered[:train_count],
        "validation": ordered[train_count:train_count + validation_count],
        "test": ordered[train_count + validation_count:],
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for split_name, items in assignments.items():
        target = destination / f"{split_name}.jsonl"
        temporary = target.with_suffix(".jsonl.tmp")
        temporary.write_text(
            "".join(_canonical(record) + "\n" for _, record in items),
            encoding="utf-8",
        )
        temporary.replace(target)

    return audit_code_task_splits(destination) | {
        "source_tasks": len(source),
        "duplicates_removed": duplicates_removed,
        "seed": seed,
        "ratios": {
            "train": train_ratio,
            "validation": validation_ratio,
            "test": 1.0 - train_ratio - validation_ratio,
        },
    }



def export_architect_dialogue_splits(
    split_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Convert reviewed task/solution pairs into ORIGIN assistant-only SFT dialogues."""
    audit = audit_code_task_splits(split_dir)
    if not audit["ready_for_training_review"]:
        raise ValueError(
            "Architect data is not approved for training; resolve all audit warnings "
            "and errors and mark reviewed tasks explicitly"
        )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    exported: dict[str, int] = {}
    for split_name in _SPLITS:
        records = load_source_code_tasks(Path(split_dir) / f"{split_name}.jsonl")
        dialogues = [
            {
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are Origin Architect, a programming specialist for Python, Java, C#, and C++. "
                            "Solve the user's software task carefully in the requested language. "
                            "Preserve interfaces, handle edge cases, and do not invent APIs or claim tests were run."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Required language: {record['language']}\\n"
                            f"Category: {record['category']}\\n"
                            f"Difficulty: {record['difficulty']}\\n"
                            f"Task type: {record['task_type']}\\n\\n"
                            f"{record['prompt']}\\n\\n"
                            "Starter code:\\n" + record["starter_code"]
                        ),
                    },
                    {"role": "assistant", "content": record["reference_solution"]},
                ]
            }
            for record in records
        ]
        exported[split_name] = save_dialogue_dataset(
            destination / f"{split_name}.jsonl", dialogues
        )
    return {
        "format": "origin-architect-sft-export",
        "version": 1,
        "source_split_dir": str(split_dir),
        "output_dir": str(destination),
        "counts": exported,
        "source_audit": audit,
        "training_safety": {
            "approved": True,
            "tokenizer_fit_split": "train",
            "validation_use": "model selection only",
            "test_use": "final held-out evaluation only",
        },
    }


def audit_code_task_splits(directory: str | Path) -> dict[str, Any]:
    """Audit split presence, exact leakage, taxonomy coverage and provenance."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"code task split directory not found: {root}")
    errors: list[str] = []
    warnings: list[str] = []
    split_stats: dict[str, Any] = {}
    fingerprints: dict[str, set[str]] = {}
    for split_name in _SPLITS:
        path = root / f"{split_name}.jsonl"
        if not path.is_file():
            errors.append(f"missing_{split_name}_file")
            split_stats[split_name] = {"tasks": 0}
            fingerprints[split_name] = set()
            continue
        records = load_source_code_tasks(path)
        seen: set[str] = set()
        duplicates = 0
        categories: Counter[str] = Counter()
        difficulties: Counter[str] = Counter()
        review_statuses: Counter[str] = Counter()
        for record in records:
            fingerprint = _fingerprint(record)
            if fingerprint in seen:
                duplicates += 1
            seen.add(fingerprint)
            categories[record["category"]] += 1
            difficulties[record["difficulty"]] += 1
            review_statuses[record["provenance"]["review_status"]] += 1
            for provenance_field in ("source", "license", "authoring_method"):
                if record["provenance"][provenance_field] == "unspecified":
                    warnings.append(f"{split_name}:{record['id']}:{provenance_field}_unspecified")
            if record["provenance"]["review_status"] != "reviewed":
                warnings.append(f"{split_name}:{record['id']}:not_reviewed")
        if duplicates:
            errors.append(f"within_{split_name}_exact_duplicates")
        if not records:
            errors.append(f"empty_{split_name}_split")
        if any(status != "reviewed" for status in review_statuses):
            warnings.append(f"{split_name}:contains_tasks_not_marked_reviewed")
        split_stats[split_name] = {
            "tasks": len(records),
            "categories": dict(sorted(categories.items())),
            "difficulties": dict(sorted(difficulties.items())),
            "review_statuses": dict(sorted(review_statuses.items())),
        }
        fingerprints[split_name] = seen

    for index, left in enumerate(_SPLITS):
        for right in _SPLITS[index + 1:]:
            overlap = fingerprints[left] & fingerprints[right]
            if overlap:
                errors.append(f"cross_split_exact_duplicates:{left}:{right}:{len(overlap)}")

    return {
        "format": "origin-architect-code-split-audit",
        "version": 1,
        "directory": str(root),
        "ready_for_training_review": not errors and not warnings,
        "splits": split_stats,
        "errors": errors,
        "warnings": sorted(set(warnings)),
        "guidance": [
            "Fit tokenizers and train only on train.jsonl.",
            "Use validation.jsonl for model selection; reserve test.jsonl for final evaluation.",
            "Exact fingerprints do not detect paraphrased prompts or shared underlying solutions.",
            "Review source rights, license compatibility, privacy, test quality and solution correctness.",
            "Unreviewed or unspecified-provenance tasks must be reviewed before production training.",
        ],
    }
