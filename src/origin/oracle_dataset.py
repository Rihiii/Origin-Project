"""Review-gated, leakage-aware dataset preparation for Origin Oracle."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from .dialogue_data import save_dialogue_dataset
from .oracle_evaluation import ORACLE_CATEGORIES

_SPLITS = ("train", "validation", "test")
_REQUIRED_PROVENANCE = ("source", "license", "authoring_method", "review_status")


def _conversation_payload(record: dict[str, Any]) -> dict[str, Any]:
    return {"messages": record["messages"]}


def _fingerprint(record: dict[str, Any]) -> str:
    payload = json.dumps(
        _conversation_payload(record), ensure_ascii=False, sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_oracle_conversation(record: Any) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise TypeError("Oracle dataset records must be JSON objects")
    for field in ("id", "category", "messages", "provenance"):
        if field not in record:
            raise ValueError(f"Oracle record is missing {field!r}")
    if not isinstance(record["id"], str) or not record["id"].strip():
        raise ValueError("Oracle record id must be non-empty text")
    if record["category"] not in ORACLE_CATEGORIES:
        raise ValueError(f"category must be one of: {', '.join(ORACLE_CATEGORIES)}")
    # Existing dialogue validation enforces role order and assistant targets.
    from .dialogue_data import validate_dialogues
    dialogue = validate_dialogues([{"messages": record["messages"]}])[0]
    provenance = record["provenance"]
    if not isinstance(provenance, dict):
        raise TypeError("provenance must be an object")
    normalized_provenance = {}
    for field in _REQUIRED_PROVENANCE:
        value = provenance.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"provenance.{field} must be non-empty text")
        normalized_provenance[field] = value.strip()
    if normalized_provenance["review_status"] not in {"draft", "reviewed", "rejected"}:
        raise ValueError("provenance.review_status must be draft, reviewed, or rejected")
    normalized = dict(record)
    normalized["id"] = record["id"].strip()
    normalized["messages"] = dialogue["messages"]
    normalized["provenance"] = normalized_provenance
    return normalized


def load_oracle_source(path: str | Path) -> list[dict[str, Any]]:
    records = []
    seen_ids = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = validate_oracle_conversation(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on line {line_number}") from error
            if record["id"] in seen_ids:
                raise ValueError(f"duplicate Oracle conversation id: {record['id']}")
            seen_ids.add(record["id"])
            records.append(record)
    if not records:
        raise ValueError("Oracle source dataset must not be empty")
    return records


def prepare_oracle_splits(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically split whole conversations; exact duplicates stay grouped."""
    if isinstance(train_ratio, bool) or not isinstance(train_ratio, (int, float)):
        raise TypeError("train_ratio must be numeric")
    if isinstance(validation_ratio, bool) or not isinstance(validation_ratio, (int, float)):
        raise TypeError("validation_ratio must be numeric")
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1 or train_ratio + validation_ratio >= 1:
        raise ValueError("split ratios must be positive and train + validation must be below 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    records = load_oracle_source(input_path)
    groups: dict[str, dict[str, Any]] = {}
    duplicates_removed = 0
    for record in records:
        fingerprint = _fingerprint(record)
        if fingerprint in groups:
            duplicates_removed += 1
            # Preserve review conservatism: a duplicate is reviewed only when all copies are.
            existing = groups[fingerprint]
            if record["provenance"]["review_status"] != "reviewed":
                existing["provenance"]["review_status"] = record["provenance"]["review_status"]
            continue
        groups[fingerprint] = record

    unique = sorted(
        groups.values(),
        key=lambda item: hashlib.sha256(
            f"{seed}:{_fingerprint(item)}".encode("utf-8")
        ).hexdigest(),
    )
    if len(unique) < 3:
        raise ValueError("at least three unique Oracle conversations are required")
    train_count = max(1, int(len(unique) * train_ratio))
    validation_count = max(1, int(len(unique) * validation_ratio))
    if train_count + validation_count >= len(unique):
        train_count, validation_count = len(unique) - 2, 1
    assignments = {
        item["id"]: ("train" if index < train_count else
                     "validation" if index < train_count + validation_count else "test")
        for index, item in enumerate(unique)
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for split in _SPLITS:
        rows = [item for item in unique if assignments[item["id"]] == split]
        target = destination / f"{split}.jsonl"
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows),
            encoding="utf-8",
        )
        temporary.replace(target)
    report = audit_oracle_splits(destination)
    report.update({
        "source_path": str(input_path),
        "source_records": len(records),
        "duplicates_removed": duplicates_removed,
        "seed": seed,
        "requested_ratios": {
            "train": train_ratio, "validation": validation_ratio,
            "test": 1.0 - train_ratio - validation_ratio,
        },
        "split_strategy": "seeded_hash_of_conversation_content",
    })
    return report


def audit_oracle_splits(directory: str | Path) -> dict[str, Any]:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Oracle split directory not found: {root}")
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, Any] = {}
    fingerprints: dict[str, set[str]] = {}
    ids: dict[str, set[str]] = {}
    for split in _SPLITS:
        path = root / f"{split}.jsonl"
        if not path.is_file():
            errors.append(f"missing_{split}_file")
            stats[split] = {"conversations": 0, "messages": 0, "assistant_messages": 0}
            fingerprints[split], ids[split] = set(), set()
            continue
        records = load_oracle_source(path)
        fp_set, id_set = set(), set()
        categories, statuses = Counter(), Counter()
        message_count = assistant_count = assistant_characters = 0
        for item in records:
            fingerprint = _fingerprint(item)
            if fingerprint in fp_set:
                errors.append(f"within_{split}_exact_duplicates")
            fp_set.add(fingerprint)
            id_set.add(item["id"])
            categories[item["category"]] += 1
            statuses[item["provenance"]["review_status"]] += 1
            message_count += len(item["messages"])
            for message in item["messages"]:
                if message["role"] == "assistant":
                    assistant_count += 1
                    assistant_characters += len(message["content"])
            for field in ("source", "license", "authoring_method"):
                if item["provenance"][field].lower() in {"unspecified", "unknown", "none"}:
                    warnings.append(f"{split}:{item['id']}:{field}_unspecified")
            if item["provenance"]["review_status"] != "reviewed":
                warnings.append(f"{split}:{item['id']}:not_reviewed")
        if not records:
            errors.append(f"empty_{split}_split")
        stats[split] = {
            "conversations": len(records), "messages": message_count,
            "assistant_messages": assistant_count,
            "assistant_characters": assistant_characters,
            "categories": dict(sorted(categories.items())),
            "review_statuses": dict(sorted(statuses.items())),
        }
        fingerprints[split], ids[split] = fp_set, id_set
    for index, left in enumerate(_SPLITS):
        for right in _SPLITS[index + 1:]:
            overlap = fingerprints[left] & fingerprints[right]
            if overlap:
                errors.append(f"cross_split_exact_duplicates:{left}:{right}:{len(overlap)}")
    return {
        "format": "origin-oracle-dataset-audit", "version": 1,
        "directory": str(root), "splits": stats,
        "ready_for_training_review": not errors and not warnings,
        "ready_for_sft_export": not errors and not warnings,
        "errors": errors, "warnings": sorted(set(warnings)),
        "limitations": [
            "Exact content hashes do not detect paraphrases, shared source passages, or semantic leakage.",
            "Human review status is an assertion recorded in provenance, not independent verification.",
            "Review source rights, privacy, factuality, safety, Japanese quality, and response usefulness.",
            "The split audit does not establish that any Origin Oracle model has been trained.",
        ],
    }


def export_oracle_sft_splits(split_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    audit = audit_oracle_splits(split_dir)
    if not audit["ready_for_sft_export"]:
        reasons = audit["errors"] + audit["warnings"]
        raise ValueError("Oracle SFT export blocked: " + "; ".join(reasons))
    source_root, destination = Path(split_dir), Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in _SPLITS:
        records = load_oracle_source(source_root / f"{split}.jsonl")
        dialogues = [{"messages": item["messages"]} for item in records]
        counts[split] = save_dialogue_dataset(destination / f"{split}.jsonl", dialogues)
    return {
        "format": "origin-oracle-sft-export", "version": 1,
        "source_split_dir": str(source_root), "output_dir": str(destination),
        "counts": counts, "source_audit": audit,
        "training_safety": {
            "approved": True, "tokenizer_fit_split": "train",
            "validation_use": "model selection only",
            "test_use": "final held-out evaluation only",
            "assistant_loss_only": True,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare and audit Origin Oracle conversation datasets.")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--input", required=True)
    prepare.add_argument("--output-dir", default="data/oracle/splits")
    prepare.add_argument("--train-ratio", type=float, default=0.8)
    prepare.add_argument("--validation-ratio", type=float, default=0.1)
    prepare.add_argument("--seed", type=int, default=42)
    audit = sub.add_parser("audit")
    audit.add_argument("--split-dir", default="data/oracle/splits")
    export = sub.add_parser("export-sft")
    export.add_argument("--split-dir", default="data/oracle/splits")
    export.add_argument("--output-dir", default="data/oracle/sft")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        report = prepare_oracle_splits(args.input, args.output_dir,
            train_ratio=args.train_ratio, validation_ratio=args.validation_ratio, seed=args.seed)
    elif args.command == "audit":
        report = audit_oracle_splits(args.split_dir)
    else:
        report = export_oracle_sft_splits(args.split_dir, args.output_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    # Draft/unreviewed records are a successful preparation result, but remain\n    # blocked from SFT export. Structural failures raise before this point.\n    return 0


if __name__ == "__main__":
    raise SystemExit(main())
