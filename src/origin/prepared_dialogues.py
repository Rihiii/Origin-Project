"""Persisted, leakage-audited train/validation/test dialogue splits."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from collections.abc import Mapping

from .dialogue_data import load_dialogue_dataset, save_dialogue_dataset, validate_dialogues
from .dialogue_pipeline import split_dialogues

_SPLITS = ("train", "validation", "test")


def _fingerprint(dialogue: Mapping) -> str:
    payload = json.dumps(dialogue, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def audit_prepared_dialogues(directory: str | Path) -> dict:
    """Check split files, dialogue validity, exact cross-split duplicates and counts."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"prepared dialogue directory not found: {root}")
    errors: list[str] = []
    splits: dict[str, list[dict]] = {}
    fingerprints: dict[str, set[str]] = {}
    stats: dict[str, dict] = {}

    for name in _SPLITS:
        path = root / f"{name}.jsonl"
        if not path.is_file():
            errors.append(f"missing_{name}_file")
            splits[name] = []
            fingerprints[name] = set()
            stats[name] = {"dialogues": 0, "messages": 0, "assistant_messages": 0, "assistant_characters": 0}
            continue
        try:
            records = load_dialogue_dataset(path)
        except (ValueError, TypeError) as error:
            errors.append(f"invalid_{name}_data:{error}")
            records = []
        splits[name] = records
        fingerprints[name] = {_fingerprint(record) for record in records}
        messages = [message for record in records for message in record["messages"]]
        assistants = [message for message in messages if message["role"] == "assistant"]
        stats[name] = {
            "dialogues": len(records),
            "messages": len(messages),
            "assistant_messages": len(assistants),
            "assistant_characters": sum(len(message["content"]) for message in assistants),
            "unique_dialogues": len(fingerprints[name]),
        }
        if not records:
            errors.append(f"empty_{name}_split")

    within_split_duplicates = []
    for name in _SPLITS:
        counts = Counter(_fingerprint(record) for record in splits[name])
        duplicate_count = sum(count - 1 for count in counts.values() if count > 1)
        if duplicate_count:
            within_split_duplicates.append({
                "split": name,
                "duplicate_dialogues": duplicate_count,
            })
    if within_split_duplicates:
        errors.append("within_split_exact_duplicates")

    overlaps = []
    for index, left in enumerate(_SPLITS):
        for right in _SPLITS[index + 1:]:
            duplicate_count = len(fingerprints[left] & fingerprints[right])
            if duplicate_count:
                overlaps.append({"splits": [left, right], "duplicate_dialogues": duplicate_count})
    if overlaps:
        errors.append("cross_split_exact_duplicates")

    return {
        "format": "origin-prepared-dialogue-audit",
        "version": 1,
        "directory": str(root),
        "ready_for_training_review": not errors,
        "splits": stats,
        "within_split_exact_duplicates": within_split_duplicates,
        "cross_split_exact_duplicates": overlaps,
        "errors": errors,
        "guidance": [
            "Tokenizer fitting must use train.jsonl only.",
            "Use validation.jsonl for model selection and test.jsonl once for final held-out evaluation.",
            "Exact duplicate checks do not detect paraphrases or source/topic leakage.",
            "Review consent, privacy, rights, factuality, safety and Japanese quality separately.",
        ],
    }


def prepare_dialogue_splits(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    seed: int = 42,
) -> dict:
    """Split JSONL by whole conversation and persist stable split files."""
    records = load_dialogue_dataset(input_path)
    splits = split_dialogues(records, train_ratio, validation_ratio, seed=seed)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name in _SPLITS:
        save_dialogue_dataset(destination / f"{name}.jsonl", splits[name])
    audit = audit_prepared_dialogues(destination)
    if not audit["ready_for_training_review"]:
        raise ValueError("prepared dialogue split audit failed: " + ", ".join(audit["errors"]))
    audit["seed"] = seed
    audit["requested_ratios"] = {
        "train": train_ratio,
        "validation": validation_ratio,
        "test": 1.0 - train_ratio - validation_ratio,
    }
    return audit


def load_prepared_dialogue_splits(directory: str | Path) -> tuple[dict[str, list[dict]], dict]:
    """Load audited splits exactly as stored; never reshuffle or re-split."""
    audit = audit_prepared_dialogues(directory)
    if not audit["ready_for_training_review"]:
        raise ValueError("prepared dialogue split audit failed: " + ", ".join(audit["errors"]))
    root = Path(directory)
    splits = {name: load_dialogue_dataset(root / f"{name}.jsonl") for name in _SPLITS}
    return splits, audit
