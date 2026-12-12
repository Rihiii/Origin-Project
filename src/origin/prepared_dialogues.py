"""Persisted, leakage-audited train/validation/test dialogue splits."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path
from collections.abc import Mapping

from .dialogue_data import iter_dialogue_dataset, load_dialogue_dataset, validate_dialogues

_SPLITS = ("train", "validation", "test")


def _fingerprint(dialogue: Mapping) -> str:
    payload = json.dumps(dialogue, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def audit_prepared_dialogues(directory: str | Path) -> dict:
    """Audit prepared splits with disk-backed fingerprints and bounded RAM."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"prepared dialogue directory not found: {root}")
    errors: list[str] = []
    stats: dict[str, dict] = {}
    within_split_duplicates = []
    overlaps = []
    with tempfile.TemporaryDirectory(prefix="origin-dialogue-audit-") as temporary:
        connection = sqlite3.connect(Path(temporary) / "fingerprints.sqlite3")
        try:
            connection.execute("CREATE TABLE fingerprints (split TEXT NOT NULL, fingerprint TEXT NOT NULL, count INTEGER NOT NULL, PRIMARY KEY(split, fingerprint))")
            for name in _SPLITS:
                path = root / f"{name}.jsonl"
                if not path.is_file():
                    errors.append(f"missing_{name}_file")
                    stats[name] = {"dialogues": 0, "messages": 0, "assistant_messages": 0, "assistant_characters": 0, "unique_dialogues": 0}
                    continue
                dialogue_count = message_count = assistant_count = assistant_characters = 0
                try:
                    for record in iter_dialogue_dataset(path):
                        dialogue_count += 1
                        messages = record["messages"]
                        message_count += len(messages)
                        for message in messages:
                            if message["role"] == "assistant":
                                assistant_count += 1
                                assistant_characters += len(message["content"])
                        connection.execute(
                            "INSERT INTO fingerprints(split, fingerprint, count) VALUES (?, ?, 1) "
                            "ON CONFLICT(split, fingerprint) DO UPDATE SET count=count+1",
                            (name, _fingerprint(record)),
                        )
                    connection.commit()
                except (ValueError, TypeError) as error:
                    errors.append(f"invalid_{name}_data:{error}")
                unique_count = connection.execute(
                    "SELECT COUNT(*) FROM fingerprints WHERE split=?", (name,)
                ).fetchone()[0]
                stats[name] = {"dialogues": dialogue_count, "messages": message_count,
                    "assistant_messages": assistant_count, "assistant_characters": assistant_characters,
                    "unique_dialogues": unique_count}
                if dialogue_count == 0:
                    errors.append(f"empty_{name}_split")
            for name in _SPLITS:
                duplicate_count = connection.execute(
                    "SELECT COALESCE(SUM(count - 1), 0) FROM fingerprints WHERE split=? AND count>1",
                    (name,),
                ).fetchone()[0]
                if duplicate_count:
                    within_split_duplicates.append({"split": name, "duplicate_dialogues": duplicate_count})
            if within_split_duplicates:
                errors.append("within_split_exact_duplicates")
            for index, left in enumerate(_SPLITS):
                for right in _SPLITS[index + 1:]:
                    duplicate_count = connection.execute(
                        "SELECT COUNT(*) FROM fingerprints a JOIN fingerprints b "
                        "ON a.fingerprint=b.fingerprint WHERE a.split=? AND b.split=?",
                        (left, right),
                    ).fetchone()[0]
                    if duplicate_count:
                        overlaps.append({"splits": [left, right], "duplicate_dialogues": duplicate_count})
            if overlaps:
                errors.append("cross_split_exact_duplicates")
        finally:
            connection.close()
    return {
        "format": "origin-prepared-dialogue-audit", "version": 2,
        "directory": str(root), "ready_for_training_review": not errors,
        "splits": stats, "within_split_exact_duplicates": within_split_duplicates,
        "cross_split_exact_duplicates": overlaps, "errors": errors,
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
    """Split by metadata topic_id when available; otherwise by exact dialogue.

    Grouping related prompts by topic prevents template variants of the same
    knowledge item from leaking across train, validation and test.
    """
    if not isinstance(train_ratio, (int, float)) or isinstance(train_ratio, bool):
        raise TypeError("train_ratio must be numeric")
    if not isinstance(validation_ratio, (int, float)) or isinstance(validation_ratio, bool):
        raise TypeError("validation_ratio must be numeric")
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1:
        raise ValueError("split ratios must be between 0 and 1")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio + validation_ratio must be less than 1")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    temporary_files = []
    source_dialogues = 0
    duplicates_removed = 0
    with tempfile.TemporaryDirectory(prefix="origin-dialogue-split-") as temporary:
        connection = sqlite3.connect(Path(temporary) / "source.sqlite3")
        try:
            connection.execute(
                "CREATE TABLE dialogues (id INTEGER PRIMARY KEY, fingerprint TEXT NOT NULL UNIQUE, group_id TEXT NOT NULL, payload TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE groups (group_id TEXT PRIMARY KEY, group_kind TEXT NOT NULL, order_key TEXT NOT NULL)"
            )
            with Path(input_path).open("r", encoding="utf-8") as source:
                for line_number, line in enumerate(source, start=1):
                    if not line.strip():
                        continue
                    try:
                        raw_record = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"invalid JSON on line {line_number}") from error
                    if not isinstance(raw_record, Mapping):
                        raise TypeError(f"dialogue on line {line_number} must be an object")
                    record = validate_dialogues([raw_record])[0]
                    source_dialogues += 1
                    fingerprint = _fingerprint(record)
                    metadata = raw_record.get("metadata")
                    topic_id = metadata.get("topic_id") if isinstance(metadata, Mapping) else None
                    if isinstance(topic_id, str) and topic_id.strip():
                        group_kind = "topic_id"
                        group_key = topic_id.strip()
                    else:
                        group_kind = "dialogue_fingerprint"
                        group_key = fingerprint
                    group_id = hashlib.sha256(
                        f"{group_kind}:{group_key}".encode("utf-8")
                    ).hexdigest()
                    order_key = hashlib.sha256(
                        f"{seed}:{group_id}".encode("utf-8")
                    ).hexdigest()
                    connection.execute(
                        "INSERT OR IGNORE INTO groups(group_id, group_kind, order_key) VALUES (?, ?, ?)",
                        (group_id, group_kind, order_key),
                    )
                    payload = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                    inserted = connection.execute(
                        "INSERT OR IGNORE INTO dialogues(fingerprint, group_id, payload) VALUES (?, ?, ?)",
                        (fingerprint, group_id, payload),
                    ).rowcount
                    if not inserted:
                        duplicates_removed += 1
            connection.commit()
            group_count = connection.execute("SELECT COUNT(*) FROM groups").fetchone()[0]
            if group_count < 3:
                raise ValueError(
                    "at least three unique dialogue/topic groups are required; "
                    "related topics are grouped to prevent train/validation/test leakage"
                )
            train_count = max(1, int(group_count * train_ratio))
            validation_count = max(1, int(group_count * validation_ratio))
            if train_count + validation_count >= group_count:
                train_count = group_count - 2
                validation_count = 1

            connection.execute(
                "CREATE TABLE assignments (group_id TEXT PRIMARY KEY, split TEXT NOT NULL, order_key TEXT NOT NULL)"
            )
            ordered_groups = connection.execute(
                "SELECT group_id, order_key FROM groups ORDER BY order_key, group_id"
            )
            for index, (group_id, order_key) in enumerate(ordered_groups):
                if index < train_count:
                    split = "train"
                elif index < train_count + validation_count:
                    split = "validation"
                else:
                    split = "test"
                connection.execute(
                    "INSERT INTO assignments(group_id, split, order_key) VALUES (?, ?, ?)",
                    (group_id, split, order_key),
                )
            connection.commit()

            for name in _SPLITS:
                temporary_path = destination / f".{name}.jsonl.tmp"
                temporary_files.append(temporary_path)
                with temporary_path.open("w", encoding="utf-8", newline="\\n") as handle:
                    rows = connection.execute(
                        "SELECT d.payload FROM dialogues d JOIN assignments a "
                        "ON a.group_id=d.group_id WHERE a.split=? "
                        "ORDER BY a.order_key, d.id",
                        (name,),
                    )
                    for (payload,) in rows:
                        handle.write(payload + "\\n")
                temporary_path.replace(destination / f"{name}.jsonl")
            group_counts = {
                name: connection.execute(
                    "SELECT COUNT(*) FROM assignments WHERE split=?", (name,)
                ).fetchone()[0]
                for name in _SPLITS
            }
            topic_group_count = connection.execute(
                "SELECT COUNT(*) FROM groups WHERE group_kind='topic_id'"
            ).fetchone()[0]
        finally:
            connection.close()
            for temporary_path in temporary_files:
                try:
                    temporary_path.unlink()
                except FileNotFoundError:
                    pass

    audit = audit_prepared_dialogues(destination)
    if not audit["ready_for_training_review"]:
        raise ValueError("prepared dialogue split audit failed: " + ", ".join(audit["errors"]))
    audit["seed"] = seed
    audit["requested_ratios"] = {
        "train": train_ratio,
        "validation": validation_ratio,
        "test": 1.0 - train_ratio - validation_ratio,
    }
    audit["split_strategy"] = "seeded_group_hash_by_metadata_topic_id_with_exact_dialogue_fallback"
    audit["group_counts"] = group_counts
    audit["topic_group_count"] = topic_group_count
    audit["source_dialogues"] = source_dialogues
    audit["duplicates_removed"] = duplicates_removed
    return audit

def load_prepared_dialogue_splits(directory: str | Path) -> tuple[dict[str, list[dict]], dict]:
    """Load audited splits exactly as stored; never reshuffle or re-split."""
    audit = audit_prepared_dialogues(directory)
    if not audit["ready_for_training_review"]:
        raise ValueError("prepared dialogue split audit failed: " + ", ".join(audit["errors"]))
    root = Path(directory)
    splits = {name: load_dialogue_dataset(root / f"{name}.jsonl") for name in _SPLITS}
    return splits, audit
