"""Persisted, leakage-audited train/validation/test dialogue splits."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path
from collections.abc import Mapping

from .dialogue_data import iter_dialogue_dataset, load_dialogue_dataset

_SPLITS = ("train", "validation", "test")


def _fingerprint(dialogue: Mapping) -> str:
    # Group metadata must not make identical conversation content appear unique.
    payload = json.dumps(
        {"messages": dialogue["messages"]},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _group_key(dialogue: Mapping, fingerprint: str) -> str:
    """Return a stable grouping key without persisting raw provenance identifiers."""
    group_id = dialogue.get("group_id")
    if group_id is None:
        return f"dialogue:{fingerprint}"
    digest = hashlib.sha256(group_id.encode("utf-8")).hexdigest()
    return f"group:{digest}"


def _dialogue_artifact_metadata(path: Path) -> dict:
    """Return a streaming integrity record for one UTF-8 JSONL split."""
    digest = hashlib.sha256()
    byte_count = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            byte_count += len(chunk)
    record_count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record_count += 1
    return {
        "sha256": digest.hexdigest(),
        "bytes": byte_count,
        "records": record_count,
    }


def verify_prepared_dialogue_artifacts(
    directory: str | Path, *, allow_in_progress: bool = False
) -> dict:
    """Verify persisted dialogue split files against their atomic manifest."""
    root = Path(directory)
    if not allow_in_progress and (root / ".dialogue_split_in_progress").exists():
        return {
            "valid": False,
            "checked": [],
            "artifacts": {},
            "mismatches": [{"reason": "generation_in_progress"}],
        }
    manifest_path = root / "dialogue_split_manifest.json"
    if not manifest_path.is_file():
        return {
            "valid": False,
            "checked": [],
            "artifacts": {},
            "mismatches": [{"reason": "missing_manifest"}],
        }
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {
            "valid": False,
            "checked": [],
            "artifacts": {},
            "mismatches": [{"reason": "invalid_manifest"}],
        }
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != "origin-prepared-dialogue-manifest"
        or manifest.get("version") != 1
        or not isinstance(manifest.get("artifacts"), dict)
    ):
        return {
            "valid": False,
            "checked": [],
            "artifacts": {},
            "mismatches": [{"reason": "unsupported_manifest"}],
        }

    checked = []
    verified_artifacts = {}
    mismatches = []
    artifacts = manifest["artifacts"]
    for name in _SPLITS:
        expected = artifacts.get(name)
        if not isinstance(expected, dict):
            mismatches.append({"split": name, "reason": "missing_manifest_entry"})
            continue
        path = root / f"{name}.jsonl"
        if not path.is_file():
            mismatches.append({"split": name, "reason": "missing_file"})
            continue
        try:
            actual = _dialogue_artifact_metadata(path)
        except (OSError, UnicodeDecodeError):
            mismatches.append({"split": name, "reason": "unreadable_file"})
            continue
        checked.append(name)
        verified_artifacts[name] = actual
        for field in ("sha256", "bytes", "records"):
            if actual[field] != expected.get(field):
                mismatches.append({
                    "split": name,
                    "field": field,
                    "expected": expected.get(field),
                    "actual": actual[field],
                })
    return {
        "valid": not mismatches,
        "checked": checked,
        "artifacts": verified_artifacts,
        "mismatches": mismatches,
    }


def audit_prepared_dialogues(
    directory: str | Path, *, allow_in_progress: bool = False
) -> dict:
    """Audit prepared splits with disk-backed fingerprints and bounded RAM."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"prepared dialogue directory not found: {root}")
    errors: list[str] = []
    if not allow_in_progress and (root / ".dialogue_split_in_progress").exists():
        errors.append("split_generation_incomplete")
    stats: dict[str, dict] = {}
    within_split_duplicates = []
    overlaps = []
    with tempfile.TemporaryDirectory(prefix="origin-dialogue-audit-") as temporary:
        connection = sqlite3.connect(Path(temporary) / "fingerprints.sqlite3")
        try:
            connection.execute("CREATE TABLE fingerprints (split TEXT NOT NULL, fingerprint TEXT NOT NULL, count INTEGER NOT NULL, PRIMARY KEY(split, fingerprint))")
            connection.execute("CREATE TABLE group_membership (split TEXT NOT NULL, group_id TEXT NOT NULL, count INTEGER NOT NULL, PRIMARY KEY(split, group_id))")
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
                        if record.get("group_id") is not None:
                            group_digest = hashlib.sha256(
                                record["group_id"].encode("utf-8")
                            ).hexdigest()
                            connection.execute(
                                "INSERT INTO group_membership(split, group_id, count) VALUES (?, ?, 1) "
                                "ON CONFLICT(split, group_id) DO UPDATE SET count=count+1",
                                (name, group_digest),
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
            group_overlaps = []
            for index, left in enumerate(_SPLITS):
                for right in _SPLITS[index + 1:]:
                    group_count = connection.execute(
                        "SELECT COUNT(*) FROM group_membership a JOIN group_membership b "
                        "ON a.group_id=b.group_id WHERE a.split=? AND b.split=?",
                        (left, right),
                    ).fetchone()[0]
                    if group_count:
                        group_overlaps.append({
                            "splits": [left, right], "groups": group_count,
                        })
            if group_overlaps:
                errors.append("cross_split_group_leakage")
        finally:
            connection.close()
    return {
        "format": "origin-prepared-dialogue-audit", "version": 3,
        "directory": str(root), "ready_for_training_review": not errors,
        "splits": stats, "within_split_exact_duplicates": within_split_duplicates,
        "cross_split_exact_duplicates": overlaps,
        "cross_split_group_leakage": group_overlaps, "errors": errors,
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
    """Stream source JSONL into deterministic, conversation-level split files."""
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
    # A crash during a refresh must not leave a partially replaced dataset
    # looking like a valid legacy split directory.
    generation_marker = destination / ".dialogue_split_in_progress"
    generation_marker.write_text("split generation started\n", encoding="utf-8")
    temporary_files = []
    source_dialogues = 0
    duplicates_removed = 0
    with tempfile.TemporaryDirectory(prefix="origin-dialogue-split-") as temporary:
        connection = sqlite3.connect(Path(temporary) / "source.sqlite3")
        try:
            connection.execute(
                "CREATE TABLE dialogues (id INTEGER PRIMARY KEY, fingerprint TEXT NOT NULL UNIQUE, group_key TEXT NOT NULL, payload TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE group_roots (group_key TEXT PRIMARY KEY, parent_key TEXT NOT NULL)"
            )

            def find_group_root(group_key: str) -> str:
                connection.execute(
                    "INSERT OR IGNORE INTO group_roots(group_key, parent_key) VALUES (?, ?)",
                    (group_key, group_key),
                )
                trail = []
                current_key = group_key
                while True:
                    row = connection.execute(
                        "SELECT parent_key FROM group_roots WHERE group_key=?",
                        (current_key,),
                    ).fetchone()
                    if row is None:
                        raise RuntimeError("dialogue split group index is inconsistent")
                    parent_key = row[0]
                    if parent_key == current_key:
                        break
                    trail.append(current_key)
                    current_key = parent_key
                for item in trail:
                    connection.execute(
                        "UPDATE group_roots SET parent_key=? WHERE group_key=?",
                        (current_key, item),
                    )
                return current_key

            def merge_group_roots(left_key: str, right_key: str) -> str:
                left_root = find_group_root(left_key)
                right_root = find_group_root(right_key)
                if left_root == right_root:
                    return left_root
                # Lexicographic root selection makes unions independent of input order.
                root_key, child_key = sorted((left_root, right_root))
                connection.execute(
                    "UPDATE group_roots SET parent_key=? WHERE parent_key=?",
                    (root_key, child_key),
                )
                connection.execute(
                    "UPDATE group_roots SET parent_key=? WHERE group_key=?",
                    (root_key, child_key),
                )
                return root_key

            for record in iter_dialogue_dataset(input_path):
                source_dialogues += 1
                fingerprint = _fingerprint(record)
                group_key = _group_key(record, fingerprint)
                connection.execute(
                    "INSERT OR IGNORE INTO group_roots(group_key, parent_key) VALUES (?, ?)",
                    (group_key, group_key),
                )
                existing = connection.execute(
                    "SELECT group_key FROM dialogues WHERE fingerprint=?",
                    (fingerprint,),
                ).fetchone()
                if existing is not None:
                    # Exact duplicate content links its provenance groups. This is
                    # important when one identical dialogue bridges two source IDs.
                    merge_group_roots(group_key, existing[0])
                    duplicates_removed += 1
                    continue
                payload = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                connection.execute(
                    "INSERT INTO dialogues(fingerprint, group_key, payload) VALUES (?, ?, ?)",
                    (fingerprint, group_key, payload),
                )
            connection.commit()

            connection.execute(
                "CREATE TABLE dialogue_groups (fingerprint TEXT PRIMARY KEY, group_key TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE groups (group_key TEXT PRIMARY KEY, order_key TEXT NOT NULL)"
            )
            for (original_group_key,) in connection.execute(
                "SELECT DISTINCT group_key FROM dialogues ORDER BY group_key"
            ):
                root_key = find_group_root(original_group_key)
                order_key = hashlib.sha256(
                    f"{seed}:{root_key}".encode("utf-8")
                ).hexdigest()
                connection.execute(
                    "INSERT OR IGNORE INTO groups(group_key, order_key) VALUES (?, ?)",
                    (root_key, order_key),
                )
            for fingerprint, original_group_key in connection.execute(
                "SELECT fingerprint, group_key FROM dialogues ORDER BY id"
            ):
                root_key = find_group_root(original_group_key)
                connection.execute(
                    "INSERT INTO dialogue_groups(fingerprint, group_key) VALUES (?, ?)",
                    (fingerprint, root_key),
                )
            connection.commit()
            group_count = connection.execute("SELECT COUNT(*) FROM groups").fetchone()[0]
            if group_count < 3:
                raise ValueError(
                    "at least three unique dialogues are required; exact duplicates "
                    "are grouped to prevent train/validation/test leakage"
                )
            train_count = max(1, int(group_count * train_ratio))
            validation_count = max(1, int(group_count * validation_ratio))
            if train_count + validation_count >= group_count:
                train_count = group_count - 2
                validation_count = 1

            connection.execute(
                "CREATE TABLE assignments (group_key TEXT PRIMARY KEY, split TEXT NOT NULL, order_key TEXT NOT NULL)"
            )
            ordered_groups = connection.execute(
                "SELECT group_key, order_key FROM groups ORDER BY order_key, group_key"
            )
            for index, (group_key, order_key) in enumerate(ordered_groups):
                if index < train_count:
                    split = "train"
                elif index < train_count + validation_count:
                    split = "validation"
                else:
                    split = "test"
                connection.execute(
                    "INSERT INTO assignments(group_key, split, order_key) VALUES (?, ?, ?)",
                    (group_key, split, order_key),
                )
            connection.commit()

            for name in _SPLITS:
                temporary_path = destination / f".{name}.jsonl.tmp"
                temporary_files.append(temporary_path)
                with temporary_path.open("w", encoding="utf-8", newline="\n") as handle:
                    rows = connection.execute(
                        "SELECT d.payload FROM dialogues d "
                        "JOIN dialogue_groups dg ON dg.fingerprint=d.fingerprint "
                        "JOIN assignments a ON a.group_key=dg.group_key "
                        "WHERE a.split=? ORDER BY a.order_key, d.id",
                        (name,),
                    )
                    for (payload,) in rows:
                        handle.write(payload + "\n")
                temporary_path.replace(destination / f"{name}.jsonl")
        finally:
            connection.close()
            for temporary_path in temporary_files:
                try:
                    temporary_path.unlink()
                except FileNotFoundError:
                    pass

    audit = audit_prepared_dialogues(destination, allow_in_progress=True)
    if not audit["ready_for_training_review"]:
        raise ValueError("prepared dialogue split audit failed: " + ", ".join(audit["errors"]))
    artifacts = {
        name: _dialogue_artifact_metadata(destination / f"{name}.jsonl")
        for name in _SPLITS
    }
    manifest = {
        "format": "origin-prepared-dialogue-manifest",
        "version": 1,
        "seed": seed,
        "ratios": {
            "train": train_ratio,
            "validation": validation_ratio,
            "test": 1.0 - train_ratio - validation_ratio,
        },
        "split_strategy": "disk_backed_seeded_hash_of_exact_dialogue_or_provenance_group",
        "artifacts": artifacts,
    }
    manifest_path = destination / "dialogue_split_manifest.json"
    temporary_manifest = destination / ".dialogue_split_manifest.json.tmp"
    temporary_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)
    artifact_verification = verify_prepared_dialogue_artifacts(
        destination, allow_in_progress=True
    )
    if not artifact_verification["valid"]:
        raise RuntimeError(
            "prepared dialogue artifact verification failed: "
            + json.dumps(artifact_verification["mismatches"], ensure_ascii=False)
        )
    generation_marker.unlink(missing_ok=True)
    audit["artifact_manifest"] = manifest
    audit["artifact_verification"] = artifact_verification
    audit["manifest_path"] = str(manifest_path)
    audit["seed"] = seed
    audit["requested_ratios"] = {
        "train": train_ratio,
        "validation": validation_ratio,
        "test": 1.0 - train_ratio - validation_ratio,
    }
    audit["split_strategy"] = "disk_backed_seeded_hash_of_exact_dialogue_or_provenance_group"
    audit["source_dialogues"] = source_dialogues
    audit["duplicates_removed"] = duplicates_removed
    return audit


def load_prepared_dialogue_splits(directory: str | Path) -> tuple[dict[str, list[dict]], dict]:
    """Load audited splits exactly as stored; never reshuffle or re-split."""
    root = Path(directory)
    if (root / ".dialogue_split_in_progress").exists():
        raise ValueError(
            "dialogue split generation is incomplete; rerun prepare_dialogue_splits"
        )
    audit = audit_prepared_dialogues(root)
    if not audit["ready_for_training_review"]:
        raise ValueError("prepared dialogue split audit failed: " + ", ".join(audit["errors"]))
    manifest_path = root / "dialogue_split_manifest.json"
    if manifest_path.is_file():
        verification = verify_prepared_dialogue_artifacts(root)
        if not verification["valid"]:
            raise ValueError(
                "prepared dialogue artifact verification failed: "
                + json.dumps(verification["mismatches"], ensure_ascii=False)
            )
        audit["artifact_verification"] = verification
    else:
        # Retain compatibility with split directories produced before manifests existed.
        audit["artifact_verification"] = {
            "valid": None,
            "legacy_without_manifest": True,
            "mismatches": [],
        }
    splits = {name: load_dialogue_dataset(root / f"{name}.jsonl") for name in _SPLITS}
    return splits, audit
