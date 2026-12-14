"""Audit prepared ORIGIN text-corpus splits before tokenizer fitting or training."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any

from .data_pipeline import normalize_text_document

_SPLITS = ("train", "validation", "test")


def _script_counts(text: str) -> dict[str, int]:
    counts = Counter()
    for char in text:
        code = ord(char)
        if 0x3040 <= code <= 0x309F:
            counts["hiragana"] += 1
        elif 0x30A0 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF:
            counts["katakana"] += 1
        elif 0x4E00 <= code <= 0x9FFF:
            counts["kanji"] += 1
        elif char.isascii() and char.isalpha():
            counts["ascii_letters"] += 1
        elif char.isspace():
            counts["whitespace"] += 1
        else:
            counts["other"] += 1
    return dict(counts)


def audit_corpus_splits(split_dir: str | Path) -> dict[str, Any]:
    """Check split integrity and exact leakage with a disk-backed digest index.

    Document fingerprints are stored in a temporary SQLite database rather than
    corpus-sized Python sets. Text itself is processed one JSONL row at a time.
    This audit does not assess factuality, copyright, privacy, safety, or meaning.
    """
    root = Path(split_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"corpus split directory not found: {root}")

    per_split: dict[str, dict[str, Any]] = {}
    source_counts: dict[str, dict[str, int]] = {}
    errors: list[str] = []

    with tempfile.TemporaryDirectory(prefix="origin-corpus-audit-") as directory:
        database_path = Path(directory) / "fingerprints.sqlite3"
        with closing(sqlite3.connect(database_path)) as database:
            database.execute("PRAGMA journal_mode = OFF")
            database.execute("PRAGMA synchronous = OFF")
            database.execute("PRAGMA temp_store = FILE")
            database.execute("PRAGMA cache_size = -2048")
            database.execute(
                "CREATE TABLE split_fingerprints ("
                "split TEXT NOT NULL, digest TEXT NOT NULL, "
                "PRIMARY KEY (split, digest)) WITHOUT ROWID"
            )
            database.execute(
                "CREATE TABLE cross_split_fingerprints ("
                "left_split TEXT NOT NULL, right_split TEXT NOT NULL, "
                "digest TEXT NOT NULL, "
                "PRIMARY KEY (left_split, right_split, digest)) WITHOUT ROWID"
            )
            database.execute(
                "CREATE TABLE source_group_splits ("
                "split TEXT NOT NULL, group_digest TEXT NOT NULL, "
                "PRIMARY KEY(split, group_digest)) WITHOUT ROWID"
            )
            database.execute(
                "CREATE TABLE cross_split_source_groups ("
                "left_split TEXT NOT NULL, right_split TEXT NOT NULL, "
                "group_digest TEXT NOT NULL, "
                "PRIMARY KEY(left_split, right_split, group_digest)) WITHOUT ROWID"
            )

            for split in _SPLITS:
                path = root / f"{split}.jsonl"
                if not path.is_file():
                    errors.append(f"missing_{split}_file")
                    per_split[split] = {
                        "documents": 0, "characters": 0, "script_counts": {},
                        "average_characters": 0.0, "source_counts": {},
                        "unique_documents": 0, "source_groups": 0,
                    }
                    source_counts[split] = {}
                    continue

                docs = 0
                unique_docs = 0
                characters = 0
                script_counts: Counter = Counter()
                sources: Counter = Counter()
                try:
                    with path.open("r", encoding="utf-8") as handle:
                        for line_number, line in enumerate(handle, 1):
                            if not line.strip():
                                continue
                            try:
                                record = json.loads(line)
                            except json.JSONDecodeError:
                                errors.append(f"invalid_json:{split}:{line_number}")
                                continue
                            if not isinstance(record, dict) or not isinstance(record.get("text"), str):
                                errors.append(f"invalid_record:{split}:{line_number}")
                                continue
                            raw_text = record["text"]
                            if not raw_text.strip():
                                errors.append(f"empty_text:{split}:{line_number}")
                                continue
                            if "\ufffd" in raw_text or "\x00" in raw_text:
                                errors.append(f"invalid_characters:{split}:{line_number}")
                            text = normalize_text_document(raw_text)
                            if not text:
                                errors.append(f"empty_text:{split}:{line_number}")
                                continue

                            digest = hashlib.sha256(
                                text.casefold().encode("utf-8")
                            ).hexdigest()
                            existing_splits = database.execute(
                                "SELECT split FROM split_fingerprints WHERE digest = ?",
                                (digest,),
                            ).fetchall()
                            for (other_split,) in existing_splits:
                                if other_split == split:
                                    continue
                                left, right = sorted(
                                    (other_split, split),
                                    key=_SPLITS.index,
                                )
                                database.execute(
                                    "INSERT OR IGNORE INTO cross_split_fingerprints "
                                    "(left_split, right_split, digest) VALUES (?, ?, ?)",
                                    (left, right, digest),
                                )

                            inserted = database.execute(
                                "INSERT OR IGNORE INTO split_fingerprints "
                                "(split, digest) VALUES (?, ?)",
                                (split, digest),
                            ).rowcount
                            unique_docs += int(inserted == 1)
                            docs += 1
                            characters += len(text)
                            script_counts.update(_script_counts(text))
                            source = record.get("source")
                            if isinstance(source, str) and source:
                                sources[source] += 1
                            source_group = record.get("source_group")
                            if source_group is not None:
                                if not isinstance(source_group, str) or not source_group:
                                    errors.append(
                                        f"invalid_source_group:{split}:{line_number}"
                                    )
                                else:
                                    group_digest = hashlib.sha256(
                                        source_group.encode("utf-8")
                                    ).hexdigest()
                                    existing_groups = database.execute(
                                        "SELECT split FROM source_group_splits "
                                        "WHERE group_digest = ?",
                                        (group_digest,),
                                    ).fetchall()
                                    for (other_split,) in existing_groups:
                                        if other_split == split:
                                            continue
                                        left, right = sorted(
                                            (other_split, split), key=_SPLITS.index
                                        )
                                        database.execute(
                                            "INSERT OR IGNORE INTO cross_split_source_groups "
                                            "(left_split, right_split, group_digest) "
                                            "VALUES (?, ?, ?)",
                                            (left, right, group_digest),
                                        )
                                    database.execute(
                                        "INSERT OR IGNORE INTO source_group_splits "
                                        "(split, group_digest) VALUES (?, ?)",
                                        (split, group_digest),
                                    )
                except UnicodeDecodeError:
                    errors.append(f"invalid_utf8:{split}")

                per_split[split] = {
                    "documents": docs,
                    "characters": characters,
                    "average_characters": characters / docs if docs else 0.0,
                    "script_counts": dict(script_counts),
                    "source_counts": dict(sources),
                    "unique_documents": unique_docs,
                    "source_groups": database.execute(
                        "SELECT COUNT(*) FROM source_group_splits WHERE split=?",
                        (split,),
                    ).fetchone()[0],
                }
                source_counts[split] = dict(sources)

            leakage = []
            for index, left in enumerate(_SPLITS):
                for right in _SPLITS[index + 1:]:
                    overlap = database.execute(
                        "SELECT COUNT(*) FROM cross_split_fingerprints "
                        "WHERE left_split = ? AND right_split = ?",
                        (left, right),
                    ).fetchone()[0]
                    if overlap:
                        leakage.append({
                            "splits": [left, right],
                            "duplicate_documents": int(overlap),
                        })

            source_leakage = []
            for index, left in enumerate(_SPLITS):
                for right in _SPLITS[index + 1:]:
                    overlap = database.execute(
                        "SELECT COUNT(*) FROM cross_split_source_groups "
                        "WHERE left_split=? AND right_split=?",
                        (left, right),
                    ).fetchone()[0]
                    if overlap:
                        source_leakage.append({
                            "splits": [left, right],
                            "source_groups": int(overlap),
                        })

    empty_splits = [name for name in _SPLITS if per_split[name]["documents"] == 0]
    if empty_splits:
        errors.append("empty_splits:" + ",".join(empty_splits))
    if leakage:
        errors.append("cross_split_exact_duplicates")
    if source_leakage:
        errors.append("cross_split_source_leakage")

    return {
        "format": "origin-corpus-audit",
        "version": 1,
        "directory": str(root),
        "ready_for_training_review": not errors,
        "splits": per_split,
        "cross_split_exact_duplicates": leakage,
        "cross_split_source_leakage": source_leakage,
        "errors": errors,
        "guidance": [
            "Fit the tokenizer on train.jsonl only.",
            "Use validation.jsonl for model selection and test.jsonl only for final evaluation.",
            "Check source licenses, attribution, consent, personal information, factual quality, and safety separately.",
            "Exact duplicate checks do not detect paraphrases or topic/source leakage.",
            "Japanese script counts are descriptive and do not prove that text is well-formed Japanese.",
            "Digest metadata is held in a temporary disk-backed index, not a corpus-sized in-memory set.",
        ],
    }
