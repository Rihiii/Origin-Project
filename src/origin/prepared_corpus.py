"""Load audited, pre-split JSONL corpora for native ORIGIN training."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any, Iterator

from .corpus_audit import audit_corpus_splits


def iter_jsonl_documents(path: str | Path) -> Iterator[str]:
    """Yield validated text records one line at a time from a prepared split."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"prepared corpus split not found: {source}")
    with source.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSON in {source} at line {line_number}: {error.msg}"
                ) from error
            if isinstance(record, str):
                text = record
            elif isinstance(record, dict):
                text = record.get("text", record.get("document"))
            else:
                text = None
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"record in {source} at line {line_number} must contain non-empty text"
                )
            normalized = text.strip()
            if "\\ufffd" in normalized or "\\x00" in normalized:
                raise ValueError(
                    f"invalid replacement/NUL character in {source} at line {line_number}"
                )
            yield normalized


def read_jsonl_documents(path: str | Path) -> list[str]:
    """Compatibility helper that materializes the streaming JSONL reader."""
    return list(iter_jsonl_documents(path))


def iter_cleaned_unique_documents(
    path: str | Path, *, min_characters: int = 1
) -> Iterator[str]:
    """Yield normalized unique documents with a temporary disk-backed index."""
    if (
        not isinstance(min_characters, int)
        or isinstance(min_characters, bool)
        or min_characters < 1
    ):
        raise ValueError("min_characters must be a positive integer")

    with tempfile.TemporaryDirectory(prefix="origin-prepared-dedupe-") as directory:
        database_path = Path(directory) / "seen.sqlite3"
        with closing(sqlite3.connect(database_path)) as database:
            database.execute("PRAGMA journal_mode = OFF")
            database.execute("PRAGMA synchronous = OFF")
            database.execute("PRAGMA temp_store = FILE")
            database.execute("PRAGMA cache_size = -2048")
            database.execute(
                "CREATE TABLE seen_documents (digest BLOB PRIMARY KEY) WITHOUT ROWID"
            )
            for raw_text in iter_jsonl_documents(path):
                normalized = raw_text.replace("\\r\\n", "\\n").replace("\\r", "\\n")
                normalized = "".join(
                    character for character in normalized
                    if character in "\\n\\t" or ord(character) >= 32
                )
                normalized = "\\n".join(
                    line.strip() for line in normalized.split("\\n")
                ).strip()
                if len(normalized) < min_characters:
                    continue
                digest = hashlib.sha256(
                    normalized.casefold().encode("utf-8")
                ).digest()
                inserted = database.execute(
                    "INSERT OR IGNORE INTO seen_documents(digest) VALUES (?)",
                    (digest,),
                ).rowcount
                if inserted:
                    yield normalized


def audit_prepared_corpus_splits(directory: str | Path) -> dict[str, Any]:
    """Validate all prepared split files before streaming them into training."""
    root = Path(directory)
    audit = audit_corpus_splits(root)
    if not audit["ready_for_training_review"]:
        details = ", ".join(audit["errors"])
        raise ValueError(f"prepared corpus audit failed: {details}")
    return audit


def load_prepared_corpus_splits(
    directory: str | Path,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Compatibility API: audit and materialize all three prepared splits."""
    root = Path(directory)
    audit = audit_prepared_corpus_splits(root)
    splits = {
        name: read_jsonl_documents(root / f"{name}.jsonl")
        for name in ("train", "validation", "test")
    }
    return splits, audit
