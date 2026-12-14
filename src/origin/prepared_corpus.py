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
from .corpus_ingestion import verify_corpus_artifacts
from .data_pipeline import normalize_text_document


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
            if "\ufffd" in normalized or "\x00" in normalized:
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
                normalized = normalize_text_document(raw_text)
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
    """Validate split quality and, when present, the ingestion transaction manifest.

    A corpus report is part of the training input contract: prepared training
    must not bypass an interrupted three-file publication or consume files
    whose SHA-256/record counts no longer match the report that published them.
    Directly prepared legacy splits without a report remain supported, but their
    artifact integrity is explicitly marked as unverified.
    """
    root = Path(directory).resolve()
    marker_path = root / ".corpus_ingestion_in_progress"
    if marker_path.exists():
        raise ValueError(
            "corpus ingestion is incomplete; rerun ingest_corpus before training"
        )

    report_path = root / "corpus_report.json"
    artifact_verification: dict[str, Any] = {
        "valid": None,
        "legacy_without_manifest": True,
        "checked": [],
        "mismatches": [],
    }
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(
                f"prepared corpus report is unreadable or invalid: {report_path}"
            ) from error
        outputs = report.get("outputs") if isinstance(report, dict) else None
        if not isinstance(outputs, dict):
            raise ValueError("prepared corpus report is missing split output paths")
        for name in ("train", "validation", "test"):
            actual_output = outputs.get(name)
            expected_output = (root / f"{name}.jsonl").resolve()
            if (
                not isinstance(actual_output, str)
                or Path(actual_output).resolve() != expected_output
            ):
                raise ValueError(
                    f"prepared corpus report {name} output does not match "
                    f"the requested split directory"
                )
        try:
            artifact_verification = verify_corpus_artifacts(report)
        except (TypeError, ValueError, OSError) as error:
            raise ValueError(
                f"prepared corpus report integrity metadata is invalid: {error}"
            ) from error
        if not artifact_verification.get("valid"):
            raise ValueError(
                "prepared corpus artifact verification failed: "
                + json.dumps(
                    artifact_verification.get("mismatches", []),
                    ensure_ascii=False,
                )
            )
        artifact_verification["legacy_without_manifest"] = False
    elif marker_path.exists():
        # Kept separate from the first check for clarity if publication logic changes.
        raise ValueError("corpus ingestion is incomplete; rerun ingest_corpus")

    audit = audit_corpus_splits(root)
    if not audit["ready_for_training_review"]:
        details = ", ".join(audit["errors"])
        raise ValueError(f"prepared corpus audit failed: {details}")
    if report_path.exists():
        # Recheck after the semantic audit so a concurrent file change during
        # the audit cannot produce a successful result from mixed snapshots.
        try:
            artifact_verification = verify_corpus_artifacts(report)
        except (TypeError, ValueError, OSError) as error:
            raise ValueError(
                f"prepared corpus report integrity metadata is invalid: {error}"
            ) from error
        if not artifact_verification.get("valid"):
            raise ValueError(
                "prepared corpus artifacts changed during audit: "
                + json.dumps(
                    artifact_verification.get("mismatches", []),
                    ensure_ascii=False,
                )
            )
        artifact_verification["legacy_without_manifest"] = False
    audit["artifact_verification"] = artifact_verification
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
