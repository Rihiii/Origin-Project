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
from .corpus_ingestion import _file_integrity, verify_corpus_artifacts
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
def verify_prepared_corpus_artifacts(
    directory: str | Path,
    *,
    expected_artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify the published manifest and its three files without reading documents.

    If expected_artifacts is supplied, the manifest must still describe the
    exact snapshot accepted at the beginning of training. This detects a
    concurrent replacement of both the report and split files.
    """
    root = Path(directory).resolve()
    marker_path = root / ".corpus_ingestion_in_progress"
    if marker_path.exists():
        raise ValueError(
            "corpus ingestion is incomplete; rerun ingest_corpus before training"
        )

    report_path = root / "corpus_report.json"
    if report_path.is_symlink():
        raise ValueError("prepared corpus report must not be a symbolic link")
    if not report_path.is_file():
        try:
            legacy_artifacts = {
                name: _file_integrity(root / f"{name}.jsonl")
                for name in ("train", "validation", "test")
            }
        except OSError as error:
            raise ValueError(
                f"legacy prepared corpus is missing a split file: {error}"
            ) from error
        if expected_artifacts is not None and legacy_artifacts != expected_artifacts:
            raise ValueError("legacy prepared corpus files changed during verification")
        return {
            "valid": None,
            "legacy_without_manifest": True,
            "checked": ["train", "validation", "test"],
            "mismatches": [],
            "artifacts": legacy_artifacts,
            "report_path": None,
        }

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
        split_path = root / f"{name}.jsonl"
        expected_output = split_path.resolve()
        if (
            not isinstance(actual_output, str)
            or Path(actual_output) != expected_output
            or split_path.is_symlink()
        ):
            raise ValueError(
                f"prepared corpus report {name} output does not match "
                f"the requested split directory"
            )

    artifacts = report.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("prepared corpus report is missing split artifact metadata")
    if expected_artifacts is not None and artifacts != expected_artifacts:
        raise ValueError(
            "prepared corpus manifest changed since the training input audit"
        )
    try:
        verification = verify_corpus_artifacts(report)
    except (TypeError, ValueError, OSError) as error:
        raise ValueError(
            f"prepared corpus report integrity metadata is invalid: {error}"
        ) from error
    if not verification.get("valid"):
        raise ValueError(
            "prepared corpus artifact verification failed: "
            + json.dumps(verification.get("mismatches", []), ensure_ascii=False)
        )
    return {
        **verification,
        "legacy_without_manifest": False,
        "artifacts": artifacts,
        "report_path": str(report_path),
    }


def audit_prepared_corpus_splits(directory: str | Path) -> dict[str, Any]:
    """Audit split quality and verify the same artifact snapshot before/after."""
    root = Path(directory).resolve()
    initial_verification = verify_prepared_corpus_artifacts(root)
    audit = audit_corpus_splits(root)
    if not audit["ready_for_training_review"]:
        details = ", ".join(audit["errors"])
        raise ValueError(f"prepared corpus audit failed: {details}")

    try:
        final_verification = verify_prepared_corpus_artifacts(
            root,
            expected_artifacts=initial_verification["artifacts"],
        )
    except ValueError as error:
        raise ValueError(
            f"prepared corpus artifacts changed during audit: {error}"
        ) from error
    if (
        initial_verification["legacy_without_manifest"]
        and not final_verification["legacy_without_manifest"]
    ):
        raise ValueError("prepared corpus manifest appeared during audit")
    audit["artifact_verification"] = final_verification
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
