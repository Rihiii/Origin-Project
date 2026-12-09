"""Load audited, pre-split JSONL corpora for native ORIGIN training."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from .corpus_audit import audit_corpus_splits

def read_jsonl_documents(path: str | Path) -> list[str]:
    """Read text records strictly, reporting the exact malformed line."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"prepared corpus split not found: {source}")
    documents: list[str] = []
    with source.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON in {source} at line {line_number}: {error.msg}") from error
            if isinstance(record, str):
                text = record
            elif isinstance(record, dict):
                text = record.get("text", record.get("document"))
            else:
                text = None
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"record in {source} at line {line_number} must contain non-empty text")
            normalized = text.strip()
            if "\ufffd" in normalized or "\x00" in normalized:
                raise ValueError(f"invalid replacement/NUL character in {source} at line {line_number}")
            documents.append(normalized)
    return documents

def load_prepared_corpus_splits(directory: str | Path) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Audit and load train/validation/test without re-splitting or leakage."""
    root = Path(directory)
    audit = audit_corpus_splits(root)
    if not audit["ready_for_training_review"]:
        details = ", ".join(audit["errors"])
        raise ValueError(f"prepared corpus audit failed: {details}")
    splits = {name: read_jsonl_documents(root / f"{name}.jsonl")
              for name in ("train", "validation", "test")}
    return splits, audit
