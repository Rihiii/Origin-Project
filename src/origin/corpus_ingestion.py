"""Streaming ingestion of plain-text and JSONL corpora for ORIGIN."""
from __future__ import annotations

import hashlib
import codecs
from contextlib import ExitStack, closing
import json
import random
import re
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator


def discover_corpus_files(paths: Iterable[str | Path]) -> list[Path]:
    """Expand files/directories into a sorted list of supported corpus files."""
    found: set[Path] = set()
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            candidates = path.rglob("*")
        else:
            candidates = (path,)
        for candidate in candidates:
            if candidate.is_file() and candidate.suffix.lower() in {".txt", ".jsonl"}:
                found.add(candidate.resolve())
    return sorted(found)


def _validate_utf8_file(path: Path) -> None:
    """Validate the complete source file incrementally before accepting any rows.

    This prevents a late decoding error from leaving earlier paragraphs from the
    same malformed file in the published corpus.
    """
    decoder = codecs.getincrementaldecoder("utf-8-sig")("strict")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(64 * 1024), b""):
            decoder.decode(chunk, final=False)
        decoder.decode(b"", final=True)


def _iter_text_paragraphs(path: Path) -> Iterator[str]:
    paragraph: list[str] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                paragraph.append(line.rstrip("\r\n"))
            elif paragraph:
                yield "\n".join(paragraph)
                paragraph = []
    if paragraph:
        yield "\n".join(paragraph)


def _file_integrity(path: Path) -> dict:
    """Return a streaming SHA-256 digest, byte size, and JSONL record count."""
    digest = hashlib.sha256()
    byte_count = 0
    record_count = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            byte_count += len(chunk)
            record_count += chunk.count(b"\n")
    return {
        "sha256": digest.hexdigest(),
        "bytes": byte_count,
        "records": record_count,
    }


def _iter_jsonl_documents(
    path: Path, counters: Counter
) -> Iterator[tuple[str, str]]:
    """Yield text and a provenance group key without retaining the full file."""
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                counters["invalid_json"] += 1
                continue
            fallback_group = f"jsonl-record:{path.as_posix()}:{line_number}"
            if isinstance(item, str):
                yield item, fallback_group
            elif isinstance(item, dict):
                value = item.get("text", item.get("document"))
                if not isinstance(value, str):
                    counters["invalid_record"] += 1
                    continue
                group_id = item.get("group_id")
                if not isinstance(group_id, str) or not group_id:
                    group_id = item.get("source")
                if isinstance(group_id, str) and group_id:
                    yield value, f"external:{group_id}"
                else:
                    yield value, fallback_group
            else:
                counters["invalid_record"] += 1


def _normalize_document(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch in "\n\t" or ord(ch) >= 32)
    return "\n".join(line.strip() for line in text.split("\n")).strip()


def verify_corpus_artifacts(report: dict) -> dict:
    """Verify saved split files against their corpus report SHA-256 manifests."""
    if not isinstance(report, dict) or report.get("format") != "origin-corpus-report":
        raise ValueError("invalid corpus report")
    outputs = report.get("outputs")
    artifacts = report.get("artifacts")
    if not isinstance(outputs, dict) or not isinstance(artifacts, dict):
        raise ValueError("corpus report is missing output integrity metadata")

    checked: list[str] = []
    mismatches: list[dict] = []
    train_output = outputs.get("train")
    if not isinstance(train_output, str):
        raise ValueError("corpus report is missing train output metadata")
    marker = Path(train_output).parent / ".corpus_ingestion_in_progress"
    if marker.exists():
        return {
            "valid": False,
            "checked": [],
            "mismatches": [{"reason": "generation_in_progress"}],
        }
    for split in ("train", "validation", "test"):
        output = outputs.get(split)
        expected = artifacts.get(split)
        if not isinstance(output, str) or not isinstance(expected, dict):
            raise ValueError(f"corpus report is missing {split} artifact metadata")
        path = Path(output)
        if not path.is_file():
            mismatches.append({"split": split, "reason": "missing_file"})
            continue
        actual = _file_integrity(path)
        checked.append(split)
        for field in ("sha256", "bytes", "records"):
            if actual[field] != expected.get(field):
                mismatches.append({
                    "split": split,
                    "reason": "integrity_mismatch",
                    "field": field,
                    "expected": expected.get(field),
                    "actual": actual[field],
                })
    return {
        "valid": not mismatches and len(checked) == 3,
        "checked": checked,
        "mismatches": mismatches,
    }


def ingest_corpus(
    input_paths: Iterable[str | Path],
    output_dir: str | Path,
    *,
    min_characters: int = 20,
    max_characters: int = 100_000,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    seed: int = 42,
) -> dict:
    """Stream documents into deduplicated train/validation/test JSONL files.

    Deduplication stores SHA-256 digests (not document bodies) in a temporary
    SQLite index with a bounded page cache, not a corpus-sized Python set. A
    seeded online split keeps the full corpus out of RAM. The first three accepted unique
    documents seed train, validation, and test respectively, ensuring that a
    minimally sized corpus has all three splits. Remaining documents use the
    requested seeded random ratios. Tokenizer fitting must use train.jsonl only.
    """
    if not isinstance(min_characters, int) or isinstance(min_characters, bool) or min_characters < 1:
        raise ValueError("min_characters must be a positive integer")
    if not isinstance(max_characters, int) or isinstance(max_characters, bool) or max_characters < min_characters:
        raise ValueError("max_characters must be an integer >= min_characters")
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1 or train_ratio + validation_ratio >= 1:
        raise ValueError("split ratios must be positive and sum to less than 1")

    files = discover_corpus_files(input_paths)
    if not files:
        raise FileNotFoundError("no .txt or .jsonl corpus files found")
    # Reports contain reusable paths; store absolute paths so verification
    # remains valid even when the caller later changes working directories.
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    temporary_paths = {name: destination / (name + ".jsonl.tmp") for name in ("train", "validation", "test")}
    final_paths = {name: destination / (name + ".jsonl") for name in ("train", "validation", "test")}
    marker_path = destination / ".corpus_ingestion_in_progress"
    marker_path.write_text("corpus generation started\n", encoding="utf-8")
    counters: Counter = Counter()
    rng = random.Random(seed)
    split_order = ("train", "validation", "test")

    try:
        # Keep only SQLite's bounded page cache in RAM; one digest per document
        # is persisted to a temporary on-disk primary-key index.
        with tempfile.TemporaryDirectory(
            prefix=".origin-corpus-dedupe-", dir=destination
        ) as dedupe_directory:
            database_path = Path(dedupe_directory) / "seen.sqlite3"
            with closing(sqlite3.connect(database_path)) as dedupe_db:
                dedupe_db.execute("PRAGMA journal_mode = DELETE")
                dedupe_db.execute("PRAGMA temp_store = FILE")
                dedupe_db.execute("PRAGMA cache_size = -2048")
                dedupe_db.execute(
                    "CREATE TABLE seen_digests (digest BLOB PRIMARY KEY) WITHOUT ROWID"
                )
                dedupe_db.execute(
                    "CREATE TABLE source_group_splits ("
                    "group_digest BLOB PRIMARY KEY, split TEXT NOT NULL"
                    ") WITHOUT ROWID"
                )
                source_groups_assigned = 0
                source_group_counts: Counter = Counter()
                with ExitStack() as stack:
                    handles = {
                        name: stack.enter_context(
                            path.open("w", encoding="utf-8", newline="\n")
                        )
                        for name, path in temporary_paths.items()
                    }
                    for source in files:
                        counters["files"] += 1
                        try:
                            # Validate the whole source before yielding accepted
                            # documents so broken UTF-8 cannot contribute a prefix.
                            _validate_utf8_file(source)
                            rows = (
                                _iter_jsonl_documents(source, counters)
                                if source.suffix.lower() == ".jsonl"
                                else (
                                    (paragraph, f"file:{source.as_posix()}")
                                    for paragraph in _iter_text_paragraphs(source)
                                )
                            )
                            for raw, source_group_key in rows:
                                counters["documents_seen"] += 1
                                normalized = _normalize_document(raw)
                                length = len(normalized)
                                if length < min_characters:
                                    counters["too_short"] += 1
                                    continue
                                if length > max_characters:
                                    counters["too_long"] += 1
                                    continue
                                if "\ufffd" in normalized or "\x00" in normalized:
                                    counters["invalid_characters"] += 1
                                    continue
                                compact = re.sub(r"\s+", "", normalized)
                                if compact and len(set(compact)) / len(compact) < 0.02:
                                    counters["low_diversity"] += 1
                                    continue

                                digest = hashlib.sha256(
                                    normalized.casefold().encode("utf-8")
                                ).digest()
                                inserted = dedupe_db.execute(
                                    "INSERT OR IGNORE INTO seen_digests(digest) VALUES (?)",
                                    (digest,),
                                ).rowcount
                                if not inserted:
                                    counters["duplicates"] += 1
                                    continue

                                # Keep every row from one provenance group in one
                                # split. Only the SHA-256 group key is persisted.
                                group_digest = hashlib.sha256(
                                    source_group_key.encode("utf-8")
                                ).digest()
                                assigned = dedupe_db.execute(
                                    "SELECT split FROM source_group_splits "
                                    "WHERE group_digest = ?",
                                    (group_digest,),
                                ).fetchone()
                                if assigned is not None:
                                    split = assigned[0]
                                else:
                                    # Seed the first three accepted provenance groups
                                    # across Train / Validation / Test when available.
                                    if source_groups_assigned < len(split_order):
                                        split = split_order[source_groups_assigned]
                                    else:
                                        pick = rng.random()
                                        split = "train" if pick < train_ratio else (
                                            "validation"
                                            if pick < train_ratio + validation_ratio
                                            else "test"
                                        )
                                    dedupe_db.execute(
                                        "INSERT INTO source_group_splits(group_digest, split) "
                                        "VALUES (?, ?)",
                                        (group_digest, split),
                                    )
                                    source_groups_assigned += 1
                                    source_group_counts[split] += 1
                                record = {
                                    "text": normalized,
                                    "source": source.name,
                                    "source_group": group_digest.hex(),
                                }
                                handles[split].write(
                                    json.dumps(record, ensure_ascii=False) + "\n"
                                )
                                counters[split] += 1
                                counters["accepted_documents"] += 1
                                counters["characters"] += length
                        except UnicodeDecodeError:
                            counters["unreadable_files"] += 1
                    for handle in handles.values():
                        handle.flush()
                dedupe_db.commit()

        # The marker protects readers while the three independent file renames
        # are in progress. It is removed only after the new report is durable.
        for name in temporary_paths:
            temporary_paths[name].replace(final_paths[name])
    except Exception:
        for path in temporary_paths.values():
            path.unlink(missing_ok=True)
        # Keep the marker: existing outputs may now be from mixed generations.
        raise

    split_counts = {name: counters[name] for name in split_order}
    missing_splits = [name for name, count in split_counts.items() if count == 0]
    artifacts = {
        name: _file_integrity(final_paths[name])
        for name in split_order
    }
    for name in split_order:
        if artifacts[name]["records"] != split_counts[name]:
            raise RuntimeError(
                f"{name} artifact record count mismatch: "
                f"{artifacts[name]['records']} != {split_counts[name]}"
            )
    report = {
        "format": "origin-corpus-report",
        "version": 2,
        "seed": seed,
        "ratios": {"train": train_ratio, "validation": validation_ratio,
                   "test": 1.0 - train_ratio - validation_ratio},
        "counts": dict(counters),
        "split_coverage": {
            "counts": split_counts,
            "missing_splits": missing_splits,
            "ready_for_train_validation_test": not missing_splits,
        },
        "source_group_counts": {
            name: source_group_counts.get(name, 0) for name in split_order
        },
        "split_strategy": "provenance_group_assignment",
        "outputs": {name: str(path) for name, path in final_paths.items()},
        "artifacts": artifacts,
        "tokenizer_guidance": "Fit the tokenizer using train.jsonl only. Never fit on validation.jsonl or test.jsonl.",
        "limitations": [
            "Heuristic filtering cannot determine factual accuracy, safety, copyright status, or semantic usefulness.",
            "Source/provenance groups are assigned atomically to one split; independent documents without row-level source metadata are grouped by their input file.",
            "The first three accepted provenance groups are assigned one per split when available; if fewer than three groups contain accepted documents, missing splits are reported.",
            "Remaining source groups use seeded random assignment, which is reproducible for the same ordered inputs and seed but is not stratified by document count.",
            "Deduplication hashes are stored in a temporary SQLite index with a bounded 2 MiB page cache; temporary index files are removed after ingestion.",
            "The in-progress marker remains if split replacement or report persistence is interrupted; rerun ingestion to complete a new generation.",
        ],
    }
    report_path = destination / "corpus_report.json"
    temporary_report = destination / "corpus_report.json.tmp"
    temporary_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary_report.replace(report_path)
    report["report_path"] = str(report_path)
    marker_path.unlink(missing_ok=True)
    return report
