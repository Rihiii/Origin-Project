"""Experiment audit log and checkpoint catalog for ORIGIN."""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


def fingerprint_documents(documents: Iterable[str]) -> list[str]:
    """Return SHA-256 fingerprints; document contents are not retained."""
    fingerprints = []
    for document in documents:
        if not isinstance(document, str):
            raise TypeError("documents must contain only strings")
        fingerprints.append(hashlib.sha256(document.encode("utf-8")).hexdigest())
    return fingerprints


def record_training_run(
    path: str | Path,
    result: dict[str, Any],
    *,
    metadata: dict[str, Any] | None = None,
    documents: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Append one JSONL audit row with outcome, metrics, metadata and hashes."""
    if not isinstance(result, dict) or not isinstance(result.get("accepted"), bool):
        raise ValueError("result must contain a boolean accepted field")
    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError("metadata must be a dictionary")
    row = {
        "format": "origin-training-audit",
        "version": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "accepted": result["accepted"],
        "baseline_validation_loss": result.get("baseline_validation_loss"),
        "candidate_validation_loss": result.get("candidate_validation_loss"),
        "improvement": result.get("improvement"),
        "checkpoint_saved": bool(result.get("checkpoint_saved", False)),
        "metadata": metadata or {},
        "document_fingerprints": fingerprint_documents(documents or []),
    }
    encoded = json.dumps(row, ensure_ascii=False, allow_nan=False)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(encoded + "\n")
    return row


def load_training_runs(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate an ORIGIN JSONL audit log."""
    source = Path(path)
    if not source.exists():
        return []
    rows = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid audit log JSON on line {line_number}") from error
        if (not isinstance(row, dict)
                or row.get("format") != "origin-training-audit"
                or row.get("version") != 1
                or not isinstance(row.get("accepted"), bool)
                or not isinstance(row.get("metadata"), dict)
                or not isinstance(row.get("document_fingerprints"), list)):
            raise ValueError(f"invalid audit log record on line {line_number}")
        rows.append(row)
    return rows


def list_checkpoints(directory: str | Path) -> list[dict[str, Any]]:
    """List valid ORIGIN checkpoints in a directory, newest first."""
    root = Path(directory)
    if not root.exists():
        return []
    if not root.is_dir():
        raise ValueError("checkpoint path must be a directory")
    items = []
    for path in root.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("format") != "origin-transformer-checkpoint":
                continue
            config = payload.get("config", {})
            items.append({
                "name": path.name,
                "path": str(path),
                "version": payload.get("version"),
                "vocabulary_size": config.get("vocabulary_size"),
                "context_size": config.get("context_size"),
                "model_dimension": config.get("model_dimension"),
                "num_layers": config.get("num_layers", 1),
                "size_bytes": path.stat().st_size,
                "modified_time": path.stat().st_mtime,
            })
        except (OSError, json.JSONDecodeError, AttributeError):
            continue
    return sorted(items, key=lambda item: item["modified_time"], reverse=True)


def compare_checkpoints(
    paths: Sequence[str | Path],
    samples: Iterable[tuple[Sequence[int], int]],
) -> list[dict[str, Any]]:
    """Evaluate checkpoints on the same held-out samples, best loss first."""
    from .transformer_language_model import TransformerLanguageModel

    evaluation_data = [(list(context), target) for context, target in samples]
    if not evaluation_data:
        raise ValueError("evaluation samples must not be empty")
    if len(paths) < 2:
        raise ValueError("at least two checkpoint paths are required")
    results = []
    reference_vocabulary = None
    for checkpoint in paths:
        model, tokenizer = TransformerLanguageModel.load_checkpoint(checkpoint)
        if reference_vocabulary is None:
            reference_vocabulary = list(tokenizer.vocabulary)
        elif list(tokenizer.vocabulary) != reference_vocabulary:
            raise ValueError("all checkpoints must use the same tokenizer vocabulary")
        metrics = model.evaluate(evaluation_data)
        results.append({
            "path": str(checkpoint),
            "loss": metrics["loss"],
            "accuracy": metrics["accuracy"],
            "samples": metrics["samples"],
        })
    return sorted(results, key=lambda item: (item["loss"], -item["accuracy"]))


def restore_checkpoint(source: str | Path, destination: str | Path) -> Path:
    """Validate a checkpoint, then copy it to a chosen recovery destination."""
    from .transformer_language_model import TransformerLanguageModel

    source_path = Path(source)
    target_path = Path(destination)
    if source_path.resolve() == target_path.resolve():
        raise ValueError("source and destination must be different paths")
    TransformerLanguageModel.load_checkpoint(source_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, target_path)
    return target_path
