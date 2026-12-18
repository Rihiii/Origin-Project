"""Convert audited Japanese text splits into assistant-targeted training dialogues.

Each source document is kept in its existing train/validation/test split. The user
prefix is context only; all document text and the EOS token are assistant targets.
This lets the packed dialogue trainer reuse the base checkpoint's tokenizer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterator

from src.origin.dialogue_data import save_dialogue_dataset


_PREFIX = "次の日本語文章を読み、内容を踏まえて返答してください。"


def _iter_rows(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON in {path} at line {line_number}") from error
            if not isinstance(row, dict):
                raise ValueError(f"record in {path} at line {line_number} must be an object")
            text = row.get("text")
            source_id = row.get("source_id")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"record in {path} at line {line_number} has no text")
            if not isinstance(source_id, (str, int)) or not str(source_id).strip():
                raise ValueError(f"record in {path} at line {line_number} has no source_id")
            yield {"text": text.strip(), "source_id": str(source_id).strip()}


def prepare_pretraining_dialogues(
    corpus_dir: str | Path,
    output_dir: str | Path,
) -> dict:
    """Convert a prepared text corpus while preserving its leakage-safe splits."""
    source_root = Path(corpus_dir)
    destination_root = Path(output_dir)
    source_manifest_path = source_root / "pretraining_manifest.json"
    if not source_manifest_path.is_file():
        raise FileNotFoundError(f"missing pretraining manifest: {source_manifest_path}")
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("format") != "origin-japanese-pretraining-corpus":
        raise ValueError("unsupported Japanese pretraining corpus manifest")

    destination_root.mkdir(parents=True, exist_ok=True)
    seen_ids: set[str] = set()
    seen_text_hashes: set[str] = set()
    split_reports: dict[str, dict] = {}

    for split_name in ("train", "validation", "test"):
        source_path = source_root / f"{split_name}.jsonl"
        if not source_path.is_file():
            raise FileNotFoundError(f"missing {split_name} split: {source_path}")

        records = []
        digest = hashlib.sha256()
        for row in _iter_rows(source_path):
            source_id = row["source_id"]
            text_hash = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
            if source_id in seen_ids:
                raise ValueError(f"duplicate source_id across corpus splits: {source_id}")
            if text_hash in seen_text_hashes:
                raise ValueError(f"duplicate document across corpus splits: {source_id}")
            seen_ids.add(source_id)
            seen_text_hashes.add(text_hash)
            records.append({
                "group_id": f"ja-wiki:{source_id}",
                "messages": [
                    {"role": "user", "content": _PREFIX},
                    {"role": "assistant", "content": row["text"]},
                ],
            })

        if not records:
            raise ValueError(f"{split_name} split contains no documents")

        output_path = destination_root / f"{split_name}.jsonl"
        save_dialogue_dataset(output_path, records)
        output_bytes = output_path.read_bytes()
        digest.update(output_bytes)
        split_reports[split_name] = {
            "documents": len(records),
            "path": str(output_path),
            "sha256": digest.hexdigest(),
            "bytes": len(output_bytes),
        }

    report = {
        "format": "origin-japanese-pretraining-dialogues",
        "version": 1,
        "source_dataset": source_manifest.get("dataset"),
        "source_revision": source_manifest.get("dataset_revision"),
        "source_license": source_manifest.get("license"),
        "target_mode": "assistant_document_tokens_and_eos",
        "user_prefix": _PREFIX,
        "splits": split_reports,
        "limitations": [
            "This is document-language pretraining formatted for the assistant-only packed trainer.",
            "The user prefix is context and is not a training target; article text and EOS are targets.",
            "The source corpus is encyclopedic, not a natural conversation corpus.",
            "Source licensing and attribution obligations remain applicable to derived checkpoints.",
        ],
    }
    report_path = destination_root / "pretraining-dialogues-manifest.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Japanese pretraining text splits to packed dialogue format."
    )
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    report = prepare_pretraining_dialogues(args.corpus_dir, args.output_dir)
    print(json.dumps({
        "source_dataset": report["source_dataset"],
        "source_revision": report["source_revision"],
        "source_license": report["source_license"],
        "splits": {
            name: details["documents"]
            for name, details in report["splits"].items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
