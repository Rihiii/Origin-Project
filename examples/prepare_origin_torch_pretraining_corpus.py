"""Prepare a small, provenance-tracked Japanese pretraining corpus from LLM-jp Wikipedia.

Only the Japanese Wikipedia sub-corpus is read. The data card identifies CC BY-SA 3.0
as its license; source article IDs and URLs are preserved in the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable

DATASET_ID = "Podtech/llm-jp-corpus-v4-ja_wiki"
LICENSE = "CC-BY-SA-3.0"
UPSTREAM = "https://gitlab.llm-jp.nii.ac.jp/datasets/llm-jp-corpus-v4"
DATASET_CARD = "https://huggingface.co/datasets/Podtech/llm-jp-corpus-v4-ja_wiki"
_KANA = re.compile(r"[\u3040-\u30ff]")
_KANJI = re.compile(r"[\u3400-\u9fff]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]")
_SPACE = re.compile(r"\s+")


def _normalize_record(row: Any, *, min_characters: int, max_characters: int) -> dict | None:
    if not isinstance(row, dict) or not isinstance(row.get("text"), str):
        return None
    text = _SPACE.sub(" ", row["text"]).strip()
    if not min_characters <= len(text) <= max_characters:
        return None
    if _CONTROL.search(text):
        return None
    japanese = len(_KANA.findall(text)) + len(_KANJI.findall(text))
    if japanese / max(len(text), 1) < 0.18:
        return None
    meta = row.get("meta")
    if not isinstance(meta, dict):
        return None
    source_url = meta.get("url")
    source_id = meta.get("id")
    title = meta.get("title")
    if (
        not isinstance(source_url, str)
        or not source_url.startswith("https://ja.wikipedia.org/wiki/")
        or not isinstance(source_id, (str, int))
        or not str(source_id).strip()
    ):
        return None
    return {
        "text": text,
        "source_id": str(source_id),
        "source_title": title.strip() if isinstance(title, str) else "",
        "source_url": source_url,
    }


def prepare_corpus_from_rows(
    rows: Iterable[dict],
    output_dir: str | Path,
    *,
    dataset_revision: str,
    max_documents: int = 600,
    min_documents: int = 300,
    min_characters: int = 200,
    max_characters: int = 6000,
    seed: int = 42,
) -> dict:
    if not isinstance(dataset_revision, str) or not dataset_revision.strip():
        raise ValueError("dataset_revision must be a non-empty immutable revision")
    for value, name in (
        (max_documents, "max_documents"),
        (min_documents, "min_documents"),
        (min_characters, "min_characters"),
        (max_characters, "max_characters"),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if min_documents > max_documents or min_characters > max_characters:
        raise ValueError("minimum values must not exceed maximum values")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")

    selected = []
    seen_hashes = set()
    seen_ids = set()
    rows_seen = rejected = duplicate_texts = duplicate_ids = 0
    for row in rows:
        rows_seen += 1
        candidate = _normalize_record(
            row, min_characters=min_characters, max_characters=max_characters,
        )
        if candidate is None:
            rejected += 1
            continue
        digest = hashlib.sha256(candidate["text"].encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            duplicate_texts += 1
            continue
        if candidate["source_id"] in seen_ids:
            duplicate_ids += 1
            continue
        seen_hashes.add(digest)
        seen_ids.add(candidate["source_id"])
        selected.append({**candidate, "sha256": digest})
        if len(selected) >= max_documents:
            break

    if len(selected) < min_documents:
        raise ValueError(
            f"only {len(selected)} quality-filtered documents were found; "
            f"at least {min_documents} required"
        )

    random.Random(seed).shuffle(selected)
    train_end = max(1, int(len(selected) * 0.90))
    validation_end = max(train_end + 1, int(len(selected) * 0.95))
    if validation_end >= len(selected):
        validation_end = len(selected) - 1
    splits = {
        "train": selected[:train_end],
        "validation": selected[train_end:validation_end],
        "test": selected[validation_end:],
    }
    if any(not split for split in splits.values()):
        raise ValueError("corpus is too small to create non-empty train/validation/test splits")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name, records in splits.items():
        destination = root / f"{name}.jsonl"
        hasher = hashlib.sha256()
        with destination.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                line = json.dumps(
                    {"text": record["text"], "source_id": record["source_id"],
                     "source_url": record["source_url"]},
                    ensure_ascii=False, separators=(",", ":"),
                ) + "\n"
                handle.write(line)
                hasher.update(line.encode("utf-8"))
        artifacts[name] = {
            "documents": len(records),
            "sha256": hasher.hexdigest(),
            "path": str(destination),
            "source_ids": [record["source_id"] for record in records],
            "source_titles": [record["source_title"] for record in records],
            "source_urls": [record["source_url"] for record in records],
        }

    manifest = {
        "format": "origin-japanese-pretraining-corpus",
        "version": 1,
        "dataset": DATASET_ID,
        "dataset_revision": dataset_revision,
        "license": LICENSE,
        "dataset_card": DATASET_CARD,
        "upstream": UPSTREAM,
        "attribution": (
            "LLM-jp Corpus Building Working Group and the original Japanese Wikipedia "
            "contributors. Source article URLs are retained in each split."
        ),
        "filters": {
            "required_source_url_prefix": "https://ja.wikipedia.org/wiki/",
            "minimum_characters": min_characters,
            "maximum_characters": max_characters,
            "minimum_japanese_kana_kanji_ratio": 0.18,
            "exact_text_deduplication": True,
            "source_id_deduplication": True,
        },
        "counts": {
            "rows_seen": rows_seen,
            "documents_selected": len(selected),
            "rows_rejected": rejected,
            "duplicate_texts_removed": duplicate_texts,
            "duplicate_source_ids_removed": duplicate_ids,
        },
        "splits": artifacts,
        "limitations": [
            "This is encyclopedic text, not conversational data; conversational style is learned in the later dialogue fine-tuning stage.",
            "Automated filters do not establish factual accuracy or remove every personal reference.",
            "The source is CC BY-SA 3.0; review attribution and ShareAlike obligations before redistributing derived model artifacts.",
            "A small sample is a learning experiment, not broad Japanese language pretraining.",
        ],
    }
    manifest_path = root / "pretraining_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def load_huggingface_corpus(output_dir: str | Path, *, max_documents: int, min_documents: int, seed: int) -> dict:
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi
    except ImportError as error:
        raise RuntimeError(
            "Install the optional 'datasets' and 'huggingface_hub' packages to download the corpus."
        ) from error
    revision = HfApi().dataset_info(DATASET_ID, revision="main").sha
    if not isinstance(revision, str) or len(revision) < 20:
        raise RuntimeError("could not resolve an immutable Hugging Face dataset revision")
    stream = load_dataset(
        DATASET_ID, split="train", streaming=True, revision=revision,
    )
    stream = stream.shuffle(seed=seed, buffer_size=10000)
    return prepare_corpus_from_rows(
        stream, output_dir, dataset_revision=revision,
        max_documents=max_documents, min_documents=min_documents, seed=seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and quality-filter a small Japanese Wikipedia pretraining sample."
    )
    parser.add_argument("--output-dir", default="/tmp/origin-japanese-pretraining")
    parser.add_argument("--max-documents", type=int, default=600)
    parser.add_argument("--min-documents", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = load_huggingface_corpus(
        args.output_dir, max_documents=args.max_documents,
        min_documents=args.min_documents, seed=args.seed,
    )
    print(json.dumps({
        "dataset_revision": manifest["dataset_revision"],
        "counts": manifest["counts"],
        "splits": {
            name: details["documents"] for name, details in manifest["splits"].items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
