"""Prepare quality-filtered Japanese multi-turn OpenAssistant chat examples.

The upstream Japanese release is a DeepL-translated ShareGPT conversion of OASST2.
It is used as continuity/instruction data, not treated as proof of native Japanese style.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from typing import Any


DATASET_ID = "kunishou/oasst2-chat-68k-ja"
UPSTREAM_DATASET = "kunishou/oasst2-135k-ja"
ORIGINAL_DATASET = "OpenAssistant/oasst2"
LICENSE = "Apache-2.0"
DATASET_CARD = "https://huggingface.co/datasets/kunishou/oasst2-chat-68k-ja"
_JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]")
_SPACE = re.compile(r"\s+")


def _prompt_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return _SPACE.sub(" ", normalized).strip()


def _normalize_conversation(row: Any, *, max_message_characters: int) -> list[dict] | None:
    if not isinstance(row, dict):
        return None
    raw = row.get("conversations")
    if not isinstance(raw, list) or not 4 <= len(raw) <= 7 or len(raw) % 2:
        return None
    messages = []
    expected = "human"
    for item in raw:
        if not isinstance(item, dict) or item.get("from") != expected:
            return None
        content = item.get("value")
        if not isinstance(content, str):
            return None
        content = unicodedata.normalize("NFC", content).strip()
        if not 5 <= len(content) <= max_message_characters or _CONTROL.search(content):
            return None
        japanese_ratio = len(_JAPANESE.findall(content)) / max(len(content), 1)
        # Technical answers can contain code and Latin product names, but each
        # turn must still contain an appreciable amount of Japanese text.
        if japanese_ratio < 0.08:
            return None
        messages.append({
            "role": "user" if expected == "human" else "assistant",
            "content": content,
        })
        expected = "gpt" if expected == "human" else "human"
    if expected != "human" or messages[-1]["role"] != "assistant":
        return None
    assistant_messages = [m["content"] for m in messages if m["role"] == "assistant"]
    if any(
        phrase in "\n".join(assistant_messages).casefold()
        for phrase in (
            "as an ai language model",
            "as a language model",
            "私は言語モデルなので",
            "私は人工知能なので",
        )
    ):
        return None
    return messages


def prepare_oasst2_multiturn(
    rows: Iterable[dict],
    output_path: str | Path,
    manifest_path: str | Path,
    *,
    dataset_revision: str,
    max_dialogues: int = 1000,
    minimum_dialogues: int = 500,
    max_message_characters: int = 5000,
    seed: int = 42,
) -> dict:
    if not isinstance(dataset_revision, str) or len(dataset_revision) < 20:
        raise ValueError("dataset_revision must be an immutable commit SHA")
    for value, name in (
        (max_dialogues, "max_dialogues"),
        (minimum_dialogues, "minimum_dialogues"),
        (max_message_characters, "max_message_characters"),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if minimum_dialogues > max_dialogues:
        raise ValueError("minimum_dialogues must not exceed max_dialogues")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")

    selected = []
    seen_transcripts = set()
    seen_prompts = set()
    rows_seen = rows_rejected = exact_duplicates = repeated_prompts = 0
    rng = random.Random(seed)
    # A reservoir is unnecessary for this bounded experiment: the Hugging Face
    # stream is shuffled with a fixed seed before this quality gate is applied.
    for row in rows:
        rows_seen += 1
        messages = _normalize_conversation(
            row, max_message_characters=max_message_characters,
        )
        if messages is None:
            rows_rejected += 1
            continue
        prompt_key = _prompt_key(messages[0]["content"])
        if prompt_key in seen_prompts:
            repeated_prompts += 1
            continue
        fingerprint = hashlib.sha256(
            json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if fingerprint in seen_transcripts:
            exact_duplicates += 1
            continue
        seen_prompts.add(prompt_key)
        seen_transcripts.add(fingerprint)
        selected.append({
            "group_id": f"oasst2-ja-{rows_seen:08d}",
            "messages": messages,
        })
        if len(selected) >= max_dialogues:
            break

    if len(selected) < minimum_dialogues:
        raise ValueError(
            f"only {len(selected)} quality-filtered multi-turn conversations found; "
            f"at least {minimum_dialogues} required"
        )

    rng.shuffle(selected)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for record in selected:
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            handle.write(line)
            hasher.update(line.encode("utf-8"))

    manifest = {
        "format": "origin-oasst2-japanese-multiturn",
        "version": 1,
        "source": {
            "dataset": DATASET_ID,
            "revision": dataset_revision,
            "upstream_dataset": UPSTREAM_DATASET,
            "original_dataset": ORIGINAL_DATASET,
            "license": LICENSE,
            "dataset_card": DATASET_CARD,
            "translation_method": "DeepL machine translation from the original OASST2 release",
        },
        "filters": {
            "conversation_message_count": "4-6 messages; complete user/assistant pairs only",
            "maximum_message_characters": max_message_characters,
            "minimum_japanese_character_ratio_per_message": 0.08,
            "exact_transcript_deduplication": True,
            "duplicate_initial_prompt_deduplication": True,
            "reject_obvious_language_model_disclaimer_templates": True,
        },
        "counts": {
            "rows_seen": rows_seen,
            "dialogues_selected": len(selected),
            "rows_rejected": rows_rejected,
            "exact_duplicates_removed": exact_duplicates,
            "repeated_initial_prompts_removed": repeated_prompts,
            "average_user_turns": (
                sum(sum(m["role"] == "user" for m in d["messages"]) for d in selected)
                / len(selected)
            ),
        },
        "output": str(destination),
        "output_sha256": hasher.hexdigest(),
        "limitations": [
            "The Japanese release is machine-translated from OpenAssistant/OASST2; some phrasing may be unnatural.",
            "Duplicate initial prompts are removed because source rows include alternative responses to the same prompt.",
            "Community responses are not guaranteed to be factually correct or safe.",
            "A small filtered sample is a training signal, not a complete measure of natural conversation.",
            "The Apache-2.0 release license and upstream provenance must be preserved when redistributing derived data.",
        ],
    }
    manifest_destination = Path(manifest_path)
    manifest_destination.parent.mkdir(parents=True, exist_ok=True)
    manifest_destination.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def load_huggingface_oasst2(output_path, manifest_path, *, max_dialogues, minimum_dialogues, seed):
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi
    except ImportError as error:
        raise RuntimeError("Install the optional datasets and huggingface_hub packages to download OASST2.") from error
    revision = HfApi().dataset_info(DATASET_ID, revision="main").sha
    if not isinstance(revision, str) or len(revision) < 20:
        raise RuntimeError("could not resolve the immutable OASST2 Japanese dataset revision")
    stream = load_dataset(DATASET_ID, split="train", streaming=True, revision=revision)
    stream = stream.shuffle(seed=seed, buffer_size=10000)
    return prepare_oasst2_multiturn(
        stream, output_path, manifest_path, dataset_revision=revision,
        max_dialogues=max_dialogues, minimum_dialogues=minimum_dialogues, seed=seed,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Download a filtered multi-turn Japanese OpenAssistant conversation sample."
    )
    parser.add_argument("--output", default="/tmp/origin-oasst2-ja.jsonl")
    parser.add_argument("--manifest", default="artifacts/oasst2-ja-manifest.json")
    parser.add_argument("--max-dialogues", type=int, default=1000)
    parser.add_argument("--minimum-dialogues", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = load_huggingface_oasst2(
        args.output, args.manifest, max_dialogues=args.max_dialogues,
        minimum_dialogues=args.minimum_dialogues, seed=args.seed,
    )
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
