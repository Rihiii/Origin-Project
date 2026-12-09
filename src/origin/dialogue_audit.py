"""Audit dialogue datasets before ORIGIN training.

The audit reports structural and duplication signals only. It does not judge
truth, safety, copyright status, or whether an answer is actually helpful.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .dialogue_data import load_dialogue_dataset


def audit_dialogues(
    dialogues,
    *,
    min_assistant_characters: int = 8,
    max_message_characters: int = 12_000,
) -> dict[str, Any]:
    if (not isinstance(min_assistant_characters, int)
            or isinstance(min_assistant_characters, bool)
            or min_assistant_characters < 1):
        raise ValueError("min_assistant_characters must be a positive integer")
    if (not isinstance(max_message_characters, int)
            or isinstance(max_message_characters, bool)
            or max_message_characters < 1):
        raise ValueError("max_message_characters must be a positive integer")

    seen: dict[str, int] = {}
    duplicates = []
    warnings = []
    message_counts: Counter[str] = Counter()
    assistant_lengths = []
    user_lengths = []
    total_messages = 0
    total_characters = 0
    turn_counts = []

    for index, dialogue in enumerate(dialogues):
        messages = dialogue["messages"]
        turn_counts.append(sum(m["role"] == "user" for m in messages))
        normalized = json.dumps(messages, ensure_ascii=False, sort_keys=True,
                                separators=(",", ":"))
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if digest in seen:
            duplicates.append({"dialogue_index": index, "duplicate_of": seen[digest]})
        else:
            seen[digest] = index

        for message_index, message in enumerate(messages):
            role, body = message["role"], message["content"]
            length = len(body)
            message_counts[role] += 1
            total_messages += 1
            total_characters += length
            if role == "assistant":
                assistant_lengths.append(length)
                if length < min_assistant_characters:
                    warnings.append({
                        "dialogue_index": index,
                        "message_index": message_index,
                        "code": "assistant_answer_too_short",
                        "characters": length,
                    })
            elif role == "user":
                user_lengths.append(length)
            if length > max_message_characters:
                warnings.append({
                    "dialogue_index": index,
                    "message_index": message_index,
                    "code": "message_too_long",
                    "characters": length,
                })

    count = len(dialogues)
    return {
        "format": "origin-dialogue-audit",
        "version": 1,
        "summary": {
            "dialogues": count,
            "messages": total_messages,
            "characters": total_characters,
            "average_turns_per_dialogue": (
                sum(turn_counts) / count if count else 0.0
            ),
            "role_message_counts": dict(message_counts),
            "average_user_characters": (
                sum(user_lengths) / len(user_lengths) if user_lengths else 0.0
            ),
            "average_assistant_characters": (
                sum(assistant_lengths) / len(assistant_lengths)
                if assistant_lengths else 0.0
            ),
        },
        "duplicates": duplicates,
        "warnings": warnings,
        "limitations": [
            "Structural checks do not establish factual accuracy or semantic quality.",
            "Exact duplicate detection does not detect paraphrases or near-duplicates.",
            "Human review is required for factuality, safety, privacy, consent, and copyright.",
            "Remove secrets and personal data unless you have a valid basis and permission to use them.",
        ],
    }


def audit_dialogue_file(input_path: str | Path, output_path: str | Path) -> dict:
    records = load_dialogue_dataset(input_path)
    report = audit_dialogues(records)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    report["report_path"] = str(destination)
    return report
