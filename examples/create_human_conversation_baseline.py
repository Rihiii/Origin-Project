"""Create a blind human-answer template from an ORIGIN capability test set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Mapping

from src.origin.conversation_benchmark import (
    REVIEW_FIELDS,
    REVIEW_FIELD_DESCRIPTIONS,
)
from src.origin.dialogue_data import iter_dialogue_dataset, validate_dialogues


def build_human_baseline_template(dialogues: Iterable[Mapping]) -> dict:
    """Build a benchmark-compatible template containing prompts but no reference answers."""
    records = validate_dialogues(dialogues)
    conversations = []
    seen_ids = set()
    for conversation_index, dialogue in enumerate(records):
        group_id = dialogue.get("group_id")
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError(
                f"dialogue {conversation_index} needs a stable group_id for matched comparison"
            )
        if group_id in seen_ids:
            raise ValueError(f"duplicate group_id: {group_id}")
        seen_ids.add(group_id)

        messages = dialogue["messages"]
        start = 1 if messages[0]["role"] == "system" else 0
        user_messages = messages[start:]
        turns = []
        for index in range(0, len(user_messages), 2):
            turns.append({
                "user": user_messages[index]["content"],
                "generated": "",
                "review": {
                    **{field: None for field in REVIEW_FIELDS},
                    "notes": "",
                },
            })
        conversations.append({
            "group_id": group_id,
            "scenario_tags": dialogue.get("scenario_tags", []),
            "turns": turns,
        })

    if not conversations:
        raise ValueError("at least one dialogue is required")
    return {
        "format": "origin-multi-turn-conversation-benchmark",
        "version": 2,
        "scope": "blind_human_baseline_for_matched_conversation_prompts",
        "answer_source": "human",
        "blind_review_instructions": [
            "Write each answer independently without viewing ORIGIN outputs.",
            "Do not copy reference or teacher answers into the generated field.",
            "Keep the group_id and user prompts unchanged so reports can be matched.",
            "After answering, rate every review field from 1 to 5 and add notes where useful.",
        ],
        "human_review_guide": {
            "rating_scale": "1=poor, 2=weak, 3=acceptable, 4=good, 5=excellent",
            "fields": list(REVIEW_FIELDS),
            "field_descriptions": dict(REVIEW_FIELD_DESCRIPTIONS),
        },
        "conversations": conversations,
    }


def write_human_baseline_template(
    dialogue_path: str | Path,
    output_path: str | Path,
) -> dict:
    """Read held-out dialogues and atomically write a blind human-answer template."""
    dialogues = list(iter_dialogue_dataset(dialogue_path))
    report = build_human_baseline_template(dialogues)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a human baseline template without showing ORIGIN/reference answers."
    )
    parser.add_argument(
        "--dialogues",
        default="data/dialogues/conversation_capability_eval_ja.jsonl",
    )
    parser.add_argument(
        "--output",
        default="artifacts/human-conversation-baseline-template.json",
    )
    args = parser.parse_args()
    report = write_human_baseline_template(args.dialogues, args.output)
    print(json.dumps({
        "dialogues": len(report["conversations"]),
        "turns": sum(len(item["turns"]) for item in report["conversations"]),
        "review_axes": len(REVIEW_FIELDS),
        "output": args.output,
        "reference_answers_included": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
