"""Audit the explicitly experimental, template-augmented Architect seed corpus.

This audit checks provenance and structure only. It never marks examples as
human-reviewed or approves a checkpoint for production use.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.origin.dialogue_data import validate_dialogues


EXPECTED_REVIEW_STATUS = "synthetic_draft_requires_human_review"
EXPECTED_GENERATION = "template_augmented_original"
EXPECTED_LICENSE = "CC0-1.0"
EXPECTED_SOURCE = "derived_from_origin_foundational_knowledge"


def audit_corpus(input_path: str | Path) -> dict[str, Any]:
    source = Path(input_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    ids: set[str] = set()
    topics: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    rows = 0
    errors: list[str] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                errors.append(f"line_{line_number}:invalid_json:{error.msg}")
                continue
            if not isinstance(record, dict):
                errors.append(f"line_{line_number}:record_must_be_object")
                continue
            metadata = record.get("metadata")
            if not isinstance(metadata, dict):
                errors.append(f"line_{line_number}:metadata_missing")
                continue
            record_id = metadata.get("id")
            if not isinstance(record_id, str) or not record_id.strip():
                errors.append(f"line_{line_number}:metadata_id_missing")
            elif record_id in ids:
                errors.append(f"line_{line_number}:duplicate_id:{record_id}")
            else:
                ids.add(record_id)
            for field, expected in (
                ("review_status", EXPECTED_REVIEW_STATUS),
                ("generation", EXPECTED_GENERATION),
                ("license", EXPECTED_LICENSE),
                ("source", EXPECTED_SOURCE),
            ):
                if metadata.get(field) != expected:
                    errors.append(
                        f"line_{line_number}:unexpected_{field}:"
                        f"{metadata.get(field)!r}"
                    )
            topic = metadata.get("topic_id")
            category = metadata.get("category")
            if isinstance(topic, str) and topic:
                topics[topic] += 1
            else:
                errors.append(f"line_{line_number}:topic_id_missing")
            if isinstance(category, str) and category:
                categories[category] += 1
            else:
                errors.append(f"line_{line_number}:category_missing")
            try:
                normalized = validate_dialogues([record])[0]
                roles = [message["role"] for message in normalized["messages"]]
                if roles != ["system", "user", "assistant"]:
                    errors.append(f"line_{line_number}:unexpected_role_sequence")
            except (TypeError, ValueError) as error:
                errors.append(f"line_{line_number}:invalid_dialogue:{error}")
            rows += 1

    if rows == 0:
        errors.append("empty_corpus")
    return {
        "format": "origin-architect-experimental-corpus-audit",
        "version": 1,
        "source": str(source),
        "source_sha256": digest,
        "records": rows,
        "unique_ids": len(ids),
        "topics": len(topics),
        "categories": dict(sorted(categories.items())),
        "review_statuses": {EXPECTED_REVIEW_STATUS: rows} if rows else {},
        "generation_methods": {EXPECTED_GENERATION: rows} if rows else {},
        "license": EXPECTED_LICENSE,
        "errors": errors,
        "ready_for_experimental_training": not errors,
        "training_classification": "experimental_only",
        "human_review_required": True,
        "automatic_quality_approval": False,
        "production_deployment_allowed": False,
        "limitations": [
            "This audit checks structure and declared provenance, not factual correctness.",
            "The corpus is template-augmented synthetic draft material, not independently authored expert dialogue.",
            "CC0 metadata does not establish the correctness of generated answers.",
            "A successful training run is not evidence of useful reasoning or programming ability.",
            "This corpus must not be treated as human-reviewed or production-approved.",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/dialogues/architect_foundation_ja.jsonl")
    parser.add_argument("--output", default="reports/architect-experimental-corpus-audit.json")
    args = parser.parse_args(argv)
    report = audit_corpus(args.input)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ready_for_experimental_training"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
