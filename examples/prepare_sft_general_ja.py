"""Import an Apache-2.0 Japanese SFT shard with provenance and quality gates."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from typing import Any
from src.origin.dialogue_data import iter_dialogue_dataset, save_dialogue_dataset, validate_dialogues

_REQUIRED_CHECKS = (
    "two_turn_chat", "per_message_japanese_ratio", "exact_deduplication",
    "near_duplicate_prompt_simhash", "template_repetition_screen", "safety_recency_screen",
)

def _quality_gated_record(record: Any) -> dict | None:
    if not isinstance(record, dict) or record.get("language") != "ja":
        return None
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        return None
    if [m.get("role") for m in messages if isinstance(m, dict)] != ["user", "assistant"]:
        return None
    if any(not isinstance(m.get("content"), str) or not m["content"].strip() or len(m["content"]) > 12000 for m in messages):
        return None
    checks = record.get("quality_checks")
    if not isinstance(checks, dict) or any(checks.get(key) is not True for key in _REQUIRED_CHECKS):
        return None
    scores = record.get("quality_scores")
    if not isinstance(scores, dict) or not scores:
        return None
    for score in scores.values():
        if not isinstance(score, (int, float)) or isinstance(score, bool) or not 4 <= score <= 5:
            return None
    provenance = record.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("source_license") != "Apache-2.0":
        return None
    if not isinstance(provenance.get("source_dataset"), str) or not provenance["source_dataset"]:
        return None
    record_id = record.get("id")
    if not isinstance(record_id, str) or not record_id.strip():
        return None
    return validate_dialogues([{
        "group_id": "sft-general-ja:" + record_id,
        "messages": messages,
    }])[0]

def prepare_sft_general_ja(source_path, curated_path, output_path, manifest_path, *, multiturn_path=None, minimum_records=1000, maximum_records=1200):
    if not isinstance(minimum_records, int) or isinstance(minimum_records, bool) or minimum_records < 1:
        raise ValueError("minimum_records must be a positive integer")
    if not isinstance(maximum_records, int) or isinstance(maximum_records, bool) or maximum_records < minimum_records:
        raise ValueError("maximum_records must be >= minimum_records")
    source = Path(source_path)
    digest = hashlib.sha256()
    selected, seen = [], set()
    rows_seen = rejected = duplicates = 0
    with source.open("rb") as handle:
        for raw_line in handle:
            digest.update(raw_line)
            if not raw_line.strip():
                continue
            rows_seen += 1
            if len(selected) >= maximum_records:
                continue
            try:
                record = json.loads(raw_line)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(f"invalid source JSONL at line {rows_seen}") from error
            normalized = _quality_gated_record(record)
            if normalized is None:
                rejected += 1
                continue
            fingerprint = hashlib.sha256(json.dumps(normalized["messages"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            if fingerprint in seen:
                duplicates += 1
                continue
            seen.add(fingerprint)
            selected.append(normalized)
    if len(selected) < minimum_records:
        raise ValueError(f"only {len(selected)} quality-gated records found; at least {minimum_records} required")
    source_records_selected = len(selected)
    multiturn_dialogues = list(iter_dialogue_dataset(multiturn_path)) if multiturn_path else []
    curated_dialogues = list(iter_dialogue_dataset(curated_path))
    multiturn_added = curated_added = 0
    for dialogue in multiturn_dialogues:
        fingerprint = hashlib.sha256(json.dumps(dialogue["messages"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if fingerprint in seen:
            duplicates += 1
            continue
        seen.add(fingerprint)
        selected.append(dialogue)
        multiturn_added += 1
    for dialogue in curated_dialogues:
        fingerprint = hashlib.sha256(json.dumps(dialogue["messages"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if fingerprint in seen:
            duplicates += 1
            continue
        seen.add(fingerprint)
        selected.append(dialogue)
        curated_added += 1
    count = save_dialogue_dataset(output_path, selected)
    report = {
        "format": "origin-combined-ja-dialogue-corpus", "version": 1,
        "source": {
            "dataset": "OysterCoreAI/SFT-General-Japanese-60K", "revision": "3af916a",
            "file": source.name, "license": "Apache-2.0",
            "source_file_sha256": digest.hexdigest(),
            "upstream": "llm-jp/magpie-sft-v1.0",
            "upstream_license": "Apache-2.0 (per row-level provenance)",
        },
        "filters": {
            "language": "ja", "two_turn_user_assistant_only": True,
            "all_required_quality_checks_true": list(_REQUIRED_CHECKS),
            "all_quality_scores_at_least_4_of_5": True,
            "source_license_must_be_apache_2_0": True, "maximum_message_characters": 12000,
        },
        "counts": {
            "source_rows_seen": rows_seen, "source_records_selected": source_records_selected,
            "source_records_rejected": rejected, "exact_duplicates_removed": duplicates,
            "oasst2_multiturn_dialogues_added": multiturn_added, "curated_multiturn_dialogues_added": curated_added, "combined_dialogues": count,
        },
        "output": str(output_path),
        "limitations": [
            "The external source consists of independent two-turn instruction/response examples, not long natural conversations.",
            "A quality score is a dataset release signal, not a guarantee that every fact is correct.",
            "The authored multi-turn corpus is a separate, smaller conversational continuity signal.",
            "Human review remains necessary for factuality, context continuity, tone, naturalness and safety.",
        ],
    }
    destination = Path(manifest_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report

def main():
    parser = argparse.ArgumentParser(description="Import licensed Japanese instruction data and combine it with ORIGIN multi-turn examples.")
    parser.add_argument("--source", required=True)
    parser.add_argument("--curated", default="data/dialogues/natural_conversation_ja.jsonl")
    parser.add_argument("--output", default="/tmp/origin-combined-ja.jsonl")
    parser.add_argument("--manifest", default="artifacts/third-party-data-manifest.json")
    parser.add_argument("--multiturn", help="Optional quality-filtered multi-turn conversation JSONL.")
    parser.add_argument("--minimum-records", type=int, default=1000)
    parser.add_argument("--maximum-records", type=int, default=1200)
    args = parser.parse_args()
    report = prepare_sft_general_ja(args.source, args.curated, args.output, args.manifest, multiturn_path=args.multiturn, minimum_records=args.minimum_records, maximum_records=args.maximum_records)
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
