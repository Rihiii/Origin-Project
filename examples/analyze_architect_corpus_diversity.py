"""Measure template dependence and response reuse in the Architect dialogue corpus.

This is a structural diversity diagnostic only. It does not assess factuality,
helpfulness, safety, originality, or whether any example is suitable for training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

_TEMPLATE_OPENERS = (
    "結論から説明します。",
    "まず基本を押さえます。",
    "実務で考える場合も、次の原則が重要です。",
    "確認すべきポイントは次のとおりです。",
)


def _messages(row: dict) -> tuple[str, str]:
    messages = row.get("messages")
    if not isinstance(messages, list):
        raise ValueError("each row must contain a messages list")
    users = [m.get("content", "") for m in messages if m.get("role") == "user"]
    assistants = [m.get("content", "") for m in messages if m.get("role") == "assistant"]
    if len(users) != 1 or len(assistants) != 1:
        raise ValueError("each corpus row must contain exactly one user and one assistant message")
    if not isinstance(users[0], str) or not isinstance(assistants[0], str):
        raise ValueError("message content must be text")
    return users[0].strip(), assistants[0].strip()


def _core_response(response: str) -> tuple[str, str | None]:
    for opener in _TEMPLATE_OPENERS:
        if response.startswith(opener):
            return response[len(opener):].strip(), opener
    return response, None


def analyze_corpus(path: str | Path) -> dict:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on line {line_number}") from error
    if not rows:
        raise ValueError("corpus must not be empty")

    prompts = []
    responses = []
    core_responses = []
    openers = Counter()
    topic_rows = defaultdict(list)
    core_groups = defaultdict(list)

    for row in rows:
        prompt, response = _messages(row)
        metadata = row.get("metadata") or {}
        topic = metadata.get("topic_id", "unknown")
        record_id = metadata.get("id", "unknown")
        core, opener = _core_response(response)
        prompts.append(prompt)
        responses.append(response)
        core_responses.append(core)
        openers[opener or "(no recognized opener)"] += 1
        topic_rows[topic].append((prompt, core))
        digest = hashlib.sha256(core.encode("utf-8")).hexdigest()
        core_groups[digest].append({"id": record_id, "topic_id": topic})

    repeated_groups = [
        {"count": len(items), "records": items[:8]}
        for items in core_groups.values()
        if len(items) > 1
    ]
    repeated_groups.sort(key=lambda item: item["count"], reverse=True)

    per_topic = []
    for topic, items in sorted(topic_rows.items()):
        per_topic.append({
            "topic_id": topic,
            "dialogues": len(items),
            "unique_prompts": len({prompt for prompt, _ in items}),
            "unique_core_responses": len({core for _, core in items}),
        })

    total = len(rows)
    unique_core = len(set(core_responses))
    return {
        "report_type": "architect_corpus_diversity_diagnostic",
        "classification": "structural_diagnostic_only",
        "source_file": Path(path).name,
        "dialogues": total,
        "topics": len(topic_rows),
        "unique_prompts": len(set(prompts)),
        "unique_full_responses": len(set(responses)),
        "unique_core_responses_after_known_openers": unique_core,
        "core_response_reuse_ratio": round((total - unique_core) / total, 6),
        "recognized_template_openers": dict(openers.most_common()),
        "repeated_core_response_groups": len(repeated_groups),
        "largest_repeated_core_groups": repeated_groups[:20],
        "per_topic": per_topic,
        "limitations": [
            "This diagnostic detects exact structural reuse after removing a small known list of openers.",
            "It does not detect paraphrases or semantic similarity.",
            "It does not evaluate factual correctness, code correctness, usefulness, safety, or language quality.",
            "A high or low diversity value is not an approval decision for model training.",
        ],
        "human_review_required": True,
        "automatic_quality_approval": False,
        "production_deployment_allowed": False,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/dialogues/architect_foundation_ja.jsonl")
    parser.add_argument("--output", default="reports/architect-corpus-diversity.json")
    args = parser.parse_args(argv)
    report = analyze_corpus(args.input)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
