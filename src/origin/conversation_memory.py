"""Compact, extractive topic memory for long-running ORIGIN conversations.

Only text that appeared in completed exchanges is stored. This module does not
ask a small language model to invent summaries: it keeps short, attributable
snippets and retrieves them by conservative lexical/context cues.
"""
from __future__ import annotations

from datetime import datetime, timezone
from math import sqrt
import re
import unicodedata
from typing import Any

from .conversation_signals import _history_terms, analyze_dialogue_signals

_MAX_TOPICS = 12
_MAX_NOTES_PER_TOPIC = 4
_MAX_NOTE_CHARACTERS = 160
_MAX_TITLE_CHARACTERS = 64
_MAX_TERMS_PER_TOPIC = 120
_ACKNOWLEDGEMENT = re.compile(
    r"^(?:ありがとう(?:ございます)?|どうも|了解(?:しました)?|わかりました|分かりました|"
    r"わかった|分かった|はい|うん|なるほど|承知しました|助かりました|お願いします|ok|okay)"
    r"[!！。．.、…\\s]*$",
    re.IGNORECASE,
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clip_text(value: str, limit: int) -> str:
    normalized = " ".join(value.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: max(0, limit - 1)].rstrip() + "…"


def validate_topic_memories(value: Any) -> list[dict]:
    """Validate and normalize persisted topic memories; missing values are legacy-empty."""
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > _MAX_TOPICS:
        raise ValueError("topic_memories must be a list containing at most 12 topics")
    normalized = []
    seen_ids = set()
    for index, topic in enumerate(value):
        if not isinstance(topic, dict):
            raise ValueError(f"invalid topic memory at index {index}")
        topic_id = topic.get("topic_id")
        title = topic.get("title")
        terms = topic.get("terms")
        notes = topic.get("notes")
        updated_at = topic.get("updated_at")
        if (
            not isinstance(topic_id, str) or not topic_id.strip()
            or topic_id in seen_ids
            or not isinstance(title, str) or not title.strip()
            or len(title) > _MAX_TITLE_CHARACTERS
            or not isinstance(terms, list)
            or len(terms) > _MAX_TERMS_PER_TOPIC
            or any(not isinstance(term, str) or not term for term in terms)
            or not isinstance(notes, list)
            or len(notes) > _MAX_NOTES_PER_TOPIC
            or not isinstance(updated_at, str) or not updated_at.strip()
        ):
            raise ValueError(f"invalid topic memory at index {index}")
        seen_ids.add(topic_id)
        clean_notes = []
        for note in notes:
            if (
                not isinstance(note, dict)
                or note.get("role") not in {"user", "assistant"}
                or not isinstance(note.get("content"), str)
                or not note["content"].strip()
                or len(note["content"]) > _MAX_NOTE_CHARACTERS
            ):
                raise ValueError(f"invalid topic memory note at index {index}")
            clean_notes.append({"role": note["role"], "content": note["content"]})
        normalized.append({
            "topic_id": topic_id,
            "title": title,
            "terms": sorted(set(terms)),
            "notes": clean_notes,
            "updated_at": updated_at,
        })
    return normalized


def update_topic_memories(
    memories: list[dict],
    user_message: str,
    assistant_message: str,
    *,
    updated_at: str | None = None,
) -> list[dict]:
    """Append one completed exchange to its topic, or start a separate topic."""
    current = validate_topic_memories(memories)
    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("user_message must be a non-empty string")
    if not isinstance(assistant_message, str) or not assistant_message.strip():
        raise ValueError("assistant_message must be a non-empty string")
    stamp = updated_at or _timestamp()
    if not isinstance(stamp, str) or not stamp.strip():
        raise ValueError("updated_at must be a non-empty string")

    user_text = _clip_text(user_message, _MAX_NOTE_CHARACTERS)
    answer_text = _clip_text(assistant_message, _MAX_NOTE_CHARACTERS)
    query_terms = _history_terms(user_message)
    signals = analyze_dialogue_signals(user_message)
    normalized_message = unicodedata.normalize("NFKC", user_message).casefold().strip()
    is_acknowledgement = bool(_ACKNOWLEDGEMENT.fullmatch(normalized_message))
    target_index = None

    if current and not signals["topic_change"]:
        if signals["contextual_reference"] or is_acknowledgement:
            target_index = len(current) - 1
        elif len(query_terms) <= 2:
            # Short acknowledgements and lightweight follow-ups usually belong
            # to the current topic rather than creating a new one.
            target_index = len(current) - 1
        elif query_terms:
            candidates = []
            for index, topic in enumerate(current):
                overlap = query_terms.intersection(topic["terms"])
                if len(overlap) < 2:
                    continue
                score = len(overlap) / sqrt(
                    max(1, len(query_terms)) * max(1, len(topic["terms"]))
                )
                candidates.append((score, index))
            if candidates:
                score, index = max(candidates, key=lambda item: (item[0], item[1]))
                if score >= 0.12:
                    target_index = index

    if target_index is None:
        next_number = max(
            (
                int(topic["topic_id"].split("-", 1)[1])
                for topic in current
                if topic["topic_id"].startswith("topic-")
                and topic["topic_id"].split("-", 1)[1].isdigit()
            ),
            default=0,
        ) + 1
        current.append({
            "topic_id": f"topic-{next_number}",
            "title": _clip_text(user_message, _MAX_TITLE_CHARACTERS),
            "terms": sorted(query_terms)[:_MAX_TERMS_PER_TOPIC],
            "notes": [],
            "updated_at": stamp,
        })
        target_index = len(current) - 1

    topic = current[target_index]
    topic["terms"] = sorted(set(topic["terms"]).union(query_terms))[:_MAX_TERMS_PER_TOPIC]
    topic["notes"].extend([
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": answer_text},
    ])
    topic["notes"] = topic["notes"][-_MAX_NOTES_PER_TOPIC:]
    topic["updated_at"] = stamp
    return validate_topic_memories(current[-_MAX_TOPICS:])


def select_topic_memories(
    memories: list[dict],
    user_message: str,
    *,
    limit: int = 2,
) -> list[dict]:
    """Select the most relevant compact topic memories for a current turn."""
    current = validate_topic_memories(memories)
    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("user_message must be a non-empty string")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        raise ValueError("limit must be a non-negative integer")
    if not current or limit == 0:
        return []

    signals = analyze_dialogue_signals(user_message)
    if signals["topic_change"]:
        return []
    if signals["contextual_reference"]:
        return [
            {**topic, "relevance_score": 1.0}
            for topic in reversed(current[-limit:])
        ]

    query_terms = _history_terms(user_message)
    if not query_terms:
        return []
    ranked = []
    for index, topic in enumerate(current):
        overlap = query_terms.intersection(topic["terms"])
        if not overlap:
            continue
        score = len(overlap) / sqrt(
            max(1, len(query_terms)) * max(1, len(topic["terms"]))
        )
        if score >= 0.12:
            ranked.append((score, index, topic))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [
        {**topic, "relevance_score": round(score, 4)}
        for score, _index, topic in ranked[:limit]
    ]


def render_topic_memory(topic: dict) -> str:
    """Render an attributable compact digest, newest evidence first."""
    checked = validate_topic_memories([{
        key: value for key, value in topic.items() if key != "relevance_score"
    }])[0]
    labels = {"user": "ユーザー", "assistant": "ORIGIN"}
    lines = [
        f"【{checked['title']}】",
        *(
            f"- {labels[note['role']]}: {note['content']}"
            for note in reversed(checked["notes"])
        ),
    ]
    return "\n".join(lines)
