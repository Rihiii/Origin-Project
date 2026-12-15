"""Validated multi-turn dialogue datasets and assistant-only next-token samples."""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from .tokenizer import EOS_TOKEN, TokenizerProtocol

END_TURN_TEXT = EOS_TOKEN
ROLE_PREFIX = {"system": "### システム:\n", "user": "### ユーザー:\n", "assistant": "### ORIGIN:\n"}
_ALLOWED_ROLES = ("system", "user", "assistant")


def validate_dialogues(dialogues: Iterable[Mapping]) -> list[dict]:
    """Validate conversations: optional system, then alternating user/assistant, ending assistant."""
    normalized = []
    for dialogue_index, dialogue in enumerate(dialogues):
        if not isinstance(dialogue, Mapping):
            raise TypeError(f"dialogue {dialogue_index} must be a mapping")
        messages = dialogue.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"dialogue {dialogue_index} messages must be a non-empty list")
        clean = []
        for message_index, message in enumerate(messages):
            if not isinstance(message, Mapping):
                raise TypeError(f"message {message_index} must be a mapping")
            role, content = message.get("role"), message.get("content")
            if role not in _ALLOWED_ROLES:
                raise ValueError(f"unsupported role at dialogue {dialogue_index}, message {message_index}")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"message content at dialogue {dialogue_index}, message {message_index} must be non-empty")
            clean.append({"role": role, "content": content.strip()})
        start = 1 if clean[0]["role"] == "system" else 0
        if start and len(clean) == 1:
            raise ValueError("system message must be followed by a user message")
        expected = "user"
        for message in clean[start:]:
            if message["role"] != expected:
                raise ValueError("dialogue messages must alternate user and assistant roles")
            expected = "assistant" if expected == "user" else "user"
        if expected != "user":
            raise ValueError("each dialogue must end with an assistant message")
        normalized_record = {"messages": clean}
        group_id = dialogue.get("group_id")
        if group_id is not None:
            if (not isinstance(group_id, str) or not group_id.strip()
                    or len(group_id.strip()) > 256
                    or any(ord(character) < 32 for character in group_id)):
                raise ValueError(
                    f"group_id at dialogue {dialogue_index} must be a non-empty "
                    "string of at most 256 characters without control characters"
                )
            normalized_record["group_id"] = group_id.strip()
        scenario_tags = dialogue.get("scenario_tags")
        if scenario_tags is not None:
            if (
                not isinstance(scenario_tags, list)
                or not 1 <= len(scenario_tags) <= 12
                or any(
                    not isinstance(tag, str)
                    or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", tag)
                    for tag in scenario_tags
                )
                or len(set(scenario_tags)) != len(scenario_tags)
            ):
                raise ValueError(
                    f"scenario_tags at dialogue {dialogue_index} must contain "
                    "1-12 unique lowercase snake_case labels"
                )
            normalized_record["scenario_tags"] = list(scenario_tags)
        normalized.append(normalized_record)
    if not normalized:
        raise ValueError("dialogue dataset must not be empty")
    return normalized


def format_dialogue_prompt(messages: Iterable[Mapping], *, include_final_assistant_prefix: bool = False) -> str:
    """Render validated messages into a role-labelled causal-LM prompt."""
    records = []
    for message in messages:
        role = message["role"]
        if role not in ROLE_PREFIX:
            raise ValueError(f"unsupported role: {role}")
        records.append(ROLE_PREFIX[role] + message["content"].strip() + "\n")
    if include_final_assistant_prefix:
        records.append(ROLE_PREFIX["assistant"])
    return "".join(records)


def iter_dialogue_samples(
    tokenizer: TokenizerProtocol, dialogues: Iterable[Mapping], context_size: int,
    *, end_turn_text: str = END_TURN_TEXT,
):
    """Yield assistant-only next-token samples without building a full sample list."""
    if not isinstance(context_size, int) or isinstance(context_size, bool) or context_size <= 0:
        raise ValueError("context_size must be a positive integer")
    if end_turn_text != EOS_TOKEN:
        raise ValueError("end_turn_text is fixed to the dedicated EOS token")
    add_special_tokens = getattr(tokenizer, "add_special_tokens", None)
    if not callable(add_special_tokens):
        raise TypeError("tokenizer must support add_special_tokens()")
    add_special_tokens([EOS_TOKEN])
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        raise ValueError("tokenizer did not register the EOS token")
    found_dialogue = False
    found_target = False
    for raw_dialogue in dialogues:
        dialogue = validate_dialogues([raw_dialogue])[0]
        found_dialogue = True
        history = []
        for message in dialogue["messages"]:
            history.extend(tokenizer.encode(ROLE_PREFIX[message["role"]]))
            content_ids = tokenizer.encode(message["content"] + ("\n" if message["role"] != "assistant" else ""))
            if message["role"] == "assistant":
                content_ids.append(eos_id)
                for target in content_ids:
                    context = history[-context_size:]
                    if len(context) < context_size:
                        context = [0] * (context_size - len(context)) + context
                    found_target = True
                    yield context, target
                    history.append(target)
            else:
                history.extend(content_ids)
    if not found_dialogue:
        raise ValueError("dialogue dataset must not be empty")
    if not found_target:
        raise ValueError("dialogues contain no assistant targets")


def create_dialogue_samples(
    tokenizer: TokenizerProtocol, dialogues: Iterable[Mapping], context_size: int,
    *, end_turn_text: str = END_TURN_TEXT,
) -> list[tuple[list[int], int]]:
    """Compatibility wrapper returning all generated samples as a list."""
    return list(iter_dialogue_samples(tokenizer, dialogues, context_size, end_turn_text=end_turn_text))

def save_dialogue_dataset(path: str | Path, dialogues: Iterable[Mapping]) -> int:
    """Save validated conversations as UTF-8 JSONL."""
    records = validate_dialogues(dialogues)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(destination)
    return len(records)


def iter_dialogue_dataset(path: str | Path):
    """Yield validated UTF-8 JSONL conversations one at a time."""
    found = False
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on line {line_number}") from error
            validated = validate_dialogues([record])[0]
            found = True
            yield validated
    if not found:
        raise ValueError("dialogue dataset must not be empty")


def load_dialogue_dataset(path: str | Path) -> list[dict]:
    """Compatibility wrapper that loads a UTF-8 JSONL dataset into a list."""
    return list(iter_dialogue_dataset(path))
