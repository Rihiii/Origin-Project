"""Instruction/response dataset utilities for ORIGIN supervised fine-tuning."""
from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Iterable, Mapping

from .tokenizer import TokenizerProtocol


def validate_instruction_examples(examples: Iterable[Mapping]) -> list[dict[str, str]]:
    """Validate and normalize records with 'instruction' and 'response' strings."""
    normalized = []
    for index, item in enumerate(examples):
        if not isinstance(item, Mapping):
            raise TypeError(f"example {index} must be a mapping")
        instruction = item.get("instruction")
        response = item.get("response")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"example {index} instruction must be a non-empty string")
        if not isinstance(response, str) or not response.strip():
            raise ValueError(f"example {index} response must be a non-empty string")
        normalized.append({
            "instruction": instruction.strip(),
            "response": response.strip(),
        })
    if not normalized:
        raise ValueError("instruction dataset must not be empty")
    return normalized


def format_instruction_prompt(instruction: str) -> str:
    """Format a user instruction into ORIGIN's training/inference prompt."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")
    return f"### 指示:\n{instruction.strip()}\n### 回答:\n"


def create_instruction_samples(
    tokenizer: TokenizerProtocol,
    examples: Iterable[Mapping],
    context_size: int,
) -> list[tuple[list[int], int]]:
    """Create next-token samples for response tokens only (prompt loss is masked).

    Every context has exactly context_size IDs. Short histories are left-padded
    with token ID 0; long histories retain their most recent tokens.
    """
    if not callable(getattr(tokenizer, "encode", None)):
        raise TypeError("tokenizer must provide encode(text)")
    if not isinstance(context_size, int) or isinstance(context_size, bool):
        raise TypeError("context_size must be an integer")
    if context_size <= 0:
        raise ValueError("context_size must be positive")

    records = validate_instruction_examples(examples)
    samples: list[tuple[list[int], int]] = []
    for record in records:
        prompt_ids = tokenizer.encode(format_instruction_prompt(record["instruction"]))
        response_ids = tokenizer.encode(record["response"])
        if not response_ids:
            raise ValueError("response must encode to at least one token")
        history = list(prompt_ids)
        for target in response_ids:
            context = history[-context_size:]
            if len(context) < context_size:
                context = [0] * (context_size - len(context)) + context
            samples.append((context, target))
            history.append(target)
    return samples


def save_instruction_dataset(path: str | Path, examples: Iterable[Mapping]) -> int:
    """Write validated instruction records as UTF-8 JSON Lines."""
    records = validate_instruction_examples(examples)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(destination)
    return len(records)


def load_instruction_dataset(path: str | Path) -> list[dict[str, str]]:
    """Load and validate a UTF-8 JSON Lines instruction dataset."""
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on line {line_number}") from error
            records.append(value)
    return validate_instruction_examples(records)
