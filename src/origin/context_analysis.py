"""Measure how much of the latest user prompt survives a model context window."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

from .dialogue_data import ROLE_PREFIX, validate_dialogues


def _percentile(values: list[int], percentile: float) -> int:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int((len(ordered) - 1) * percentile + 0.999999)))
    return ordered[index]


def analyze_dialogue_context_coverage(
    tokenizer,
    dialogues: Iterable[Mapping],
    context_size: int,
) -> dict:
    """Report latest-user-prompt truncation for a fixed context window.

    This is a dataset diagnostic. It does not change model weights or imply that
    the model understands all tokens that fit inside its context.
    """
    if not isinstance(context_size, int) or isinstance(context_size, bool) or context_size <= 0:
        raise ValueError("context_size must be a positive integer")
    records = validate_dialogues(dialogues)
    prompt_lengths: list[int] = []
    covered_tokens = 0
    total_prompt_tokens = 0
    fully_visible = 0
    assistant_turns = 0

    for dialogue in records:
        history: list[int] = []
        latest_user_span: tuple[int, int] | None = None
        for message in dialogue["messages"]:
            role = message["role"]
            prefix_ids = tokenizer.encode(ROLE_PREFIX[role])
            history.extend(prefix_ids)
            content_ids = tokenizer.encode(
                message["content"] + ("\\n" if role != "assistant" else "")
            )
            if role == "user":
                start = len(history)
                history.extend(content_ids)
                latest_user_span = (start, len(history))
            elif role == "assistant":
                if latest_user_span is not None:
                    start, end = latest_user_span
                    prompt_length = end - start
                    window_start = max(0, len(history) - context_size)
                    visible = max(0, end - max(start, window_start))
                    prompt_lengths.append(prompt_length)
                    total_prompt_tokens += prompt_length
                    covered_tokens += visible
                    fully_visible += visible == prompt_length
                    assistant_turns += 1
                history.extend(content_ids)
                eos_id = getattr(tokenizer, "eos_token_id", None)
                if eos_id is not None:
                    history.append(eos_id)
                latest_user_span = None
            else:
                history.extend(content_ids)

    if not prompt_lengths:
        raise ValueError("dialogues contain no assistant turns with a preceding user prompt")

    return {
        "context_size": context_size,
        "assistant_turns": assistant_turns,
        "latest_user_prompt_tokens": {
            "mean": sum(prompt_lengths) / len(prompt_lengths),
            "p50": _percentile(prompt_lengths, 0.50),
            "p90": _percentile(prompt_lengths, 0.90),
            "p95": _percentile(prompt_lengths, 0.95),
            "max": max(prompt_lengths),
        },
        "latest_user_prompt_coverage": {
            "visible_tokens": covered_tokens,
            "total_tokens": total_prompt_tokens,
            "token_weighted_rate": covered_tokens / total_prompt_tokens if total_prompt_tokens else 1.0,
            "fully_visible_turns": fully_visible,
            "fully_visible_rate": fully_visible / assistant_turns,
            "truncated_turns": assistant_turns - fully_visible,
        },
        "interpretation": (
            "Coverage measures whether the latest user message remains inside the "
            "model input window after earlier conversation history. It does not "
            "measure comprehension or answer quality."
        ),
    }


def analyze_dialogue_context_coverage_streaming(
    tokenizer,
    dialogues: Iterable[Mapping],
    context_size: int,
) -> dict:
    """Compute the same context-coverage report without retaining all dialogues.

    Prompt lengths used for exact percentiles are stored in a temporary SQLite
    table with a bounded page cache, not in a corpus-sized Python list.
    """
    import sqlite3
    import tempfile
    from contextlib import closing
    from pathlib import Path

    if not isinstance(context_size, int) or isinstance(context_size, bool) or context_size <= 0:
        raise ValueError("context_size must be a positive integer")

    covered_tokens = 0
    total_prompt_tokens = 0
    fully_visible = 0
    assistant_turns = 0

    with tempfile.TemporaryDirectory(prefix="origin-context-coverage-") as directory:
        with closing(sqlite3.connect(Path(directory) / "prompt_lengths.sqlite3")) as database:
            database.execute("PRAGMA journal_mode = OFF")
            database.execute("PRAGMA synchronous = OFF")
            database.execute("PRAGMA temp_store = FILE")
            database.execute("PRAGMA cache_size = -2048")
            database.execute(
                "CREATE TABLE prompt_lengths (tokens INTEGER NOT NULL)"
            )

            for raw_dialogue in dialogues:
                dialogue = validate_dialogues([raw_dialogue])[0]
                history: list[int] = []
                latest_user_span: tuple[int, int] | None = None
                for message in dialogue["messages"]:
                    role = message["role"]
                    history.extend(tokenizer.encode(ROLE_PREFIX[role]))
                    content_ids = tokenizer.encode(
                        message["content"] + ("\\n" if role != "assistant" else "")
                    )
                    if role == "user":
                        start = len(history)
                        history.extend(content_ids)
                        latest_user_span = (start, len(history))
                    elif role == "assistant":
                        if latest_user_span is not None:
                            start, end = latest_user_span
                            prompt_length = end - start
                            window_start = max(0, len(history) - context_size)
                            visible = max(0, end - max(start, window_start))
                            database.execute(
                                "INSERT INTO prompt_lengths(tokens) VALUES (?)",
                                (prompt_length,),
                            )
                            total_prompt_tokens += prompt_length
                            covered_tokens += visible
                            fully_visible += int(visible == prompt_length)
                            assistant_turns += 1
                        history.extend(content_ids)
                        eos_id = getattr(tokenizer, "eos_token_id", None)
                        if eos_id is not None:
                            history.append(eos_id)
                        latest_user_span = None
                    else:
                        history.extend(content_ids)

            if assistant_turns == 0:
                raise ValueError(
                    "dialogues contain no assistant turns with a preceding user prompt"
                )
            total_length = database.execute(
                "SELECT COALESCE(SUM(tokens), 0) FROM prompt_lengths"
            ).fetchone()[0]
            maximum = database.execute(
                "SELECT MAX(tokens) FROM prompt_lengths"
            ).fetchone()[0]

            def percentile(value: float) -> int:
                index = max(
                    0,
                    min(
                        assistant_turns - 1,
                        int((assistant_turns - 1) * value + 0.999999),
                    ),
                )
                result = database.execute(
                    "SELECT tokens FROM prompt_lengths ORDER BY tokens "
                    "LIMIT 1 OFFSET ?",
                    (index,),
                ).fetchone()
                return int(result[0])

            p50 = percentile(0.50)
            p90 = percentile(0.90)
            p95 = percentile(0.95)

    return {
        "context_size": context_size,
        "assistant_turns": assistant_turns,
        "latest_user_prompt_tokens": {
            "mean": total_length / assistant_turns,
            "p50": p50,
            "p90": p90,
            "p95": p95,
            "max": int(maximum),
        },
        "latest_user_prompt_coverage": {
            "visible_tokens": covered_tokens,
            "total_tokens": total_prompt_tokens,
            "token_weighted_rate": (
                covered_tokens / total_prompt_tokens if total_prompt_tokens else 1.0
            ),
            "fully_visible_turns": fully_visible,
            "fully_visible_rate": fully_visible / assistant_turns,
            "truncated_turns": assistant_turns - fully_visible,
        },
        "interpretation": (
            "Coverage measures whether the latest user message remains inside the "
            "model input window after earlier conversation history. It does not "
            "measure comprehension or answer quality."
        ),
    }
