"""Persistent application runtime for ORIGIN's reasoning-enabled assistant.

The runtime connects the reasoning Architect to durable conversation history,
verified memories, and verified Architect repair lessons. It deliberately
requires a host-provided task provider: model-generated tests are never trusted.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .architect_lessons import ArchitectLessonStore
from .conversation import ConversationSession
from .memory import MemoryStore
from .reasoning_integration import create_reasoning_origin_assistant


@dataclass(frozen=True)
class OriginRuntime:
    """A ready-to-use assistant and the persistent stores backing it."""

    assistant: Any
    conversation: ConversationSession
    memory_store: MemoryStore
    lesson_store: ArchitectLessonStore
    data_directory: Path


def create_persistent_reasoning_runtime(
    model,
    tokenizer,
    *,
    task_provider: Callable[..., Mapping[str, Any]],
    data_directory: str | Path = "data/origin_runtime",
    session_name: str = "default",
    max_history_turns: int = 8,
    max_memory_entries: int = 1000,
    memory_limit: int = 3,
    max_attempts: int = 3,
    candidate_count: int = 3,
    timeout_seconds: float = 20.0,
    generator=None,
    evaluator=None,
) -> OriginRuntime:
    """Create the production wiring for a persistent reasoning-enabled assistant.

    A separate transcript is maintained for each validated session name.
    Memory and verified repair lessons are shared within the data directory.
    The host must supply trusted task metadata/tests before Architect can run.
    """
    if not isinstance(session_name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session_name):
        raise ValueError("session_name must contain 1-64 letters, digits, '_' or '-'")
    if not callable(task_provider):
        raise TypeError("task_provider must be callable")
    if not isinstance(max_history_turns, int) or isinstance(max_history_turns, bool) or max_history_turns < 1:
        raise ValueError("max_history_turns must be a positive integer")
    if not isinstance(memory_limit, int) or isinstance(memory_limit, bool) or not 0 <= memory_limit <= 20:
        raise ValueError("memory_limit must be between 0 and 20")

    root = Path(data_directory).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    sessions = root / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)

    conversation = ConversationSession(
        model,
        tokenizer,
        history_path=sessions / f"{session_name}.json",
        max_history_turns=max_history_turns,
    )
    memory_store = MemoryStore(root / "memories.json", max_entries=max_memory_entries)
    lesson_store = ArchitectLessonStore(root / "architect_lessons.json")

    options: dict[str, Any] = {
        "task_provider": task_provider,
        "max_attempts": max_attempts,
        "candidate_count": candidate_count,
        "timeout_seconds": timeout_seconds,
        "lesson_store": lesson_store,
        "memory_store": memory_store,
    }
    if generator is not None:
        options["generator"] = generator
    if evaluator is not None:
        options["evaluator"] = evaluator

    assistant = create_reasoning_origin_assistant(
        conversation,
        model,
        tokenizer,
        **options,
    )
    assistant.memory_store = memory_store
    assistant.lesson_store = lesson_store
    assistant.memory_limit = memory_limit
    return OriginRuntime(
        assistant=assistant,
        conversation=conversation,
        memory_store=memory_store,
        lesson_store=lesson_store,
        data_directory=root,
    )
