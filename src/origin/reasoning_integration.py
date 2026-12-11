"""Turnkey wiring for ORIGIN conversation + evidence-checked reasoning Architect.

This factory makes the reasoning-based Architect the active programming handler
while preserving OriginAssistant's shared conversation history and routing.
It does not change model weights; reasoning quality depends on the loaded model,
trusted task metadata, and evaluator.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .architect_reasoning import create_reasoning_architect_handler
from .generation import generate_text
from .origin_assistant import OriginAssistant


def create_reasoning_origin_assistant(
    conversation,
    model,
    tokenizer,
    *,
    task_provider: Callable[..., Mapping[str, Any]],
    max_new_tokens: int = 2048,
    temperature: float = 0.2,
    top_k: int | None = 1,
    seed: int | None = 42,
    max_attempts: int = 3,
    candidate_count: int = 3,
    minimum_score: float = 1.0,
    timeout_seconds: float = 20.0,
    generator: Callable[..., str] = generate_text,
    evaluator: Callable[..., Mapping[str, Any]] | None = None,
    lesson_store: Any = None,
    memory_store: Any = None,
    memory_limit: int = 3,
) -> OriginAssistant:
    """Build an OriginAssistant whose programming route uses ReasoningEngine.

    Conversation and programming requests share the supplied ConversationSession.
    Architect candidates are compared using host-provided tests; the model cannot
    supply or replace those tests. The attempt/candidate budgets are bounded.
    """
    architect = create_reasoning_architect_handler(
        model,
        tokenizer,
        task_provider=task_provider,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        max_attempts=max_attempts,
        candidate_count=candidate_count,
        minimum_score=minimum_score,
        timeout_seconds=timeout_seconds,
        generator=generator,
        evaluator=evaluator,
        lesson_store=lesson_store,
        memory_store=memory_store,
    )
    return OriginAssistant(
        conversation,
        architect_handler=architect,
        memory_store=memory_store,
        memory_limit=memory_limit,
    )
