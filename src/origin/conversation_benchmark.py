"""Multi-turn benchmark for conversational ORIGIN checkpoints.

Automatic metrics describe execution and repetition only. Semantic quality, Japanese
naturalness, factuality, relevance and tone require human review.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from statistics import mean
from time import perf_counter
from typing import Any

from .dialogue_data import validate_dialogues
from .torch_conversation import TorchConversationSession


def benchmark_conversations(
    model,
    tokenizer,
    dialogues: Iterable[Mapping],
    *,
    max_new_tokens: int = 96,
    temperature: float = 0.7,
    top_k: int | None = 40,
    seed: int = 42,
    max_history_turns: int = 100,
    max_dialogues: int | None = None,
    system_prompt: str | None = None,
    generator: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Run complete multi-turn conversations and prepare a human-review report."""
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if not isinstance(max_history_turns, int) or isinstance(max_history_turns, bool) or max_history_turns <= 0:
        raise ValueError("max_history_turns must be a positive integer")
    if max_dialogues is not None and (
        not isinstance(max_dialogues, int) or isinstance(max_dialogues, bool)
        or max_dialogues <= 0
    ):
        raise ValueError("max_dialogues must be a positive integer or None")

    records = validate_dialogues(dialogues)
    if max_dialogues is not None:
        records = records[:max_dialogues]
    if not records:
        raise ValueError("at least one dialogue is required")

    conversations = []
    answers = []
    response_lengths = []
    prompt_tokens = []
    generation_times = []
    dropped_history_turns = 0
    retrieved_history_turns = 0
    failed_turns = 0
    total_turns = 0

    for dialogue_index, dialogue in enumerate(records):
        messages = dialogue["messages"]
        system_messages = [item for item in messages if item["role"] == "system"]
        if len(system_messages) > 1 or (system_messages and messages[0]["role"] != "system"):
            raise ValueError("a benchmark dialogue may contain one leading system message")
        session_options = {"max_history_turns": max_history_turns}
        if system_prompt is not None:
            session_options["system_prompt"] = system_prompt
        if generator is not None:
            session_options["generator"] = generator
        session = TorchConversationSession(model, tokenizer, **session_options)

        dialogue_turns = []
        start_index = 1 if system_messages else 0
        user_messages = messages[start_index:]
        for turn_index in range(0, len(user_messages), 2):
            user_message = user_messages[turn_index]["content"]
            reference = user_messages[turn_index + 1]["content"]
            started = perf_counter()
            try:
                result = session.reply(
                    user_message,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    seed=seed + dialogue_index * 1009 + turn_index // 2,
                )
            except Exception as error:
                failed_turns += 1
                dialogue_turns.append({
                    "user": user_message,
                    "reference": reference,
                    "generated": "",
                    "error": type(error).__name__ + ": " + str(error),
                    "review": {
                        "intent_fulfilled": None,
                        "context_continuity": None,
                        "natural_japanese": None,
                        "non_repetitive": None,
                        "tone_fit": None,
                        "factuality": None,
                        "notes": "",
                    },
                })
                break
            elapsed = perf_counter() - started
            answer = result["answer"]
            answers.append(answer)
            response_lengths.append(len(answer))
            prompt_tokens.append(result["prompt_tokens"])
            generation_times.append(elapsed)
            dropped_history_turns += result["dropped_history_turns"]
            retrieved_history_turns += result["history_turns_retrieved"]
            total_turns += 1
            dialogue_turns.append({
                "user": user_message,
                "reference": reference,
                "generated": answer,
                "generation_seconds": round(elapsed, 6),
                "prompt_tokens": result["prompt_tokens"],
                "context_capacity": result["context_capacity"],
                "history_turns_in_prompt": result["history_turns_in_prompt"],
                "history_turns_retrieved": result["history_turns_retrieved"],
                "max_history_turns": result["max_history_turns"],
                "dropped_history_turns": result["dropped_history_turns"],
                "retrieved_memories": [
                    item["content"] for item in result["retrieved_memories"]
                ],
                "review": {
                    "intent_fulfilled": None,
                    "context_continuity": None,
                    "natural_japanese": None,
                    "non_repetitive": None,
                    "tone_fit": None,
                    "factuality": None,
                    "notes": "",
                },
            })
        conversations.append({
            "group_id": dialogue.get("group_id"),
            "turns": dialogue_turns,
            "status": "completed" if len(dialogue_turns) == len(user_messages) // 2 else "partial",
        })

    unique_answers = len(set(answers))
    repeated_answers = len(answers) - unique_answers
    return {
        "format": "origin-multi-turn-conversation-benchmark",
        "version": 1,
        "scope": "multi_turn_generated_conversation_with_human_review",
        "summary": {
            "dialogues_requested": len(records),
            "dialogues_completed": sum(item["status"] == "completed" for item in conversations),
            "dialogues_partial": sum(item["status"] == "partial" for item in conversations),
            "generated_turns": total_turns,
            "failed_turns": failed_turns,
            "average_response_characters": mean(response_lengths) if response_lengths else 0.0,
            "unique_response_ratio": unique_answers / len(answers) if answers else 0.0,
            "exact_repeated_responses": repeated_answers,
            "average_generation_seconds": mean(generation_times) if generation_times else 0.0,
            "average_prompt_tokens": mean(prompt_tokens) if prompt_tokens else 0.0,
            "max_prompt_tokens": max(prompt_tokens, default=0),
            "context_capacity": model.context_size,
            "dropped_history_turns": dropped_history_turns,
            "retrieved_history_turns": retrieved_history_turns,
            "max_history_turns": max_history_turns,
        },
        "human_review_guide": {
            "rating_scale": "1=poor, 2=weak, 3=acceptable, 4=good, 5=excellent",
            "fields": [
                "intent_fulfilled", "context_continuity", "natural_japanese",
                "non_repetitive", "tone_fit", "factuality",
            ],
            "instructions": (
                "Compare generated answers with the user's intent and conversation context. "
                "A reference answer is an example, not the only valid wording. "
                "Fill each review field with a 1-5 rating and add notes where useful."
            ),
        },
        "limitations": [
            "Response length and duplicate rate are diagnostics, not naturalness scores.",
            "A low exact-duplicate rate does not prove semantic diversity or relevance.",
            "Teacher reference answers are guidance, not exact-match targets.",
            "No automatic factuality, empathy, instruction-following or Japanese grammar score is claimed.",
            "Human review is required before accepting a checkpoint as a natural-conversation model.",
        ],
        "conversations": conversations,
    }
