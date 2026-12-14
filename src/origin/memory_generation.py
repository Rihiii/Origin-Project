"""Memory-augmented generation helpers for ORIGIN's small language model.

Retrieved memories are packed into the model's fixed token context before the
query suffix. This is retrieval conditioning, not guaranteed semantic reasoning.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

from .generation import compare_generation_to_references
from .memory import MemoryStore
from .tokenizer import TokenizerProtocol


def _is_finite_real(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError):
        return False


def _validate_generation_args(
    query, memory_store, tokenizer, model, memory_limit, max_new_tokens,
    temperature, top_k, seed, repetition_penalty, repetition_window,
):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if not isinstance(memory_store, MemoryStore):
        raise TypeError("memory_store must be a MemoryStore")
    if tokenizer.vocabulary_size != model.vocabulary_size:
        raise ValueError("tokenizer vocabulary size must match the model")
    if not isinstance(memory_limit, int) or isinstance(memory_limit, bool) or memory_limit < 0:
        raise ValueError("memory_limit must be a non-negative integer")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if top_k is not None and (
        not isinstance(top_k, int) or isinstance(top_k, bool)
        or top_k <= 0 or top_k > model.vocabulary_size
    ):
        raise ValueError("top_k must be between 1 and vocabulary_size")
    if not _is_finite_real(temperature) or temperature < 0:
        raise ValueError("temperature must be a finite non-negative number")
    if not _is_finite_real(repetition_penalty) or repetition_penalty < 1.0:
        raise ValueError("repetition_penalty must be a finite number >= 1")
    if (not isinstance(repetition_window, int)
            or isinstance(repetition_window, bool) or repetition_window < 0):
        raise ValueError("repetition_window must be a non-negative integer")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ValueError("seed must be an integer or None")


def generate_memory_augmented_response(
    model,
    tokenizer: TokenizerProtocol,
    memory_store: MemoryStore,
    query: str,
    *,
    memory_limit: int = 3,
    max_new_tokens: int = 40,
    temperature: float = 0.8,
    top_k: int | None = None,
    seed: int | None = None,
    max_query_tokens: int | None = None,
    repetition_penalty: float = 1.0,
    repetition_window: int = 0,
) -> dict:
    """Retrieve related memories, pack them with the query, and generate a reply.

    Query tokens are kept at the end of the context. Remaining context capacity
    is filled with the tail of retrieved memory tokens. The generated text is
    returned separately from the query.
    """
    _validate_generation_args(
        query, memory_store, tokenizer, model, memory_limit,
        max_new_tokens, temperature, top_k, seed,
        repetition_penalty, repetition_window,
    )
    if max_query_tokens is not None and (
        not isinstance(max_query_tokens, int) or isinstance(max_query_tokens, bool)
        or max_query_tokens <= 0
    ):
        raise ValueError("max_query_tokens must be a positive integer or None")

    memories = memory_store.search(query, limit=memory_limit) if memory_limit else []
    query_ids = tokenizer.encode(query.strip())
    if not query_ids:
        raise ValueError("query must encode to at least one token")

    query_capacity = min(
        len(query_ids), model.context_size,
        max_query_tokens if max_query_tokens is not None else max(1, model.context_size // 2),
    )
    kept_query = query_ids[-query_capacity:]
    memory_capacity = model.context_size - len(kept_query)

    memory_text = "\n".join(item["content"] for item in memories)
    memory_ids = tokenizer.encode(memory_text) if memory_text else []
    kept_memory = memory_ids[-memory_capacity:] if memory_capacity else []
    context_ids = (kept_memory + kept_query)[-model.context_size:]
    # The language model API requires a fixed-size context; left-pad with UNK ID 0.
    context_ids = ([0] * (model.context_size - len(context_ids))) + context_ids
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    byte_pieces = getattr(tokenizer, "generation_byte_pieces", None)
    generated_ids = model.generate(
        context_ids, length=max_new_tokens, temperature=temperature,
        seed=seed, top_k=top_k, eos_token_id=eos_token_id,
        utf8_token_bytes=byte_pieces,
        utf8_final=byte_pieces is not None,
        repetition_penalty=repetition_penalty,
        repetition_window=repetition_window,
    )
    if eos_token_id is not None and eos_token_id in generated_ids:
        generated_ids = generated_ids[:generated_ids.index(eos_token_id)]
    return {
        "answer": tokenizer.decode(generated_ids),
        "query": query,
        "retrieved_memories": memories,
        "context_token_count": len(context_ids),
        "context_capacity": model.context_size,
        "memory_tokens_used": len(kept_memory),
        "query_tokens_used": len(kept_query),
        "memory_was_truncated": len(memory_ids) > len(kept_memory),
        "query_was_truncated": len(query_ids) > len(kept_query),
    }


def compare_memory_augmented_generation(
    model,
    tokenizer: TokenizerProtocol,
    memory_store: MemoryStore,
    query: str,
    *,
    reference_texts: list[str] | tuple[str, ...] | None = None,
    **generation_options,
) -> dict:
    """Generate with and without retrieval using the same sampling seed.

    Optional n-gram scores are surface-overlap diagnostics only; they do not
    establish semantic correctness or prove that a memory was understood.
    """
    with_memory = generate_memory_augmented_response(
        model, tokenizer, memory_store, query, **generation_options
    )
    without_memory = generate_memory_augmented_response(
        model, tokenizer, memory_store, query, memory_limit=0,
        **{key: value for key, value in generation_options.items() if key != "memory_limit"},
    )
    result = {
        "with_memory": with_memory,
        "without_memory": without_memory,
        "same_seed": generation_options.get("seed") is not None,
    }
    if reference_texts is not None:
        result["reference_comparison"] = {
            "with_memory": compare_generation_to_references(
                with_memory["answer"], reference_texts
            ),
            "without_memory": compare_generation_to_references(
                without_memory["answer"], reference_texts
            ),
        }
    return result
