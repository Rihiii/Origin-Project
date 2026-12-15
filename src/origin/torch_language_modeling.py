"""Sampling utilities for autoregressive language-model pretraining."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

from .tokenizer import EOS_TOKEN


def iter_next_token_samples(
    tokenizer: Any,
    documents: Iterable[str],
    context_size: int,
    *,
    stride: int = 64,
) -> Iterator[tuple[list[int], int]]:
    """Yield sparse next-token samples from every text token, bounded by context.

    Sparse stride reduces CPU training cost. Samples never cross document
    boundaries, and each document receives an explicit EOS target.
    """
    if not isinstance(context_size, int) or isinstance(context_size, bool) or context_size <= 0:
        raise ValueError("context_size must be a positive integer")
    if not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0:
        raise ValueError("stride must be a positive integer")
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if not isinstance(eos_id, int) or isinstance(eos_id, bool):
        raise ValueError("tokenizer must register the dedicated EOS token")

    found_document = False
    found_target = False
    for document in documents:
        if not isinstance(document, str) or not document.strip():
            continue
        found_document = True
        token_ids = tokenizer.encode(document.strip()) + [eos_id]
        for target_index in range(1, len(token_ids), stride):
            prefix = token_ids[max(0, target_index - context_size):target_index]
            context = [0] * (context_size - len(prefix)) + prefix
            found_target = True
            yield context, token_ids[target_index]
    if not found_document:
        raise ValueError("pretraining corpus must contain at least one non-empty document")
    if not found_target:
        raise ValueError("pretraining corpus did not produce any next-token samples")
