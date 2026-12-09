"""Tokenizer-aware text generation helpers and lightweight diagnostics."""
from __future__ import annotations

import math

from .tokenizer import TokenizerProtocol


def generate_text(
    model,
    tokenizer: TokenizerProtocol,
    prompt: str,
    max_new_tokens: int = 40,
    temperature: float = 0.8,
    top_k: int | None = 20,
    seed: int | None = None,
) -> str:
    """文字列promptの続き最大max_new_tokens個を生成し、promptと結合して返す。

    短いpromptは左側をUNK IDで埋め、長いpromptは末尾context_sizeトークンを使う。
    BPEの場合、max_new_tokensは文字数ではなくサブワードトークン数。
    """
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt must be a non-empty string")
    if tokenizer.vocabulary_size != model.vocabulary_size:
        raise ValueError("tokenizer vocabulary size must match the model")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if (not isinstance(temperature, (int, float)) or isinstance(temperature, bool)
            or not math.isfinite(temperature) or temperature < 0):
        raise ValueError("temperature must be a finite non-negative number")
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("prompt must encode to at least one token")
    context = ([0] * max(0, model.context_size - len(prompt_ids)) + prompt_ids)[-model.context_size:]
    generated = model.generate(
        context, length=max_new_tokens, temperature=temperature, seed=seed, top_k=top_k
    )
    return prompt + tokenizer.decode(generated)


def evaluate_generation(text: str) -> dict[str, float | int]:
    """生成品質の簡易診断値を返す（意味・事実の正しさは評価しない）。"""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    tokens = list(text)
    count = len(tokens)
    unique = len(set(tokens))
    return {
        "characters": count,
        "unique_characters": unique,
        "distinct_1": unique / count if count else 0.0,
        "repetition_rate": 1.0 - unique / count if count else 0.0,
    }
