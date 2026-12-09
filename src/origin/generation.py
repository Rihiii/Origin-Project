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
    top_k: int | None = None,
    seed: int | None = None,
    stop_on_eos: bool = True,
    repetition_penalty: float = 1.0,
    repetition_window: int = 0,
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
    if not isinstance(stop_on_eos, bool):
        raise ValueError("stop_on_eos must be a boolean")
    eos_id = getattr(tokenizer, "eos_token_id", None) if stop_on_eos else None
    byte_pieces = getattr(tokenizer, "generation_byte_pieces", None)
    generated = model.generate(
        context, length=max_new_tokens, temperature=temperature, seed=seed,
        top_k=top_k, eos_token_id=eos_id,
        repetition_penalty=repetition_penalty,
        repetition_window=repetition_window,
        utf8_token_bytes=byte_pieces,
    )
    if eos_id is not None and eos_id in generated:
        generated = generated[:generated.index(eos_id)]
    return prompt + tokenizer.decode(generated)


def evaluate_generation(text: str) -> dict[str, float | int]:
    """生成文の反復・置換文字を診断する（意味や事実の正しさは評価しない）。

    distinct_n は異なるn-gramの割合、repetition_rate_n はその補数。
    U+FFFDはUTF-8等のデコード時に置換が発生した可能性を示す。
    """
    from collections import Counter

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    characters = list(text)
    count = len(characters)
    unique = len(set(characters))
    replacement_count = text.count("\uFFFD")
    metrics: dict[str, float | int] = {
        "characters": count,
        "unique_characters": unique,
        "distinct_1": unique / count if count else 0.0,
        "repetition_rate": 1.0 - unique / count if count else 0.0,
        "replacement_characters": replacement_count,
        "replacement_rate": replacement_count / count if count else 0.0,
    }

    for n in (2, 3):
        grams = [tuple(characters[index:index + n])
                 for index in range(max(0, count - n + 1))]
        total = len(grams)
        distinct = len(set(grams))
        metrics[f"distinct_{n}"] = distinct / total if total else 0.0
        metrics[f"repetition_rate_{n}"] = 1.0 - distinct / total if total else 0.0
        repeated = sum(amount - 1 for amount in Counter(grams).values() if amount > 1)
        metrics[f"repeated_{n}gram_count"] = repeated

    longest_run = 0
    current_run = 0
    previous = None
    for character in characters:
        current_run = current_run + 1 if character == previous else 1
        longest_run = max(longest_run, current_run)
        previous = character
    metrics["longest_repeated_character_run"] = longest_run
    return metrics


def compare_generation_to_references(
    generated_text: str,
    reference_texts: list[str] | tuple[str, ...],
    ngram_orders: tuple[int, ...] = (1, 2, 3),
) -> dict[str, float | int | dict[str, float]]:
    """生成文と参照文をn-gramの重なりで比較する軽量な指標を返す。

    各nについて、参照文側の出現回数の最大値を上限としてprecision/recallを計算。
    意味の同一性、文法、事実の正しさを判定する指標ではない。
    """
    from collections import Counter

    if not isinstance(generated_text, str):
        raise TypeError("generated_text must be a string")
    if not isinstance(reference_texts, (list, tuple)) or not reference_texts:
        raise ValueError("reference_texts must be a non-empty list or tuple")
    if any(not isinstance(item, str) or not item for item in reference_texts):
        raise ValueError("reference texts must be non-empty strings")
    if not isinstance(ngram_orders, tuple) or not ngram_orders:
        raise ValueError("ngram_orders must be a non-empty tuple")
    if any(not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in ngram_orders):
        raise ValueError("ngram orders must be positive integers")
    if len(set(ngram_orders)) != len(ngram_orders):
        raise ValueError("ngram_orders must not contain duplicates")

    def counts(text: str, n: int):
        units = list(text)
        return Counter(tuple(units[i:i + n]) for i in range(max(0, len(units) - n + 1)))

    scores: dict[str, float] = {}
    distinct: dict[str, float] = {}
    repetition: dict[str, float] = {}
    for n in ngram_orders:
        generated_counts = counts(generated_text, n)
        reference_counts = [counts(reference, n) for reference in reference_texts]
        reference_max = Counter()
        for ref_counts in reference_counts:
            for gram, amount in ref_counts.items():
                reference_max[gram] = max(reference_max[gram], amount)

        generated_total = sum(generated_counts.values())
        reference_total = sum(reference_max.values())
        matched = sum(min(amount, reference_max[gram])
                      for gram, amount in generated_counts.items())
        precision = matched / generated_total if generated_total else 0.0
        recall = matched / reference_total if reference_total else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        key = str(n)
        scores[key] = f1
        distinct[key] = (len(generated_counts) / generated_total
                         if generated_total else 0.0)
        repetition[key] = (1.0 - distinct[key] if generated_total else 0.0)

    return {
        "characters": len(generated_text),
        "reference_count": len(reference_texts),
        "ngram_f1": scores,
        "distinct_n": distinct,
        "repetition_rate_n": repetition,
    }
