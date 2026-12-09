"""Compare tokenizer efficiency on held-out text without training a language model."""
from __future__ import annotations

from collections.abc import Iterable

from .bpe_tokenizer import BPETokenizer
from .byte_bpe_tokenizer import ByteBPETokenizer
from .tokenizer import CharacterTokenizer


def _validate_texts(texts: Iterable[str], name: str) -> list[str]:
    records = list(texts)
    if not records or any(not isinstance(item, str) or not item for item in records):
        raise ValueError(f"{name} must contain at least one non-empty string")
    return records


def _measure(tokenizer, texts: list[str]) -> dict:
    total_characters = 0
    total_bytes = 0
    total_tokens = 0
    unknown_tokens = 0
    exact_round_trips = 0
    for text in texts:
        ids = tokenizer.encode(text)
        total_characters += len(text)
        total_bytes += len(text.encode("utf-8"))
        total_tokens += len(ids)
        unknown_tokens += sum(token_id == 0 for token_id in ids)
        exact_round_trips += tokenizer.decode(ids) == text

    return {
        "documents": len(texts),
        "characters": total_characters,
        "utf8_bytes": total_bytes,
        "tokens": total_tokens,
        "tokens_per_character": total_tokens / total_characters if total_characters else 0.0,
        "bytes_per_token": total_bytes / total_tokens if total_tokens else 0.0,
        "token_reduction_vs_utf8_bytes": (
            1.0 - total_tokens / total_bytes if total_bytes else 0.0
        ),
        "unknown_tokens": unknown_tokens,
        "unknown_token_rate": unknown_tokens / total_tokens if total_tokens else 0.0,
        "exact_round_trip_documents": exact_round_trips,
        "round_trip_rate": exact_round_trips / len(texts),
    }


def analyze_tokenizer_efficiency(
    training_texts: Iterable[str],
    evaluation_texts: Iterable[str],
    *,
    vocab_size: int = 512,
    min_frequency: int = 2,
) -> dict:
    """Fit three tokenizers on training text only and compare held-out efficiency.

    The report measures compression and lossless reconstruction, not language
    understanding or model quality. Byte-level BPE can represent unseen Unicode.
    """
    train = _validate_texts(training_texts, "training_texts")
    evaluation = _validate_texts(evaluation_texts, "evaluation_texts")
    if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size < 257:
        raise ValueError("vocab_size must be an integer of at least 257")
    if not isinstance(min_frequency, int) or isinstance(min_frequency, bool) or min_frequency < 1:
        raise ValueError("min_frequency must be a positive integer")

    unique_characters = {character for text in train for character in text}
    character = CharacterTokenizer(train)
    bpe = BPETokenizer(
        train,
        vocab_size=max(vocab_size, len(unique_characters) + 1),
        min_frequency=min_frequency,
    )
    byte_bpe = ByteBPETokenizer(
        train, vocab_size=vocab_size, min_frequency=min_frequency
    )

    return {
        "fit_split": "training_only",
        "evaluation_split": "held_out_only",
        "tokenizers": {
            "character": {
                "vocabulary_size": character.vocabulary_size,
                "merge_count": 0,
                "evaluation": _measure(character, evaluation),
            },
            "bpe": {
                "vocabulary_size": bpe.vocabulary_size,
                "merge_count": len(bpe.merge_rules),
                "evaluation": _measure(bpe, evaluation),
            },
            "byte_bpe": {
                "vocabulary_size": byte_bpe.vocabulary_size,
                "merge_count": len(byte_bpe.merge_rules),
                "evaluation": _measure(byte_bpe, evaluation),
            },
        },
        "interpretation": [
            "Lower tokens_per_character means fewer model steps for the same text.",
            "Higher bytes_per_token means better UTF-8 compression.",
            "A round_trip_rate below 1.0 means some evaluation text cannot be reconstructed exactly.",
            "These tokenizer metrics do not measure factuality, semantics, fluency, or answer quality.",
        ],
    }
