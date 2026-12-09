"""Rule-based quality checks for text documents before model training."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable


def filter_training_documents(
    documents: Iterable[str],
    min_characters: int = 8,
    min_distinct_ratio: float = 0.08,
    max_repetition_rate: float = 0.80,
    deduplicate: bool = True,
) -> dict:
    """Clean and screen documents; return accepted/rejected rows and summary.

    These transparent heuristics detect only obvious data issues. They do not
    determine whether a document is factual, safe, or semantically useful.
    """
    if not isinstance(min_characters, int) or isinstance(min_characters, bool) or min_characters < 1:
        raise ValueError("min_characters must be a positive integer")
    for name, value in (("min_distinct_ratio", min_distinct_ratio),
                        ("max_repetition_rate", max_repetition_rate)):
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not 0.0 <= value <= 1.0):
            raise ValueError(f"{name} must be between 0 and 1")
    if not isinstance(deduplicate, bool):
        raise TypeError("deduplicate must be a boolean")

    accepted: list[str] = []
    rejected: list[dict] = []
    seen: set[str] = set()
    total = 0

    for original in documents:
        total += 1
        if not isinstance(original, str):
            raise TypeError("documents must contain only strings")
        normalized = original.replace("\r\n", "\n").replace("\r", "\n")
        normalized = "".join(
            char for char in normalized
            if char in "\n\t" or ord(char) >= 32
        )
        normalized = "\n".join(line.strip() for line in normalized.split("\n")).strip()
        compact = "".join(normalized.split())
        counts = Counter(compact)
        char_count = len(compact)
        distinct_ratio = len(counts) / char_count if char_count else 0.0
        repetition_rate = (
            1.0 - distinct_ratio if char_count else 1.0
        )
        metrics = {
            "characters": char_count,
            "unique_characters": len(counts),
            "distinct_ratio": distinct_ratio,
            "repetition_rate": repetition_rate,
        }
        reasons: list[str] = []
        if char_count < min_characters:
            reasons.append("too_short")
        if char_count and distinct_ratio < min_distinct_ratio:
            reasons.append("low_character_diversity")
        if char_count and repetition_rate > max_repetition_rate:
            reasons.append("excessive_repetition")
        key = normalized.casefold()
        if deduplicate and key in seen:
            reasons.append("duplicate")
        if key:
            seen.add(key)

        if reasons:
            rejected.append({"text": normalized, "reasons": reasons, "metrics": metrics})
        else:
            accepted.append(normalized)

    return {
        "accepted": accepted,
        "rejected": rejected,
        "summary": {
            "total": total,
            "accepted": len(accepted),
            "rejected": len(rejected),
        },
    }
