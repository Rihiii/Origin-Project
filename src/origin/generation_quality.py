"""Lightweight repetition metrics for generated Japanese text."""
from __future__ import annotations

import re


_PUNCTUATION_AND_SPACE = re.compile(r"[\s、。,.!?！？:：;；・…（）()［］\[\]「」『』]+")
_NON_WORD = re.compile(r"[^0-9A-Za-z_ぁ-んァ-ン一-龥]")


def repeated_phrase_metrics(text: str, *, max_phrase_width: int = 16) -> dict[str, int]:
    """Find the longest exact repeated substring run after removing separators.

    Normalization makes repetitions separated by punctuation easier to detect.
    This is a heuristic signal, not a Japanese fluency score.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if (
        not isinstance(max_phrase_width, int)
        or isinstance(max_phrase_width, bool)
        or max_phrase_width < 1
    ):
        raise ValueError("max_phrase_width must be a positive integer")

    compact = _NON_WORD.sub("", _PUNCTUATION_AND_SPACE.sub("", text))
    best_count = 1
    best_width = 0
    upper = min(max_phrase_width, len(compact) // 2)
    for width in range(1, upper + 1):
        for start in range(0, len(compact) - (2 * width) + 1):
            phrase = compact[start:start + width]
            count = 1
            cursor = start + width
            while compact[cursor:cursor + width] == phrase:
                count += 1
                cursor += width
            if count > best_count or (count == best_count and width > best_width):
                best_count = count
                best_width = width

    return {
        "max_repeated_phrase_count": best_count,
        "max_repeated_phrase_length": best_width,
    }
