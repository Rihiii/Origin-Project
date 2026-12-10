"""Deterministic request routing between ORIGIN conversation and Architect.

This module only classifies intent. It does not execute generated code or claim
that a language model has understood a request.
"""
from __future__ import annotations

import re
from typing import Any


_LANGUAGE_PATTERNS = (
    ("python", r"(?<![a-z0-9_])python(?![a-z0-9_])|\.py\b"),
    ("java", r"(?<![a-z0-9_])java(?![a-z0-9_])|\.java\b"),
    ("csharp", r"(?<![a-z0-9_])c\s*#|csharp|\.cs\b"),
    ("cpp", r"c\+\+|(?<![a-z0-9_])cpp(?![a-z0-9_])|\.cpp\b|\.hpp\b"),
)
_ACTION_PATTERNS = (
    r"コード", r"プログラム", r"実装", r"修正", r"デバッグ", r"バグ",
    r"コンパイル", r"ビルド", r"テストを?実行", r"リファクタ",
    r"書いて", r"作って", r"生成して", r"直して", r"レビューして",
    r"implement", r"write\s+(?:a\s+)?(?:program|function|class|code)",
    r"debug", r"fix\s+(?:this|the|my)?\s*(?:code|bug|program)",
    r"compile", r"run\s+(?:the\s+)?tests?", r"refactor", r"code review",
)
_PROGRAMMING_NOUNS = (
    r"コード", r"プログラム", r"関数", r"クラス", r"ソース", r"algorithm",
    r"function", r"class", r"source code", r"program", r"compiler",
)


def route_request(message: str) -> dict[str, Any]:
    """Classify a user message as conversation or Architect programming work.

    Language is inferred only from explicit language names or file extensions.
    Explanatory questions such as 'What is Python?' remain conversation requests.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    text = message.strip()
    if not text:
        raise ValueError("message must not be empty")

    normalized = text.lower()
    language = next(
        (name for name, pattern in _LANGUAGE_PATTERNS if re.search(pattern, normalized)),
        None,
    )
    has_action = any(re.search(pattern, normalized, re.IGNORECASE) for pattern in _ACTION_PATTERNS)
    has_programming_noun = any(
        re.search(pattern, normalized, re.IGNORECASE) for pattern in _PROGRAMMING_NOUNS
    )
    explicit_programming = bool(re.search(
        r"プログラミング|プログラムを|コードを|ソースコード|"
        r"programming|write\s+code|code\s+(?:for|that)|"
        r"\.py\b|\.java\b|\.cs\b|\.cpp\b",
        normalized,
        re.IGNORECASE,
    ))

    if has_action and (has_programming_noun or language is not None or explicit_programming):
        return {
            "intent": "programming",
            "target": "architect",
            "language": language,
            "confidence": 0.92 if language else 0.84,
            "reason": "プログラミング関連の対象と実装・修正などの操作を検出しました。",
            "requires_clarification": False,
        }

    if explicit_programming and has_action:
        return {
            "intent": "programming",
            "target": "architect",
            "language": language,
            "confidence": 0.8,
            "reason": "明示的なプログラミング依頼を検出しました。",
            "requires_clarification": False,
        }

    return {
        "intent": "conversation",
        "target": "conversation",
        "language": None,
        "confidence": 0.75,
        "reason": "明確なコード実装・修正依頼ではないため、通常会話として扱います。",
        "requires_clarification": False,
    }
