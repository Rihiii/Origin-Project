"""Verified, reusable Architect repair lessons.

Only lessons backed by a passing host evaluator are persisted. Source code,
test harnesses, raw prompts, and test assertions are never stored.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping

FORMAT = "origin-architect-lessons"
VERSION = 1
MAX_LESSONS = 500
MAX_TEXT = 1200


def _text(value: Any, field: str, *, required: bool = True) -> str:
    if not isinstance(value, str) or (required and not value.strip()):
        raise ValueError(f"{field} must be non-empty text")
    return value.strip()[:MAX_TEXT]


def classify_failure(diagnostic: str) -> str:
    """Classify common compiler/runtime feedback without retaining source excerpts."""
    value = diagnostic.casefold()
    if any(token in value for token in ("syntaxerror", "syntax error", "expected ';'", "parse error")):
        return "syntax"
    if any(token in value for token in ("cannot find symbol", "undefined reference", "unresolved external", "nameerror", "not defined")):
        return "missing_symbol"
    if any(token in value for token in ("typeerror", "incompatible types", "cannot convert", "invalid conversion")):
        return "type_mismatch"
    if any(token in value for token in ("assertionerror", "assertion failed", "test failed", "expected", "actual")):
        return "behavior_mismatch"
    if any(token in value for token in ("segmentation fault", "nullreferenceexception", "null pointer", "indexerror", "out of range")):
        return "runtime_error"
    if any(token in value for token in ("timeout", "timed out", "time limit")):
        return "performance_or_timeout"
    if any(token in value for token in ("javac", "dotnet build", "g++", "compiler")):
        return "build_configuration"
    return "unclassified"


_STRATEGIES = {
    "syntax": "Check parser/compiler diagnostics first; make the smallest syntax correction, then recompile.",
    "missing_symbol": "Check declarations, spelling, imports, namespaces, and linker-visible definitions before changing the algorithm.",
    "type_mismatch": "Trace input and return types across the public interface; use explicit, safe conversions only where requirements allow.",
    "behavior_mismatch": "Re-derive the required behavior from the specification, inspect boundary conditions, and verify each branch against examples.",
    "runtime_error": "Trace state and bounds at the failing operation; validate nullability, indexing, and object lifetime before rerunning.",
    "performance_or_timeout": "Inspect algorithmic complexity and repeated work; preserve correctness and respect the execution limits.",
    "build_configuration": "Check language version, entry point, file layout, and build assumptions without weakening the sandbox.",
    "unclassified": "Read the safe diagnostic carefully, isolate the smallest likely cause, and rerun the trusted evaluator.",
}


def _signature(language: str, failure_class: str, diagnostic: str) -> str:
    # Keep only stable diagnostic tokens; remove paths, line numbers, addresses and long literals.
    normalized = diagnostic.casefold()
    normalized = re.sub(r"(?:[a-z0-9_./-]+\.(?:py|java|cs|cpp|h|hpp))(?::\d+)?", "<source>", normalized)
    normalized = re.sub(r":\d+(?::\d+)?", ":<line>", normalized)
    normalized = re.sub(r"0x[0-9a-f]+", "<address>", normalized)
    normalized = re.sub(r"\b\d{3,}\b", "<number>", normalized)
    tokens = re.findall(r"[a-z_]{3,}", normalized)
    stable = " ".join(tokens[:24])
    return hashlib.sha256(f"{language}|{failure_class}|{stable}".encode()).hexdigest()


class ArchitectLessonStore:
    """Small JSON knowledge base containing only verified repair patterns."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)

    def _read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError("Architect lesson store is unreadable or invalid JSON") from error
        if not isinstance(payload, dict) or payload.get("format") != FORMAT or payload.get("version") != VERSION:
            raise ValueError("unsupported Architect lesson store format")
        lessons = payload.get("lessons")
        if not isinstance(lessons, list) or len(lessons) > MAX_LESSONS:
            raise ValueError("invalid Architect lesson collection")
        for lesson in lessons:
            if not isinstance(lesson, dict) or lesson.get("verified") is not True:
                raise ValueError("lesson store contains an unverified entry")
        return lessons

    def add_verified_lesson(
        self,
        *,
        language: str,
        category: str,
        diagnostic: str,
        evaluator_result: Mapping[str, Any],
    ) -> dict[str, Any]:
        if not isinstance(evaluator_result, Mapping) or evaluator_result.get("passed") is not True:
            raise ValueError("only evaluator-passing repairs can become reusable lessons")
        if evaluator_result.get("status") != "passed":
            raise ValueError("verified lesson requires evaluator status 'passed'")
        language = _text(language, "language").lower()
        category = _text(category, "category").lower()
        diagnostic = _text(diagnostic, "diagnostic")
        failure_class = classify_failure(diagnostic)
        signature = _signature(language, failure_class, diagnostic)
        lesson = {
            "id": signature[:16],
            "language": language,
            "category": category,
            "failure_class": failure_class,
            "failure_signature": signature,
            "repair_strategy": _STRATEGIES[failure_class],
            "verification": {
                "status": "passed",
                "return_code": evaluator_result.get("return_code"),
            },
            "verified": True,
        }
        lessons = self._read()
        if not any(item.get("failure_signature") == signature and item.get("language") == language for item in lessons):
            lessons.append(lesson)
        lessons = lessons[-MAX_LESSONS:]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump({"format": FORMAT, "version": VERSION, "lessons": lessons}, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return lesson

    def retrieve_for_task(
        self, *, language: str, category: str, limit: int = 5
    ) -> list[dict[str, Any]]:
        """Retrieve verified repair strategies relevant to a task before diagnosis.

        Exact-category lessons rank first; other lessons for the same language
        remain available as general guidance. No unverified records are returned.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10:
            raise ValueError("limit must be between 1 and 10")
        language = _text(language, "language").lower()
        category = _text(category, "category").lower()
        lessons = [
            item for item in self._read()
            if item.get("verified") is True and item.get("language") == language
        ]
        lessons.sort(key=lambda item: (
            item.get("category") != category,
            item.get("failure_class", ""),
            item.get("id", ""),
        ))
        return [
            {
                "failure_class": item["failure_class"],
                "repair_strategy": item["repair_strategy"],
                "verification": dict(item["verification"]),
                "category_match": item["category"] == category,
            }
            for item in lessons[:limit]
        ]

    def retrieve(self, *, language: str, category: str, diagnostic: str, limit: int = 3) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10:
            raise ValueError("limit must be between 1 and 10")
        lessons = self._read()
        failure_class = classify_failure(diagnostic)
        matches = [
            item for item in lessons
            if item.get("verified") is True
            and item.get("language") == language.lower()
            and item.get("failure_class") == failure_class
        ]
        matches.sort(key=lambda item: (item.get("category") != category.lower(), item.get("id", "")))
        return [
            {
                "failure_class": item["failure_class"],
                "repair_strategy": item["repair_strategy"],
                "verification": item["verification"],
            }
            for item in matches[:limit]
        ]
