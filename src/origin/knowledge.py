"""Read-only retrieval over versioned, openly licensed ORIGIN knowledge packs.

This is a deterministic lexical retriever, not a neural embedding model.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


_WORD = re.compile(r"[a-z0-9_+#.]+", re.IGNORECASE)
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]+")


def _terms(text: str) -> set[str]:
    lowered = text.casefold()
    result = set(_WORD.findall(lowered))
    for run in _CJK.findall(lowered):
        if len(run) == 1:
            result.add(run)
        else:
            result.update(run[i:i + 2] for i in range(len(run) - 1))
    return result


class KnowledgeStore:
    """Load immutable JSONL knowledge and retrieve relevant records."""

    REQUIRED = {"id", "title", "category", "language", "tags", "content", "source", "license", "version"}

    def __init__(self, paths: str | Path | list[str | Path], *, max_file_bytes: int = 32 * 1024 * 1024):
        if isinstance(paths, (str, Path)):
            paths = [paths]
        if not isinstance(paths, list) or not paths:
            raise ValueError("at least one knowledge path is required")
        self.paths = [Path(path).expanduser() for path in paths]
        self.max_file_bytes = max_file_bytes
        self._records: list[dict[str, Any]] = []
        self._load()

    @classmethod
    def _validate_record(cls, value: Any, line_number: int) -> dict[str, Any]:
        if not isinstance(value, dict) or not cls.REQUIRED.issubset(value):
            raise ValueError(f"invalid knowledge record at line {line_number}: missing fields")
        for field in ("id", "title", "category", "language", "content", "source", "license"):
            if not isinstance(value[field], str) or not value[field].strip():
                raise ValueError(f"invalid {field} at line {line_number}")
        if len(value["id"]) > 160 or len(value["title"]) > 300 or len(value["content"]) > 12000:
            raise ValueError(f"knowledge field too long at line {line_number}")
        if not isinstance(value["tags"], list) or len(value["tags"]) > 40 or any(
            not isinstance(tag, str) or not tag.strip() or len(tag) > 100 for tag in value["tags"]
        ):
            raise ValueError(f"invalid tags at line {line_number}")
        if not isinstance(value["version"], int) or isinstance(value["version"], bool) or value["version"] < 1:
            raise ValueError(f"invalid version at line {line_number}")
        return {
            "id": value["id"].strip(), "title": value["title"].strip(),
            "category": value["category"].strip(), "language": value["language"].strip(),
            "tags": list(dict.fromkeys(tag.strip() for tag in value["tags"])),
            "content": value["content"].strip(), "source": value["source"].strip(),
            "license": value["license"].strip(), "version": value["version"],
        }

    def _load(self) -> None:
        records = []
        seen = set()
        for path in self.paths:
            if not path.is_file():
                raise FileNotFoundError(f"knowledge pack not found: {path}")
            if path.stat().st_size > self.max_file_bytes:
                raise ValueError(f"knowledge pack exceeds size limit: {path}")
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        raw = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"invalid JSONL in {path}:{line_number}") from error
                    record = self._validate_record(raw, line_number)
                    if record["id"] in seen:
                        raise ValueError(f"duplicate knowledge id: {record['id']}")
                    seen.add(record["id"])
                    record["_terms"] = _terms(
                        record["title"] + " " + " ".join(record["tags"]) + " " + record["content"]
                    )
                    record["_content_hash"] = hashlib.sha256(
                        record["content"].encode("utf-8")
                    ).hexdigest()
                    records.append(record)
        self._records = records

    def search(self, query: str, *, limit: int = 4, language: str | None = None,
               category: str | None = None, max_content_chars: int = 1600) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be non-empty text")
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 20:
            raise ValueError("limit must be between 1 and 20")
        if not isinstance(max_content_chars, int) or isinstance(max_content_chars, bool) or max_content_chars < 100:
            raise ValueError("max_content_chars must be at least 100")
        query_terms = _terms(query)
        if not query_terms:
            return []
        ranked = []
        for record in self._records:
            if language and record["language"] not in {language, "all"}:
                continue
            if category and record["category"] != category:
                continue
            overlap = len(query_terms & record["_terms"])
            if not overlap:
                continue
            score = overlap / (len(query_terms) ** 0.5)
            title_terms = _terms(record["title"])
            tag_terms = _terms(" ".join(record["tags"]))
            score += 1.5 * len(query_terms & title_terms)
            score += 0.8 * len(query_terms & tag_terms)
            ranked.append((score, record))
        ranked.sort(key=lambda item: (-item[0], item[1]["id"]))
        results = []
        for score, record in ranked[:limit]:
            results.append({
                key: record[key] for key in (
                    "id", "title", "category", "language", "tags",
                    "content", "source", "license", "version",
                )
            } | {
                "score": round(score, 6),
                "content": record["content"][:max_content_chars],
                "content_truncated": len(record["content"]) > max_content_chars,
            })
        return results

    def stats(self) -> dict[str, Any]:
        categories: dict[str, int] = {}
        languages: dict[str, int] = {}
        for record in self._records:
            categories[record["category"]] = categories.get(record["category"], 0) + 1
            languages[record["language"]] = languages.get(record["language"], 0) + 1
        return {"records": len(self._records), "categories": categories, "languages": languages}
