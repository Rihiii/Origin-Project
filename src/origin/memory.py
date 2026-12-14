"""Persistent, bounded lexical memory for ORIGIN.

This module stores explicit text memories in a local JSON file. Retrieval is
lexical and deterministic; it does not claim semantic understanding.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_SCHEMA_VERSION = 1
_CJK_RUN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]+")
_WORD = re.compile(r"[a-z0-9_]+", re.IGNORECASE)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _terms(text: str) -> set[str]:
    """Extract simple English words and Japanese/CJK character bigrams."""
    lowered = text.casefold()
    terms = set(_WORD.findall(lowered))
    for run in _CJK_RUN.findall(lowered):
        if len(run) == 1:
            terms.add(run)
        else:
            terms.update(run[index:index + 2] for index in range(len(run) - 1))
    return terms


class MemoryStore:
    """A small JSON-backed memory store with deduplication and bounded size.

    Args:
        path: JSON file used for persistent storage.
        max_entries: Maximum number of memories retained. When full, the
            lowest-importance, oldest memory is evicted.
    """

    def __init__(self, path: str | Path, max_entries: int = 1000) -> None:
        if not isinstance(max_entries, int) or isinstance(max_entries, bool) or max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")
        self.path = Path(path)
        self.max_entries = max_entries
        self._memories: list[dict[str, Any]] = []
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"could not read memory file: {self.path}") from exc
        if (not isinstance(payload, dict)
                or payload.get("schema_version") != _SCHEMA_VERSION
                or not isinstance(payload.get("memories"), list)):
            raise ValueError("unsupported or invalid memory file")
        memories = payload["memories"]
        normalized = []
        seen_ids = set()
        for item in memories:
            if isinstance(item, dict):
                # Schema v1 files written before metadata was introduced remain readable.
                item = dict(item)
                item.setdefault("metadata", {})
            if not self._valid_record(item):
                raise ValueError("memory file contains an invalid record")
            if item["id"] in seen_ids:
                raise ValueError("memory file contains duplicate memory IDs")
            seen_ids.add(item["id"])
            normalized.append(copy.deepcopy(item))
        self._memories = normalized
        original_count = len(self._memories)
        self._trim()
        if len(self._memories) != original_count:
            self._save()

    @staticmethod
    def _valid_record(item: Any) -> bool:
        if not (
            isinstance(item, dict)
            and isinstance(item.get("id"), str)
            and bool(item["id"].strip())
            and isinstance(item.get("content"), str)
            and bool(item["content"].strip())
            and isinstance(item.get("category"), str)
            and bool(item["category"].strip())
            and isinstance(item.get("tags"), list)
            and all(isinstance(tag, str) and tag.strip() for tag in item["tags"])
            and isinstance(item.get("importance"), int)
            and not isinstance(item.get("importance"), bool)
            and 1 <= item["importance"] <= 5
            and isinstance(item.get("metadata"), dict)
            and isinstance(item.get("created_at"), str)
            and bool(item["created_at"].strip())
            and isinstance(item.get("updated_at"), str)
            and bool(item["updated_at"].strip())
        ):
            return False
        try:
            json.dumps(item["metadata"], ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            return False
        return True

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": _SCHEMA_VERSION, "memories": self._memories}
        temporary_name = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=str(self.path.parent),
                prefix=self.path.name + ".", suffix=".tmp", delete=False,
            ) as handle:
                temporary_name = handle.name
                json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, self.path)
        finally:
            if temporary_name and os.path.exists(temporary_name):
                os.unlink(temporary_name)

    @staticmethod
    def _validate_text(value: str, name: str) -> str:
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string")
        value = value.strip()
        if not value:
            raise ValueError(f"{name} must not be empty")
        return value

    def add(
        self,
        content: str,
        *,
        category: str = "general",
        tags: list[str] | tuple[str, ...] | None = None,
        importance: int = 3,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Add or update an exact-content memory and persist it immediately."""
        content = self._validate_text(content, "content")
        category = self._validate_text(category, "category")
        if not isinstance(importance, int) or isinstance(importance, bool) or not 1 <= importance <= 5:
            raise ValueError("importance must be an integer from 1 to 5")
        if tags is None:
            tags = []
        if not isinstance(tags, (list, tuple)) or any(
            not isinstance(tag, str) or not tag.strip() for tag in tags
        ):
            raise TypeError("tags must be a list or tuple of non-empty strings")
        clean_tags = sorted({tag.strip() for tag in tags})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary")
        try:
            metadata = json.loads(json.dumps(
                metadata, ensure_ascii=False, allow_nan=False
            ))
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "metadata must contain finite JSON-serializable values"
            ) from exc

        previous_memories = copy.deepcopy(self._memories)
        try:
            return self._add_validated(
                content, category, clean_tags, importance, metadata
            )
        except Exception:
            self._memories = previous_memories
            raise

    def _add_validated(
        self,
        content: str,
        category: str,
        clean_tags: list[str],
        importance: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        existing = next((
            item for item in self._memories
            if item["content"].casefold() == content.casefold()
            and item["category"] == category
        ), None)
        timestamp = _now()
        if existing is not None:
            existing["tags"] = sorted(set(existing["tags"]) | set(clean_tags))
            existing["importance"] = max(existing["importance"], importance)
            existing["metadata"].update(metadata)
            existing["updated_at"] = timestamp
            result = copy.deepcopy(existing)
        else:
            digest = hashlib.sha256(
                (category + "\0" + content.casefold()).encode("utf-8")
            ).hexdigest()[:20]
            result = {
                "id": digest,
                "content": content,
                "category": category,
                "tags": clean_tags,
                "importance": importance,
                "metadata": metadata,
                "created_at": timestamp,
                "updated_at": timestamp,
            }
            self._memories.append(result)
        self._trim()
        self._save()
        return copy.deepcopy(result)

    def _trim(self) -> None:
        if len(self._memories) > self.max_entries:
            ranked = sorted(
                self._memories,
                key=lambda item: (item["importance"], item["created_at"], item["id"]),
                reverse=True,
            )
            self._memories = ranked[:self.max_entries]

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return lexical matches ranked by overlap, phrase match and importance."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if category is not None:
            category = self._validate_text(category, "category")
        query_text = query.strip().casefold()
        query_terms = _terms(query_text)
        if not query_text:
            raise ValueError("query must not be empty")

        matches = []
        for item in self._memories:
            if category is not None and item["category"] != category:
                continue
            content_text = item["content"].casefold()
            tag_text = " ".join(item["tags"]).casefold()
            memory_terms = _terms(content_text + " " + tag_text)
            overlap = len(query_terms & memory_terms)
            phrase_match = query_text in content_text or query_text in tag_text
            score = (overlap / max(1, len(query_terms))) + (2.0 if phrase_match else 0.0)
            if score > 0:
                score += item["importance"] * 0.05
                matches.append((score, item))
        matches.sort(
            key=lambda pair: (
                -pair[0], -pair[1]["importance"],
                pair[1]["created_at"], pair[1]["id"],
            )
        )
        return [
            {**copy.deepcopy(item), "score": round(score, 6)}
            for score, item in matches[:limit]
        ]

    def get(self, memory_id: str) -> dict[str, Any] | None:
        """Return one memory by ID, or None when it does not exist."""
        if not isinstance(memory_id, str):
            raise TypeError("memory_id must be a string")
        for item in self._memories:
            if item["id"] == memory_id:
                return copy.deepcopy(item)
        return None

    def delete(self, memory_id: str) -> bool:
        """Delete one memory by ID and persist the change."""
        if not isinstance(memory_id, str):
            raise TypeError("memory_id must be a string")
        previous_memories = self._memories
        updated_memories = [
            item for item in previous_memories if item["id"] != memory_id
        ]
        deleted = len(updated_memories) != len(previous_memories)
        if deleted:
            self._memories = updated_memories
            try:
                self._save()
            except Exception:
                self._memories = previous_memories
                raise
        return deleted

    def list_memories(self, *, category: str | None = None) -> list[dict[str, Any]]:
        """List stored memories, newest first, optionally filtered by category."""
        if category is not None:
            category = self._validate_text(category, "category")
        items = [
            item for item in self._memories
            if category is None or item["category"] == category
        ]
        items.sort(key=lambda item: (item["created_at"], item["id"]), reverse=True)
        return [copy.deepcopy(item) for item in items]

    def __len__(self) -> int:
        return len(self._memories)
