"""Supabase/PostgreSQL-backed conversation and explicit-memory storage.

The API-key digest is the tenant identifier. No raw API key is persisted.
"""
from __future__ import annotations

import hashlib
import threading
from datetime import datetime, timezone
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from src.origin.conversation import ConversationSession, _validate_turns
from src.origin.memory import MemoryStore, _terms


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PostgresMemoryStore(MemoryStore):
    """MemoryStore-compatible implementation isolated by API-key digest."""

    def __init__(self, database_url: str, key_hash: str, max_entries: int = 500):
        if not isinstance(max_entries, int) or isinstance(max_entries, bool) or max_entries < 1:
            raise ValueError("max_entries must be a positive integer")
        self.database_url = database_url
        self.key_hash = key_hash
        self.max_entries = max_entries
        self._lock = threading.RLock()

    def _connect(self):
        return psycopg.connect(
            self.database_url, connect_timeout=10, sslmode="require",
            row_factory=dict_row,
        )

    def add(self, content: str, *, category: str = "general",
            tags: list[str] | tuple[str, ...] | None = None,
            importance: int = 3, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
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
        metadata = {} if metadata is None else metadata
        if not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary")
        digest = hashlib.sha256(
            (category + "\0" + content.casefold()).encode("utf-8")
        ).hexdigest()[:20]
        timestamp = _now()
        with self._lock, self._connect() as db:
            existing = db.execute(
                """SELECT memory_id, tags, importance, metadata, created_at
                   FROM origin_private.api_memories
                   WHERE key_hash = %s AND category = %s AND lower(content) = lower(%s)
                   FOR UPDATE""",
                (self.key_hash, category, content),
            ).fetchone()
            if existing:
                memory_id = existing["memory_id"]
                merged_tags = sorted(set(existing["tags"]) | set(clean_tags))
                merged_metadata = {**existing["metadata"], **metadata}
                merged_importance = max(existing["importance"], importance)
                db.execute(
                    """UPDATE origin_private.api_memories
                       SET tags = %s, metadata = %s, importance = %s, updated_at = %s
                       WHERE key_hash = %s AND memory_id = %s""",
                    (Jsonb(merged_tags), Jsonb(merged_metadata), merged_importance,
                     timestamp, self.key_hash, memory_id),
                )
                created_at = existing["created_at"]
            else:
                memory_id = digest
                db.execute(
                    """INSERT INTO origin_private.api_memories
                       (key_hash, memory_id, content, category, tags, importance,
                        metadata, created_at, updated_at)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (key_hash, category, lower(content)) DO NOTHING""",
                    (self.key_hash, memory_id, content, category, Jsonb(clean_tags),
                     importance, Jsonb(metadata), timestamp, timestamp),
                )
                created_at = timestamp
            row = db.execute(
                """SELECT memory_id, content, category, tags, importance, metadata,
                          created_at, updated_at
                   FROM origin_private.api_memories
                   WHERE key_hash = %s AND category = %s AND lower(content) = lower(%s)""",
                (self.key_hash, category, content),
            ).fetchone()
        if row is None:
            raise RuntimeError("memory write could not be verified")
        return self._normalize(row)

    @staticmethod
    def _normalize(row: dict) -> dict[str, Any]:
        item = dict(row)
        item["id"] = item.pop("memory_id")
        item["created_at"] = item["created_at"].isoformat() if hasattr(item["created_at"], "isoformat") else item["created_at"]
        item["updated_at"] = item["updated_at"].isoformat() if hasattr(item["updated_at"], "isoformat") else item["updated_at"]
        return item

    def list_memories(self, *, category: str | None = None) -> list[dict[str, Any]]:
        query = """SELECT memory_id, content, category, tags, importance, metadata,
                          created_at, updated_at
                   FROM origin_private.api_memories WHERE key_hash = %s"""
        params: list[Any] = [self.key_hash]
        if category is not None:
            category = self._validate_text(category, "category")
            query += " AND category = %s"
            params.append(category)
        query += " ORDER BY created_at DESC, memory_id DESC LIMIT %s"
        params.append(self.max_entries)
        with self._connect() as db:
            rows = db.execute(query, params).fetchall()
        return [self._normalize(row) for row in rows]

    def search(self, query: str, *, limit: int = 5,
               category: str | None = None) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be empty")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        query_text = query.strip().casefold()
        query_terms = _terms(query_text)
        matches = []
        for item in self.list_memories(category=category):
            content_text = item["content"].casefold()
            tag_text = " ".join(item["tags"]).casefold()
            overlap = len(query_terms & _terms(content_text + " " + tag_text))
            phrase_match = query_text in content_text or query_text in tag_text
            score = overlap / max(1, len(query_terms)) + (2.0 if phrase_match else 0.0)
            if score > 0:
                score += item["importance"] * 0.05
                matches.append((score, item))
        matches.sort(key=lambda pair: (-pair[0], -pair[1]["importance"],
                                       pair[1]["created_at"], pair[1]["id"]))
        return [{**item, "score": round(score, 6)} for score, item in matches[:limit]]

    def get(self, memory_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute(
                """SELECT memory_id, content, category, tags, importance, metadata,
                          created_at, updated_at
                   FROM origin_private.api_memories
                   WHERE key_hash = %s AND memory_id = %s""",
                (self.key_hash, memory_id),
            ).fetchone()
        return self._normalize(row) if row else None

    def delete(self, memory_id: str) -> bool:
        with self._connect() as db:
            cursor = db.execute(
                "DELETE FROM origin_private.api_memories WHERE key_hash = %s AND memory_id = %s",
                (self.key_hash, memory_id),
            )
        return cursor.rowcount > 0

    def __len__(self) -> int:
        with self._connect() as db:
            row = db.execute(
                "SELECT count(*) AS count FROM origin_private.api_memories WHERE key_hash = %s",
                (self.key_hash,),
            ).fetchone()
        return row["count"]


class _PostgresConversationSession(ConversationSession):
    """ConversationSession that commits its bounded transcript to Postgres."""

    def __init__(self, model, tokenizer, runtime_store, key_hash: str, **kwargs):
        self._runtime_store = runtime_store
        self._key_hash = key_hash
        super().__init__(model, tokenizer, history_path=None, **kwargs)
        self.turns = runtime_store.load_conversation(key_hash)

    def _save(self) -> None:
        self._runtime_store.save_conversation(self._key_hash, self.turns)


class PostgresAPIUserRuntimeStore:
    """PostgreSQL implementation of APIUserRuntimeStore's public interface."""

    def __init__(self, database_url: str, *, max_history_turns: int = 8,
                 max_memory_entries: int = 500):
        self.database_url = database_url
        self.max_history_turns = max_history_turns
        self.max_memory_entries = max_memory_entries
        self._lock = threading.RLock()
        self._sessions: dict[str, _PostgresConversationSession] = {}
        self._memories: dict[str, PostgresMemoryStore] = {}

    @staticmethod
    def _key_id(api_key: str) -> str:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("api_key must be non-empty text")
        return hashlib.sha256(api_key.encode("utf-8")).hexdigest()

    def _connect(self):
        return psycopg.connect(
            self.database_url, connect_timeout=10, sslmode="require",
            row_factory=dict_row,
        )

    def memory_store(self, api_key: str) -> PostgresMemoryStore:
        key_hash = self._key_id(api_key)
        with self._lock:
            if key_hash not in self._memories:
                self._memories[key_hash] = PostgresMemoryStore(
                    self.database_url, key_hash, max_entries=self.max_memory_entries
                )
            return self._memories[key_hash]

    def load_conversation(self, key_hash: str) -> list[dict[str, str]]:
        with self._connect() as db:
            row = db.execute(
                "SELECT turns FROM origin_private.api_conversations WHERE key_hash = %s",
                (key_hash,),
            ).fetchone()
        return _validate_turns(row["turns"]) if row else []

    def save_conversation(self, key_hash: str, turns: list[dict[str, str]]) -> None:
        normalized = _validate_turns(turns)
        bounded = normalized[-self.max_history_turns * 2:]
        with self._connect() as db:
            db.execute(
                """INSERT INTO origin_private.api_conversations (key_hash, turns, updated_at)
                   VALUES (%s, %s, now())
                   ON CONFLICT (key_hash) DO UPDATE
                   SET turns = EXCLUDED.turns, updated_at = EXCLUDED.updated_at""",
                (key_hash, Jsonb(bounded)),
            )

    def conversation(self, api_key: str, model: Any, tokenizer: Any, *,
                     system_prompt: str | None = None) -> ConversationSession:
        key_hash = self._key_id(api_key)
        with self._lock:
            if key_hash not in self._sessions:
                options = {}
                if system_prompt and system_prompt.strip():
                    options["system_prompt"] = system_prompt.strip()
                self._sessions[key_hash] = _PostgresConversationSession(
                    model, tokenizer, self, key_hash,
                    max_history_turns=self.max_history_turns, **options,
                )
            elif system_prompt and system_prompt.strip():
                self._sessions[key_hash].system_prompt = system_prompt.strip()
            return self._sessions[key_hash]
