"""PostgreSQL-backed API-key storage for hosted ORIGIN deployments.

The database stores SHA-256 digests only; raw client keys are returned once at
creation and are never persisted. SQLite remains available for local development.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time

import psycopg
from psycopg.rows import dict_row


class PostgresAPIKeyStore:
    """Persistent API-key, usage, and rate-window store using Supabase Postgres."""

    def __init__(self, database_url: str):
        if not isinstance(database_url, str) or not database_url.strip():
            raise ValueError("ORIGIN_DATABASE_URL must be a non-empty connection URL")
        self.database_url = database_url.strip()
        self._lock = threading.RLock()

    def _connect(self):
        return psycopg.connect(
            self.database_url,
            row_factory=dict_row,
            connect_timeout=10,
            sslmode="require",
        )

    @staticmethod
    def _hash(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def create(self, name: str) -> dict:
        raw_key = "org_live_" + secrets.token_urlsafe(32)
        prefix = raw_key[:16]
        digest = self._hash(raw_key)
        with self._lock, self._connect() as db:
            db.execute(
                """INSERT INTO origin_private.api_keys
                   (key_hash, key_prefix, name) VALUES (%s, %s, %s)""",
                (digest, prefix, name),
            )
            db.execute(
                "INSERT INTO origin_private.api_usage (key_hash) VALUES (%s)",
                (digest,),
            )
        return {"api_key": raw_key, "key_prefix": prefix, "name": name}

    def is_valid(self, raw_key: str) -> bool:
        digest = self._hash(raw_key)
        with self._connect() as db:
            row = db.execute(
                """SELECT key_hash FROM origin_private.api_keys
                   WHERE key_hash = %s AND revoked_at IS NULL""",
                (digest,),
            ).fetchone()
        return row is not None and hmac.compare_digest(row["key_hash"], digest)

    def record_request(self, raw_key: str) -> None:
        digest = self._hash(raw_key)
        with self._connect() as db:
            db.execute(
                """INSERT INTO origin_private.api_usage
                   (key_hash, request_count, last_request_at)
                   VALUES (%s, 1, now())
                   ON CONFLICT (key_hash) DO UPDATE SET
                     request_count = origin_private.api_usage.request_count + 1,
                     last_request_at = excluded.last_request_at""",
                (digest,),
            )

    def allow_request(self, raw_key: str, limit_per_minute: int) -> bool:
        """Atomically consume one request in the current UTC epoch-minute window."""
        if limit_per_minute < 1:
            return True
        digest = self._hash(raw_key)
        window_start = int(time.time() // 60)
        with self._connect() as db:
            row = db.execute(
                """INSERT INTO origin_private.api_rate_windows
                   (key_hash, window_start, request_count)
                   VALUES (%s, %s, 1)
                   ON CONFLICT (key_hash, window_start) DO UPDATE SET
                     request_count = origin_private.api_rate_windows.request_count + 1
                   RETURNING request_count""",
                (digest, window_start),
            ).fetchone()
            db.execute(
                """DELETE FROM origin_private.api_rate_windows
                   WHERE window_start < %s""",
                (window_start - 2,),
            )
        return row["request_count"] <= limit_per_minute

    def usage(self, raw_key: str) -> dict:
        digest = self._hash(raw_key)
        with self._connect() as db:
            row = db.execute(
                """SELECT k.key_prefix, k.name, k.created_at,
                          u.request_count, u.last_request_at
                   FROM origin_private.api_keys k
                   LEFT JOIN origin_private.api_usage u ON u.key_hash = k.key_hash
                   WHERE k.key_hash = %s AND k.revoked_at IS NULL""",
                (digest,),
            ).fetchone()
        if row is None:
            raise KeyError("API key not found")
        return dict(row)

    def list_keys(self) -> list[dict]:
        with self._connect() as db:
            rows = db.execute(
                """SELECT k.key_prefix, k.name, k.created_at, k.revoked_at,
                          COALESCE(u.request_count, 0) AS request_count,
                          u.last_request_at
                   FROM origin_private.api_keys k
                   LEFT JOIN origin_private.api_usage u ON u.key_hash = k.key_hash
                   ORDER BY k.created_at DESC"""
            ).fetchall()
        return [dict(row) for row in rows]

    def revoke(self, key_prefix: str) -> bool:
        with self._connect() as db:
            cursor = db.execute(
                """UPDATE origin_private.api_keys SET revoked_at = now()
                   WHERE key_prefix = %s AND revoked_at IS NULL""",
                (key_prefix,),
            )
        return cursor.rowcount > 0
