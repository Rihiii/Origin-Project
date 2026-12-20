"""Local fail-closed task inbox and human approval ledger.

Only typed task proposals are stored. This module never executes commands or
contacts external services; request notes are data, never executable instructions.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sqlite3
import uuid
from pathlib import Path

MAX_TASK_PAYLOAD_BYTES = 64 * 1024
MAX_TASK_NOTE_LENGTH = 500
MAX_TASK_LIST_LIMIT = 100
TASK_STATUSES = frozenset({"pending_approval", "approved", "rejected", "cancelled"})
TASK_ACTION_ARGUMENTS = {
    "local_health_report": frozenset(),
    "local_health_history_report": frozenset(),
    "local_database_audit": frozenset(),
    "local_monitor_diagnosis": frozenset(),
    "github_failure_forensics": frozenset({"run_id"}),
    "fixed_autopilot_test_suite": frozenset(),
}
IDEMPOTENCY_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,127}$")
TASK_ID_RE = re.compile(r"^[0-9a-f]{32}$")


class TaskInboxError(Exception):
    ALLOWED_CODES = frozenset({
        "invalid_json", "payload_too_large", "invalid_payload", "unsupported_schema",
        "invalid_idempotency_key", "unsupported_source", "unsupported_action",
        "invalid_arguments", "invalid_request_note", "idempotency_conflict",
        "task_not_found", "invalid_transition", "invalid_task_id",
        "database_unavailable", "database_schema_unrecognized",
        "database_schema_incomplete", "database_corrupt", "path_conflict",
    })

    def __init__(self, code: str) -> None:
        super().__init__(code if code in self.ALLOWED_CODES else "database_unavailable")
        self.code = code if code in self.ALLOWED_CODES else "database_unavailable"


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _timestamp(value: dt.datetime | None) -> str:
    current = value or _utc_now()
    if current.tzinfo is None:
        raise TaskInboxError("invalid_payload")
    return current.astimezone(dt.timezone.utc).isoformat(timespec="seconds")


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _validate_note(note: object) -> str:
    if not isinstance(note, str) or len(note) > MAX_TASK_NOTE_LENGTH:
        raise TaskInboxError("invalid_request_note")
    if any(ord(character) < 32 and character not in "\n\t" for character in note):
        raise TaskInboxError("invalid_request_note")
    return note


def validate_task_payload(raw: object) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise TaskInboxError("invalid_payload")
    required = {"schema_version", "idempotency_key", "source", "action", "arguments"}
    allowed = required | {"request_note"}
    if not required.issubset(raw) or set(raw) - allowed:
        raise TaskInboxError("invalid_payload")
    version = raw.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise TaskInboxError("unsupported_schema")

    key = raw.get("idempotency_key")
    if not isinstance(key, str) or IDEMPOTENCY_KEY_RE.fullmatch(key) is None:
        raise TaskInboxError("invalid_idempotency_key")
    # External sources remain disabled until a verified receiver is designed.
    if raw.get("source") != "manual":
        raise TaskInboxError("unsupported_source")

    action = raw.get("action")
    if not isinstance(action, str) or action not in TASK_ACTION_ARGUMENTS:
        raise TaskInboxError("unsupported_action")
    arguments = raw.get("arguments")
    if not isinstance(arguments, dict) or set(arguments) != set(TASK_ACTION_ARGUMENTS[action]):
        raise TaskInboxError("invalid_arguments")
    normalized_arguments: dict[str, int] = {}
    if action == "github_failure_forensics":
        run_id = arguments.get("run_id")
        if isinstance(run_id, bool) or not isinstance(run_id, int) or not 0 < run_id < 2**63:
            raise TaskInboxError("invalid_arguments")
        normalized_arguments["run_id"] = run_id

    note = _validate_note(raw.get("request_note", ""))
    return {
        "schema_version": 1,
        "idempotency_key": key,
        "source": "manual",
        "action": action,
        "arguments": normalized_arguments,
        "request_note": note,
    }


class TaskInboxStore:
    TASK_COLUMNS = frozenset({
        "task_id", "idempotency_key", "payload_hash", "source", "action",
        "arguments_json", "request_note", "status", "created_at",
        "reviewed_at", "reviewed_by", "review_note",
    })
    EVENT_COLUMNS = frozenset({
        "event_id", "task_id", "event_type", "actor", "occurred_at", "note",
    })

    def __init__(self, database_path: Path, *, timeout_seconds: float = 5.0) -> None:
        if timeout_seconds < 0:
            raise ValueError("timeout_seconds must not be negative")
        self.database_path = Path(database_path)
        self.timeout_seconds = timeout_seconds

    def _connect(self, *, read_only: bool = False) -> sqlite3.Connection:
        try:
            if read_only:
                if not self.database_path.is_file():
                    raise FileNotFoundError
                connection = sqlite3.connect(
                    self.database_path.resolve().as_uri() + "?mode=ro",
                    uri=True,
                    timeout=self.timeout_seconds,
                )
            else:
                self.database_path.parent.mkdir(parents=True, exist_ok=True)
                connection = sqlite3.connect(self.database_path, timeout=self.timeout_seconds)
            connection.execute("PRAGMA foreign_keys = ON")
            return connection
        except (OSError, sqlite3.Error):
            raise TaskInboxError("database_unavailable") from None

    def _ensure_schema(self, connection: sqlite3.Connection) -> None:
        try:
            check = connection.execute("PRAGMA quick_check").fetchone()
            if not check or check[0] != "ok":
                raise TaskInboxError("database_corrupt")
            tables = {
                row[0] for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                )
            }
            expected = {"task_proposals", "task_events"}
            if not tables:
                connection.execute("""CREATE TABLE task_proposals (
                    task_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    payload_hash TEXT NOT NULL,
                    source TEXT NOT NULL CHECK(source = 'manual'),
                    action TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    request_note TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN
                      ('pending_approval','approved','rejected','cancelled')),
                    created_at TEXT NOT NULL,
                    reviewed_at TEXT,
                    reviewed_by TEXT,
                    review_note TEXT
                )""")
                connection.execute("""CREATE TABLE task_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    note TEXT NOT NULL,
                    FOREIGN KEY(task_id) REFERENCES task_proposals(task_id)
                )""")
            elif tables != expected:
                raise TaskInboxError("database_schema_unrecognized")
            else:
                task_columns = {
                    row[1] for row in connection.execute("PRAGMA table_info(task_proposals)")
                }
                event_columns = {
                    row[1] for row in connection.execute("PRAGMA table_info(task_events)")
                }
                if not self.TASK_COLUMNS.issubset(task_columns) or not self.EVENT_COLUMNS.issubset(event_columns):
                    raise TaskInboxError("database_schema_incomplete")
                triggers = {
                    row[0] for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='trigger'"
                    )
                }
                if not {"task_events_no_update", "task_events_no_delete"}.issubset(triggers):
                    raise TaskInboxError("database_schema_incomplete")

            connection.execute("""CREATE TRIGGER IF NOT EXISTS task_events_no_update
                BEFORE UPDATE ON task_events
                BEGIN SELECT RAISE(ABORT, 'task events are append-only'); END""")
            connection.execute("""CREATE TRIGGER IF NOT EXISTS task_events_no_delete
                BEFORE DELETE ON task_events
                BEGIN SELECT RAISE(ABORT, 'task events are append-only'); END""")
        except TaskInboxError:
            raise
        except sqlite3.DatabaseError:
            raise TaskInboxError("database_corrupt") from None
        except sqlite3.Error:
            raise TaskInboxError("database_unavailable") from None

    def _ensure_read_schema(self, connection: sqlite3.Connection) -> None:
        try:
            check = connection.execute("PRAGMA quick_check").fetchone()
            if not check or check[0] != "ok":
                raise TaskInboxError("database_corrupt")
            tables = {
                row[0] for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                )
            }
            if tables != {"task_proposals", "task_events"}:
                raise TaskInboxError("database_schema_unrecognized")
            task_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(task_proposals)")
            }
            event_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(task_events)")
            }
            if not self.TASK_COLUMNS.issubset(task_columns) or not self.EVENT_COLUMNS.issubset(event_columns):
                raise TaskInboxError("database_schema_incomplete")
            triggers = {
                row[0] for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger'"
                )
            }
            if not {"task_events_no_update", "task_events_no_delete"}.issubset(triggers):
                raise TaskInboxError("database_schema_incomplete")
        except TaskInboxError:
            raise
        except sqlite3.DatabaseError:
            raise TaskInboxError("database_corrupt") from None
        except sqlite3.Error:
            raise TaskInboxError("database_unavailable") from None

    @staticmethod
    def _append_event(connection: sqlite3.Connection, task_id: str, event_type: str,
                      occurred_at: str, note: str) -> None:
        connection.execute(
            """INSERT INTO task_events(task_id,event_type,actor,occurred_at,note)
               VALUES(?,?,'local_user',?,?)""",
            (task_id, event_type, occurred_at, note),
        )

    @staticmethod
    def _from_row(row: tuple[object, ...]) -> dict[str, object]:
        try:
            arguments = json.loads(str(row[5]))
        except (TypeError, ValueError):
            raise TaskInboxError("database_corrupt") from None
        if not isinstance(arguments, dict):
            raise TaskInboxError("database_corrupt")
        return {
            "task_id": row[0], "idempotency_key": row[1], "source": row[2],
            "action": row[3], "request_note": row[4], "arguments": arguments,
            "status": row[6], "created_at": row[7], "reviewed_at": row[8],
            "reviewed_by": row[9], "review_note": row[10],
        }

    def enqueue(self, raw_payload: object, *, now: dt.datetime | None = None) -> dict[str, object]:
        payload = validate_task_payload(raw_payload)
        canonical = _canonical_json(payload)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        occurred_at = _timestamp(now)
        connection = self._connect()
        try:
            self._ensure_schema(connection)
            existing = connection.execute(
                "SELECT task_id,payload_hash,status FROM task_proposals WHERE idempotency_key=?",
                (payload["idempotency_key"],),
            ).fetchone()
            if existing:
                if existing[1] != digest:
                    raise TaskInboxError("idempotency_conflict")
                return {
                    "task_id": existing[0], "status": existing[2],
                    "duplicate": True, "execution_supported": False,
                }
            task_id = uuid.uuid4().hex
            with connection:
                connection.execute(
                    """INSERT INTO task_proposals(
                       task_id,idempotency_key,payload_hash,source,action,arguments_json,
                       request_note,status,created_at,reviewed_at,reviewed_by,review_note
                       ) VALUES(?,?,?,?,?,?,?,'pending_approval',?,NULL,NULL,NULL)""",
                    (
                        task_id, payload["idempotency_key"], digest, payload["source"],
                        payload["action"], _canonical_json(payload["arguments"]),
                        payload["request_note"], occurred_at,
                    ),
                )
                self._append_event(
                    connection, task_id, "submitted", occurred_at,
                    "Task proposal recorded; no execution was started.",
                )
            return {
                "task_id": task_id, "status": "pending_approval",
                "duplicate": False, "execution_supported": False,
            }
        except TaskInboxError:
            raise
        except sqlite3.IntegrityError:
            raise TaskInboxError("idempotency_conflict") from None
        except sqlite3.Error:
            raise TaskInboxError("database_unavailable") from None
        finally:
            connection.close()

    def list_tasks(self, *, status: str = "all", limit: int = MAX_TASK_LIST_LIMIT) -> list[dict[str, object]]:
        if status != "all" and status not in TASK_STATUSES:
            raise TaskInboxError("invalid_payload")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_TASK_LIST_LIMIT:
            raise TaskInboxError("invalid_payload")
        if not self.database_path.is_file():
            return []
        connection = self._connect(read_only=True)
        try:
            self._ensure_read_schema(connection)
            sql = """SELECT task_id,idempotency_key,source,action,request_note,arguments_json,
                     status,created_at,reviewed_at,reviewed_by,review_note FROM task_proposals"""
            if status != "all":
                rows = connection.execute(
                    sql + " WHERE status=? ORDER BY created_at DESC,task_id DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    sql + " ORDER BY created_at DESC,task_id DESC LIMIT ?", (limit,)
                ).fetchall()
            return [self._from_row(row) for row in rows]
        except TaskInboxError:
            raise
        except sqlite3.Error:
            raise TaskInboxError("database_unavailable") from None
        finally:
            connection.close()

    def review(self, task_id: str, *, decision: str, note: str = "",
               now: dt.datetime | None = None) -> dict[str, object]:
        if TASK_ID_RE.fullmatch(task_id or "") is None:
            raise TaskInboxError("invalid_task_id")
        if not self.database_path.is_file():
            raise TaskInboxError("task_not_found")
        if decision not in {"approved", "rejected"}:
            raise TaskInboxError("invalid_transition")
        note = _validate_note(note)
        occurred_at = _timestamp(now)
        connection = self._connect()
        try:
            self._ensure_schema(connection)
            row = connection.execute(
                "SELECT status FROM task_proposals WHERE task_id=?", (task_id,)
            ).fetchone()
            if row is None:
                raise TaskInboxError("task_not_found")
            if row[0] != "pending_approval":
                raise TaskInboxError("invalid_transition")
            with connection:
                cursor = connection.execute(
                    """UPDATE task_proposals SET status=?,reviewed_at=?,
                       reviewed_by='local_user',review_note=?
                       WHERE task_id=? AND status='pending_approval'""",
                    (decision, occurred_at, note, task_id),
                )
                if cursor.rowcount != 1:
                    raise TaskInboxError("invalid_transition")
                self._append_event(
                    connection, task_id, decision, occurred_at,
                    note or "Human review recorded; execution remains unsupported.",
                )
            return {
                "task_id": task_id, "status": decision, "reviewed_at": occurred_at,
                "execution_started": False, "execution_supported": False,
            }
        except TaskInboxError:
            raise
        except sqlite3.Error:
            raise TaskInboxError("database_unavailable") from None
        finally:
            connection.close()

    def cancel(self, task_id: str, *, now: dt.datetime | None = None) -> dict[str, object]:
        if TASK_ID_RE.fullmatch(task_id or "") is None:
            raise TaskInboxError("invalid_task_id")
        if not self.database_path.is_file():
            raise TaskInboxError("task_not_found")
        occurred_at = _timestamp(now)
        connection = self._connect()
        try:
            self._ensure_schema(connection)
            row = connection.execute(
                "SELECT status FROM task_proposals WHERE task_id=?", (task_id,)
            ).fetchone()
            if row is None:
                raise TaskInboxError("task_not_found")
            if row[0] not in {"pending_approval", "approved"}:
                raise TaskInboxError("invalid_transition")
            with connection:
                cursor = connection.execute(
                    """UPDATE task_proposals SET status='cancelled',reviewed_at=?,
                       reviewed_by='local_user',
                       review_note='Cancelled by explicit local user command.'
                       WHERE task_id=? AND status IN ('pending_approval','approved')""",
                    (occurred_at, task_id),
                )
                if cursor.rowcount != 1:
                    raise TaskInboxError("invalid_transition")
                self._append_event(
                    connection, task_id, "cancelled", occurred_at,
                    "Cancelled by explicit local user command; nothing was executed.",
                )
            return {
                "task_id": task_id, "status": "cancelled",
                "execution_started": False, "execution_supported": False,
            }
        except TaskInboxError:
            raise
        except sqlite3.Error:
            raise TaskInboxError("database_unavailable") from None
        finally:
            connection.close()

    def get_task(self, task_id: str) -> dict[str, object] | None:
        """Read one task proposal without creating or modifying the inbox database."""
        if TASK_ID_RE.fullmatch(task_id or "") is None:
            raise TaskInboxError("invalid_task_id")
        if not self.database_path.is_file():
            return None
        connection = self._connect(read_only=True)
        try:
            self._ensure_read_schema(connection)
            row = connection.execute(
                """SELECT task_id,idempotency_key,source,action,request_note,arguments_json,
                          status,created_at,reviewed_at,reviewed_by,review_note
                   FROM task_proposals WHERE task_id=?""",
                (task_id,),
            ).fetchone()
            return self._from_row(row) if row is not None else None
        except TaskInboxError:
            raise
        except sqlite3.Error:
            raise TaskInboxError("database_unavailable") from None
        finally:
            connection.close()

    def list_events(self, task_id: str) -> list[dict[str, object]]:
        if TASK_ID_RE.fullmatch(task_id or "") is None:
            raise TaskInboxError("invalid_task_id")
        if not self.database_path.is_file():
            raise TaskInboxError("task_not_found")
        connection = self._connect(read_only=True)
        try:
            self._ensure_read_schema(connection)
            rows = connection.execute(
                """SELECT event_id,event_type,actor,occurred_at,note FROM task_events
                   WHERE task_id=? ORDER BY event_id""", (task_id,)
            ).fetchall()
            if not rows:
                raise TaskInboxError("task_not_found")
            return [
                {"event_id": r[0], "event_type": r[1], "actor": r[2],
                 "occurred_at": r[3], "note": r[4]}
                for r in rows
            ]
        except TaskInboxError:
            raise
        except sqlite3.Error:
            raise TaskInboxError("database_unavailable") from None
        finally:
            connection.close()
