"""Fail-closed executor for a small allow-list of approved local tasks.

Execution is one-shot: a task can be claimed only once. The worker runs in a
separate Python process with a minimal environment, a one-use stdin capability,
a hard wall-clock timeout, STOP polling, and cancellation polling. No shell is used.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Mapping

from task_inbox import TASK_ID_RE, TaskInboxError, TaskInboxStore, validate_task_payload

SUPPORTED_EXECUTOR_ACTIONS = frozenset({
    "local_health_report",
    "local_database_audit",
    "local_monitor_diagnosis",
})
MAX_EXECUTION_RESULT_BYTES = 24 * 1024
MAX_WORKER_OUTPUT_BYTES = 32 * 1024
MAX_EXECUTION_SECONDS = 30.0
POLL_INTERVAL_SECONDS = 0.2
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "blocked", "timed_out", "cancelled"})


class TaskExecutionError(Exception):
    ALLOWED_CODES = frozenset({
        "invalid_task_id",
        "task_not_found",
        "task_not_approved",
        "action_not_supported",
        "already_executed",
        "blocked_by_safety_stop",
        "worker_token_invalid",
        "worker_token_consumed",
        "worker_failed",
        "worker_unavailable",
        "execution_database_unavailable",
        "execution_database_corrupt",
        "execution_database_schema_unrecognized",
        "execution_database_schema_incomplete",
        "execution_result_too_large",
        "task_state_unavailable",
    })

    def __init__(self, code: str) -> None:
        self.code = code if code in self.ALLOWED_CODES else "worker_failed"
        super().__init__(self.code)


def _timestamp(value: dt.datetime | None = None) -> str:
    current = value or dt.datetime.now(dt.timezone.utc)
    if current.tzinfo is None:
        raise TaskExecutionError("worker_failed")
    return current.astimezone(dt.timezone.utc).isoformat(timespec="seconds")


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _stop_engaged(stop_path: Path) -> bool:
    try:
        Path(stop_path).lstat()
        return True
    except FileNotFoundError:
        return False
    except OSError:
        # An unreadable or otherwise uninspectable stop path is engaged.
        return True


def _minimal_worker_environment(source: Mapping[str, str] | None = None) -> dict[str, str]:
    """Pass only OS variables needed to start Python and resolve local storage."""
    env = os.environ if source is None else source
    allowed = {
        "PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "TEMP", "TMP",
        "LOCALAPPDATA", "APPDATA", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "HOME",
        "PROGRAMDATA", "COMSPEC", "PROCESSOR_ARCHITECTURE",
        "NUMBER_OF_PROCESSORS",
    }
    return {
        key: value for key, value in env.items()
        if key.upper() in allowed and isinstance(value, str)
    }


class TaskExecutionStore:
    """Separate, append-only execution ledger; never mutates the approval inbox."""

    TABLES = frozenset({"task_executions", "task_execution_events"})
    EXECUTION_COLUMNS = frozenset({
        "task_id", "action", "status", "started_at", "finished_at",
        "worker_token_hash", "worker_started_at", "result_json",
        "error_code", "elapsed_ms",
    })
    EVENT_COLUMNS = frozenset({
        "event_id", "task_id", "event_type", "occurred_at", "note",
    })
    REQUIRED_TRIGGERS = frozenset({
        "task_execution_events_no_update",
        "task_execution_events_no_delete",
        "task_executions_no_delete",
        "task_executions_identity_immutable",
    })

    def __init__(self, database_path: Path, *, timeout_seconds: float = 5.0) -> None:
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or timeout_seconds < 0:
            raise ValueError("timeout_seconds must be non-negative")
        self.database_path = Path(database_path)
        self.timeout_seconds = float(timeout_seconds)

    def _connect(self, *, read_only: bool = False) -> sqlite3.Connection:
        try:
            if read_only:
                if not self.database_path.is_file():
                    raise FileNotFoundError
                uri = self.database_path.resolve().as_uri() + "?mode=ro"
                connection = sqlite3.connect(uri, uri=True, timeout=self.timeout_seconds)
            else:
                self.database_path.parent.mkdir(parents=True, exist_ok=True)
                connection = sqlite3.connect(self.database_path, timeout=self.timeout_seconds)
            connection.execute("PRAGMA foreign_keys = ON")
            return connection
        except (OSError, sqlite3.Error):
            raise TaskExecutionError("execution_database_unavailable") from None

    def _ensure_schema(self, connection: sqlite3.Connection) -> None:
        try:
            integrity = connection.execute("PRAGMA quick_check").fetchone()
            if not integrity or integrity[0] != "ok":
                raise TaskExecutionError("execution_database_corrupt")
            tables = {
                row[0] for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                )
            }
            if not tables:
                connection.executescript("""
                    CREATE TABLE task_executions (
                        task_id TEXT PRIMARY KEY,
                        action TEXT NOT NULL,
                        status TEXT NOT NULL CHECK(status IN
                          ('running','succeeded','failed','blocked','timed_out','cancelled')),
                        started_at TEXT NOT NULL,
                        finished_at TEXT,
                        worker_token_hash TEXT,
                        worker_started_at TEXT,
                        result_json TEXT,
                        error_code TEXT,
                        elapsed_ms INTEGER
                    );
                    CREATE TABLE task_execution_events (
                        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        task_id TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        occurred_at TEXT NOT NULL,
                        note TEXT NOT NULL,
                        FOREIGN KEY(task_id) REFERENCES task_executions(task_id)
                    );
                    CREATE TRIGGER task_execution_events_no_update
                    BEFORE UPDATE ON task_execution_events
                    BEGIN SELECT RAISE(ABORT, 'execution events are append-only'); END;
                    CREATE TRIGGER task_execution_events_no_delete
                    BEFORE DELETE ON task_execution_events
                    BEGIN SELECT RAISE(ABORT, 'execution events are append-only'); END;
                    CREATE TRIGGER task_executions_no_delete
                    BEFORE DELETE ON task_executions
                    BEGIN SELECT RAISE(ABORT, 'execution records cannot be deleted'); END;
                    CREATE TRIGGER task_executions_identity_immutable
                    BEFORE UPDATE OF task_id, action, started_at ON task_executions
                    BEGIN SELECT RAISE(ABORT, 'execution identity is immutable'); END;
                """)
            elif tables != self.TABLES:
                raise TaskExecutionError("execution_database_schema_unrecognized")
            else:
                execution_columns = {
                    row[1] for row in connection.execute("PRAGMA table_info(task_executions)")
                }
                event_columns = {
                    row[1] for row in connection.execute("PRAGMA table_info(task_execution_events)")
                }
                if not self.EXECUTION_COLUMNS.issubset(execution_columns) or not self.EVENT_COLUMNS.issubset(event_columns):
                    raise TaskExecutionError("execution_database_schema_incomplete")
                triggers = {
                    row[0] for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='trigger'"
                    )
                }
                if not self.REQUIRED_TRIGGERS.issubset(triggers):
                    raise TaskExecutionError("execution_database_schema_incomplete")
        except TaskExecutionError:
            raise
        except sqlite3.DatabaseError:
            raise TaskExecutionError("execution_database_corrupt") from None
        except sqlite3.Error:
            raise TaskExecutionError("execution_database_unavailable") from None

    def _ensure_read_schema(self, connection: sqlite3.Connection) -> None:
        self._ensure_schema(connection)

    @staticmethod
    def _append_event(
        connection: sqlite3.Connection,
        task_id: str,
        event_type: str,
        occurred_at: str,
        note: str,
    ) -> None:
        connection.execute(
            """INSERT INTO task_execution_events(task_id,event_type,occurred_at,note)
               VALUES(?,?,?,?)""",
            (task_id, event_type, occurred_at, note),
        )

    def begin(self, task_id: str, action: str, *, now: dt.datetime | None = None) -> str:
        if TASK_ID_RE.fullmatch(task_id or "") is None:
            raise TaskExecutionError("invalid_task_id")
        if action not in SUPPORTED_EXECUTOR_ACTIONS:
            raise TaskExecutionError("action_not_supported")
        token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode("ascii")).hexdigest()
        occurred_at = _timestamp(now)
        connection = self._connect()
        try:
            self._ensure_schema(connection)
            connection.commit()
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT status FROM task_executions WHERE task_id=?", (task_id,)
            ).fetchone()
            if existing is not None:
                raise TaskExecutionError("already_executed")
            connection.execute(
                """INSERT INTO task_executions(
                    task_id,action,status,started_at,finished_at,worker_token_hash,
                    worker_started_at,result_json,error_code,elapsed_ms
                ) VALUES(?,?,'running',?,NULL,?,NULL,NULL,NULL,NULL)""",
                (task_id, action, occurred_at, token_hash),
            )
            self._append_event(
                connection, task_id, "execution_claimed", occurred_at,
                "Approved task claimed once; execution is isolated in a fixed worker.",
            )
            connection.commit()
            return token
        except TaskExecutionError:
            connection.rollback()
            raise
        except sqlite3.Error:
            connection.rollback()
            raise TaskExecutionError("execution_database_unavailable") from None
        finally:
            connection.close()

    def consume_worker_token(
        self, task_id: str, token: str, *, now: dt.datetime | None = None
    ) -> str:
        if TASK_ID_RE.fullmatch(task_id or "") is None:
            raise TaskExecutionError("invalid_task_id")
        if not isinstance(token, str) or re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token) is None:
            raise TaskExecutionError("worker_token_invalid")
        occurred_at = _timestamp(now)
        supplied_hash = hashlib.sha256(token.encode("ascii", errors="ignore")).hexdigest()
        connection = self._connect()
        try:
            self._ensure_schema(connection)
            connection.commit()
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """SELECT action,status,worker_token_hash,worker_started_at
                   FROM task_executions WHERE task_id=?""",
                (task_id,),
            ).fetchone()
            if row is None or row[1] != "running" or row[2] is None:
                raise TaskExecutionError("worker_token_consumed")
            if not hmac.compare_digest(str(row[2]), supplied_hash):
                raise TaskExecutionError("worker_token_invalid")
            if row[3] is not None:
                raise TaskExecutionError("worker_token_consumed")
            cursor = connection.execute(
                """UPDATE task_executions SET worker_token_hash=NULL,worker_started_at=?
                   WHERE task_id=? AND status='running' AND worker_token_hash=?""",
                (occurred_at, task_id, row[2]),
            )
            if cursor.rowcount != 1:
                raise TaskExecutionError("worker_token_consumed")
            self._append_event(
                connection, task_id, "worker_started", occurred_at,
                "One-use worker capability consumed.",
            )
            connection.commit()
            return str(row[0])
        except TaskExecutionError:
            connection.rollback()
            raise
        except sqlite3.Error:
            connection.rollback()
            raise TaskExecutionError("execution_database_unavailable") from None
        finally:
            connection.close()

    def finish(
        self,
        task_id: str,
        status: str,
        *,
        elapsed_ms: int,
        result: dict[str, object] | None = None,
        error_code: str | None = None,
        now: dt.datetime | None = None,
    ) -> dict[str, object]:
        if status not in TERMINAL_STATUSES:
            raise TaskExecutionError("worker_failed")
        if isinstance(elapsed_ms, bool) or not isinstance(elapsed_ms, int) or elapsed_ms < 0:
            raise TaskExecutionError("worker_failed")
        result_json = None
        if result is not None:
            if not isinstance(result, dict):
                raise TaskExecutionError("worker_failed")
            result_json = _canonical_json(result)
            if len(result_json.encode("utf-8")) > MAX_EXECUTION_RESULT_BYTES:
                raise TaskExecutionError("execution_result_too_large")
        occurred_at = _timestamp(now)
        event_type = {
            "succeeded": "execution_succeeded",
            "failed": "execution_failed",
            "blocked": "execution_blocked",
            "timed_out": "execution_timed_out",
            "cancelled": "execution_cancelled",
        }[status]
        safe_error = error_code if error_code in {
            "worker_failed", "worker_unavailable", "blocked_by_safety_stop",
            "task_cancelled", "worker_timeout", "task_state_unavailable",
        } else None
        note = {
            "succeeded": "Fixed local task completed.",
            "failed": "Fixed local task failed; no automatic retry was attempted.",
            "blocked": "Task was blocked before or during execution.",
            "timed_out": "Worker exceeded the hard execution deadline and was terminated.",
            "cancelled": "Worker was terminated after explicit task cancellation.",
        }[status]
        connection = self._connect()
        try:
            self._ensure_schema(connection)
            connection.commit()
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute(
                """UPDATE task_executions
                   SET status=?,finished_at=?,worker_token_hash=NULL,result_json=?,
                       error_code=?,elapsed_ms=?
                   WHERE task_id=? AND status='running'""",
                (status, occurred_at, result_json, safe_error, elapsed_ms, task_id),
            )
            if cursor.rowcount != 1:
                raise TaskExecutionError("already_executed")
            self._append_event(connection, task_id, event_type, occurred_at, note)
            connection.commit()
        except TaskExecutionError:
            connection.rollback()
            raise
        except sqlite3.Error:
            connection.rollback()
            raise TaskExecutionError("execution_database_unavailable") from None
        finally:
            connection.close()
        record = self.get_record(task_id)
        if record is None:
            raise TaskExecutionError("execution_database_unavailable")
        return record

    def get_record(self, task_id: str) -> dict[str, object] | None:
        if TASK_ID_RE.fullmatch(task_id or "") is None:
            raise TaskExecutionError("invalid_task_id")
        if not self.database_path.is_file():
            return None
        connection = self._connect(read_only=True)
        try:
            self._ensure_read_schema(connection)
            row = connection.execute(
                """SELECT task_id,action,status,started_at,finished_at,
                          worker_started_at,result_json,error_code,elapsed_ms
                   FROM task_executions WHERE task_id=?""",
                (task_id,),
            ).fetchone()
            if row is None:
                return None
            result = None
            if row[6] is not None:
                try:
                    result = json.loads(str(row[6]))
                except (TypeError, ValueError):
                    raise TaskExecutionError("execution_database_corrupt") from None
                if not isinstance(result, dict):
                    raise TaskExecutionError("execution_database_corrupt")
            return {
                "task_id": row[0], "action": row[1], "status": row[2],
                "started_at": row[3], "finished_at": row[4],
                "worker_started_at": row[5], "result": result,
                "error_code": row[7], "elapsed_ms": row[8],
                "automatic_retry": False,
            }
        except TaskExecutionError:
            raise
        except sqlite3.DatabaseError:
            raise TaskExecutionError("execution_database_corrupt") from None
        except sqlite3.Error:
            raise TaskExecutionError("execution_database_unavailable") from None
        finally:
            connection.close()

    def list_events(self, task_id: str) -> list[dict[str, object]]:
        if TASK_ID_RE.fullmatch(task_id or "") is None:
            raise TaskExecutionError("invalid_task_id")
        if not self.database_path.is_file():
            return []
        connection = self._connect(read_only=True)
        try:
            self._ensure_read_schema(connection)
            rows = connection.execute(
                """SELECT event_id,event_type,occurred_at,note
                   FROM task_execution_events WHERE task_id=? ORDER BY event_id""",
                (task_id,),
            ).fetchall()
            return [
                {"event_id": row[0], "event_type": row[1],
                 "occurred_at": row[2], "note": row[3]}
                for row in rows
            ]
        except TaskExecutionError:
            raise
        except sqlite3.Error:
            raise TaskExecutionError("execution_database_unavailable") from None
        finally:
            connection.close()


def _validate_approved_task(inbox: TaskInboxStore, task_id: str) -> dict[str, object]:
    try:
        task = inbox.get_task(task_id)
    except TaskInboxError as exc:
        raise TaskExecutionError("task_not_found" if exc.code == "task_not_found" else "task_state_unavailable") from None
    if task is None:
        raise TaskExecutionError("task_not_found")
    if task.get("status") != "approved":
        raise TaskExecutionError("task_not_approved")
    action = task.get("action")
    if action not in SUPPORTED_EXECUTOR_ACTIONS:
        raise TaskExecutionError("action_not_supported")
    try:
        validate_task_payload({
            "schema_version": 1,
            "idempotency_key": task.get("idempotency_key"),
            "source": task.get("source"),
            "action": action,
            "arguments": task.get("arguments"),
            "request_note": task.get("request_note", ""),
        })
    except TaskInboxError:
        raise TaskExecutionError("task_state_unavailable") from None
    return task


def consume_and_run_worker(
    task_id: str,
    token: str,
    *,
    inbox: TaskInboxStore,
    execution_store: TaskExecutionStore,
    stop_path: Path,
    dispatcher: Callable[[str, dict[str, object]], dict[str, object]],
    now: dt.datetime | None = None,
) -> dict[str, object]:
    """Worker entry point: consume its single-use capability, then dispatch one fixed action."""
    if _stop_engaged(stop_path):
        return {"worker_status": "blocked", "error_code": "blocked_by_safety_stop"}
    task = _validate_approved_task(inbox, task_id)
    action = str(task["action"])
    recorded_action = execution_store.consume_worker_token(task_id, token, now=now)
    if recorded_action != action:
        raise TaskExecutionError("task_state_unavailable")
    if _stop_engaged(stop_path):
        return {"worker_status": "blocked", "error_code": "blocked_by_safety_stop"}
    arguments = task.get("arguments")
    if not isinstance(arguments, dict):
        raise TaskExecutionError("task_state_unavailable")
    result = dispatcher(action, arguments)
    if not isinstance(result, dict):
        raise TaskExecutionError("worker_failed")
    encoded = _canonical_json(result)
    if len(encoded.encode("utf-8")) > MAX_EXECUTION_RESULT_BYTES:
        raise TaskExecutionError("execution_result_too_large")
    return {
        "worker_status": "completed",
        "task_id": task_id,
        "action": action,
        "result": result,
    }


def launch_task_worker(
    task_id: str,
    token: str,
    *,
    stop_path: Path,
    timeout_seconds: float = MAX_EXECUTION_SECONDS,
    script_path: Path,
    cancel_check: Callable[[], bool] | None = None,
    popen_factory: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
    monotonic_clock: Callable[[], float] = time.monotonic,
    environment: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Run only this program's hidden worker entry point; never invoke a shell."""
    if _stop_engaged(stop_path):
        return {"worker_status": "blocked", "error_code": "blocked_by_safety_stop"}
    try:
        timeout = float(timeout_seconds)
    except (TypeError, ValueError):
        return {"worker_status": "failed", "error_code": "worker_failed"}
    if timeout <= 0 or timeout > MAX_EXECUTION_SECONDS:
        return {"worker_status": "failed", "error_code": "worker_failed"}

    script = Path(script_path).resolve()
    command = [sys.executable, "-B", str(script), "--_task-worker", task_id]
    kwargs: dict[str, object] = {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.DEVNULL,
        "cwd": str(script.parent),
        "env": _minimal_worker_environment(environment),
        "shell": False,
    }
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        process = popen_factory(command, **kwargs)
    except (OSError, subprocess.SubprocessError):
        return {"worker_status": "failed", "error_code": "worker_unavailable"}

    deadline = monotonic_clock() + timeout
    first_communication = True
    token_bytes = token.encode("ascii")
    try:
        while True:
            if _stop_engaged(stop_path):
                process.terminate()
                try:
                    process.communicate(timeout=2.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                return {"worker_status": "blocked", "error_code": "blocked_by_safety_stop"}
            if cancel_check is not None:
                try:
                    still_approved = cancel_check()
                except Exception:
                    still_approved = False
                if not still_approved:
                    process.terminate()
                    try:
                        process.communicate(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.communicate()
                    return {"worker_status": "cancelled", "error_code": "task_cancelled"}
            remaining = deadline - monotonic_clock()
            if remaining <= 0:
                process.terminate()
                try:
                    process.communicate(timeout=2.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                return {"worker_status": "timed_out", "error_code": "worker_timeout"}
            try:
                output, _ = process.communicate(
                    input=token_bytes if first_communication else None,
                    timeout=min(POLL_INTERVAL_SECONDS, remaining),
                )
                break
            except subprocess.TimeoutExpired:
                first_communication = False
                continue
        if len(output or b"") > MAX_WORKER_OUTPUT_BYTES or process.returncode != 0:
            return {"worker_status": "failed", "error_code": "worker_failed"}
        try:
            payload = json.loads((output or b"").decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return {"worker_status": "failed", "error_code": "worker_failed"}
        if not isinstance(payload, dict) or payload.get("worker_status") not in {
            "completed", "blocked"
        }:
            return {"worker_status": "failed", "error_code": "worker_failed"}
        return payload
    except (OSError, subprocess.SubprocessError):
        try:
            process.kill()
            process.communicate()
        except Exception:
            pass
        return {"worker_status": "failed", "error_code": "worker_failed"}


def execute_approved_task(
    task_id: str,
    *,
    inbox: TaskInboxStore,
    execution_store: TaskExecutionStore,
    stop_path: Path,
    script_path: Path,
    timeout_seconds: float = MAX_EXECUTION_SECONDS,
    now: dt.datetime | None = None,
    monotonic_clock: Callable[[], float] = time.monotonic,
    worker_runner: Callable[..., dict[str, object]] | None = None,
    worker_environment: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Claim and execute one approved allow-listed task exactly once."""
    task = _validate_approved_task(inbox, task_id)
    if _stop_engaged(stop_path):
        raise TaskExecutionError("blocked_by_safety_stop")
    action = str(task["action"])
    token = execution_store.begin(task_id, action, now=now)
    started = monotonic_clock()

    def still_approved() -> bool:
        current = inbox.get_task(task_id)
        return current is not None and current.get("status") == "approved"

    runner = worker_runner or launch_task_worker
    try:
        if _stop_engaged(stop_path):
            outcome: dict[str, object] = {
                "worker_status": "blocked",
                "error_code": "blocked_by_safety_stop",
            }
        else:
            outcome = runner(
                task_id,
                token,
                stop_path=stop_path,
                timeout_seconds=timeout_seconds,
                script_path=script_path,
                cancel_check=still_approved,
                environment=worker_environment,
            )
    except Exception:
        outcome = {"worker_status": "failed", "error_code": "worker_failed"}

    elapsed_ms = max(0, int((monotonic_clock() - started) * 1000))
    worker_status = outcome.get("worker_status")
    if worker_status == "completed":
        status = "succeeded"
        result = outcome.get("result")
        if not isinstance(result, dict):
            status = "failed"
            result = None
        return execution_store.finish(
            task_id, status, elapsed_ms=elapsed_ms,
            result=result if isinstance(result, dict) else None,
            error_code=None if status == "succeeded" else "worker_failed",
            now=None,
        )
    mapping = {
        "blocked": ("blocked", "blocked_by_safety_stop"),
        "timed_out": ("timed_out", "worker_timeout"),
        "cancelled": ("cancelled", "task_cancelled"),
    }
    status, error_code = mapping.get(worker_status, ("failed", "worker_failed"))
    return execution_store.finish(
        task_id, status, elapsed_ms=elapsed_ms, error_code=error_code, now=None,
    )


__all__ = [
    "MAX_EXECUTION_RESULT_BYTES",
    "MAX_EXECUTION_SECONDS",
    "SUPPORTED_EXECUTOR_ACTIONS",
    "TaskExecutionError",
    "TaskExecutionStore",
    "consume_and_run_worker",
    "execute_approved_task",
    "launch_task_worker",
]
