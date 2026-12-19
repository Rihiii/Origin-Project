"""One-shot, read-only GitHub Actions monitor for ORIGIN."""

from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable, Iterable, Protocol, TextIO


OWNER = "Rihiii"
REPOSITORY = "Origin-Project"
API_URL = f"https://api.github.com/repos/{OWNER}/{REPOSITORY}/actions/runs?per_page=100"
USER_AGENT = "origin-autopilot-read-only-monitor/0.1"
CREDENTIAL_SOURCE_ENV = "ORIGIN_AUTOPILOT_CREDENTIAL_SOURCE"
TOKEN_ENV_NAMES = (
    "ORIGIN_AUTOPILOT_GITHUB_TOKEN",
    "GH_TOKEN",
    "GITHUB_TOKEN",
)
CREDENTIAL_SOURCES = ("github_cli", *TOKEN_ENV_NAMES)
SAFE_ERROR_CODES = frozenset(
    {
        "already_running",
        "auth_scope_unverified",
        "credential_source_unselected",
        "disallowed_endpoint",
        "forbidden",
        "http_error",
        "invalid_response",
        "local_database",
        "local_storage",
        "network_error",
        "not_found",
        "not_configured",
        "protocol_error",
        "rate_limited",
        "request_failed",
        "response_too_large",
        "server_error",
        "timeout",
        "unauthorized",
    }
)


class MonitorError(Exception):
    """An error safe to summarize without printing request or credential data."""

    def __init__(self, code: str, http_status: int | None = None) -> None:
        safe_code = (
            code if isinstance(code, str) and code in SAFE_ERROR_CODES else "request_failed"
        )
        super().__init__(safe_code)
        self.code = safe_code
        self.http_status = http_status


class AlreadyRunning(MonitorError):
    def __init__(self) -> None:
        super().__init__("already_running")


class _SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        # argparse's normal error includes the rejected argument, which could be a
        # secret accidentally supplied on the command line.
        raise ValueError("invalid_arguments")


@dataclass(frozen=True)
class MonitorConfig:
    api_url: str = API_URL
    timeout_seconds: float = 10.0
    max_retries: int = 3
    max_runtime_seconds: float = 60.0
    max_retry_delay_seconds: float = 8.0
    max_response_bytes: int = 4 * 1024 * 1024


@dataclass(frozen=True)
class Credential:
    status: str
    token: str | None = field(default=None, repr=False)
    source: str | None = None


@dataclass(frozen=True)
class WorkflowRun:
    run_id: int
    workflow_name: str
    run_number: int | None
    status: str
    conclusion: str | None
    html_url: str | None
    updated_at: str | None


@dataclass(frozen=True)
class StoreSummary:
    new_runs: int
    duplicate_runs: int
    state_changes: int


class KaggleAdapter(Protocol):
    @property
    def status(self) -> str: ...


class NotConfiguredKaggleAdapter:
    """MVP placeholder. It deliberately makes no Kaggle requests."""

    @property
    def status(self) -> str:
        return "not_configured"


def resolve_credential(
    environ: dict[str, str] | os._Environ[str] | None = None,
    *,
    which: Callable[[str], str | None] = shutil.which,
    run_process: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> Credential:
    """Select one credential source, then fail closed without trusted scope proof.

    Selection is explicit because gh can itself consume GH_TOKEN/GITHUB_TOKEN. The
    subprocess has token variables removed, and an environment source is read only
    when its exact variable name is selected. There is no trusted scope verifier in
    this MVP, so a discovered token is never returned as usable.
    """
    env = os.environ if environ is None else environ
    source = env.get(CREDENTIAL_SOURCE_ENV, "").strip()
    if not source:
        if any(env.get(name, "").strip() for name in TOKEN_ENV_NAMES):
            return Credential(status="credential_source_unselected")
        return Credential(status="not_configured")
    if source not in CREDENTIAL_SOURCES:
        return Credential(status="credential_source_unselected")

    if source == "github_cli":
        gh = which("gh")
        if not gh:
            return Credential(status="not_configured", source=source)
        # gh honors GH_TOKEN/GITHUB_TOKEN from its environment. Remove all token
        # variables so an explicit CLI selection cannot silently use an env token.
        child_env = dict(env)
        for name in TOKEN_ENV_NAMES:
            child_env.pop(name, None)
        try:
            result = run_process(
                [gh, "auth", "token", "--hostname", "github.com"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
                env=child_env,
            )
        except (OSError, subprocess.SubprocessError):
            return Credential(status="not_configured", source=source)
        candidate = (result.stdout or "").strip() if result.returncode == 0 else ""
    else:
        candidate = env.get(source, "").strip()

    if not candidate:
        return Credential(status="not_configured", source=source)
    # Discard the candidate. No environment marker can prove least privilege.
    return Credential(status="auth_scope_unverified", source=source)


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _retry_after_seconds(header_value: str | None, now: dt.datetime) -> float | None:
    if not header_value:
        return None
    value = header_value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        retry_at = parsedate_to_datetime(value)
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=dt.timezone.utc)
        return max(0.0, (retry_at - now).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _error_code_for_status(status: int) -> str:
    if status == 401:
        return "unauthorized"
    if status == 403:
        return "forbidden"
    if status == 404:
        return "not_found"
    if status == 429:
        return "rate_limited"
    if status >= 500:
        return "server_error"
    return "http_error"


def validate_api_url(url: str) -> None:
    """Accept only the exact Actions run-list endpoint and its pagination query."""
    if not isinstance(url, str):
        raise MonitorError("disallowed_endpoint")
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
        query = urllib.parse.parse_qsl(
            parsed.query,
            keep_blank_values=True,
            strict_parsing=True,
        )
    except ValueError:
        raise MonitorError("disallowed_endpoint") from None
    if (
        parsed.scheme != "https"
        or parsed.hostname != "api.github.com"
        or port not in (None, 443)
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path != f"/repos/{OWNER}/{REPOSITORY}/actions/runs"
        or query != [("per_page", "100")]
        or parsed.fragment
    ):
        raise MonitorError("disallowed_endpoint")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Do not forward the bearer token if GitHub or a proxy returns a redirect."""

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


def _safe_urlopen(request: urllib.request.Request, *, timeout: float) -> object:
    validate_api_url(request.full_url)
    return urllib.request.build_opener(_NoRedirectHandler()).open(request, timeout=timeout)


class GitHubActionsClient:
    """The only network operation is GET of this repository's recent run list."""

    def __init__(
        self,
        token: str,
        *,
        config: MonitorConfig = MonitorConfig(),
        opener: Callable[..., object] = _safe_urlopen,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        utc_clock: Callable[[], dt.datetime] = _utc_now,
    ) -> None:
        self._token = token
        self._config = config
        self._opener = opener
        self._clock = clock
        self._sleeper = sleeper
        self._utc_clock = utc_clock

    def list_recent_runs(self, *, deadline: float | None = None) -> list[WorkflowRun]:
        validate_api_url(self._config.api_url)
        if deadline is None:
            deadline = self._clock() + self._config.max_runtime_seconds
        request = urllib.request.Request(
            self._config.api_url,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self._token}",
                "User-Agent": USER_AGENT,
                "X-GitHub-Api-Version": "2022-11-28",
            },
            method="GET",
        )

        for attempt in range(self._config.max_retries + 1):
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise MonitorError("timeout")
            request_timeout = min(self._config.timeout_seconds, remaining)
            try:
                response = self._opener(request, timeout=request_timeout)
                with response as opened:  # type: ignore[attr-defined]
                    status = opened.getcode()
                    if status != 200:
                        headers = opened.headers
                        rate_limited = self._is_rate_limited(status, headers)
                        error = MonitorError(
                            "rate_limited" if rate_limited else _error_code_for_status(status),
                            status,
                        )
                        if (rate_limited or self._should_retry(status)) and attempt < self._config.max_retries:
                            self._wait_before_retry(
                                headers, attempt, deadline, 429 if rate_limited else status
                            )
                            continue
                        raise error
                    payload = opened.read(self._config.max_response_bytes + 1)
                if self._clock() >= deadline:
                    raise MonitorError("timeout")
                if len(payload) > self._config.max_response_bytes:
                    raise MonitorError("response_too_large")
                runs = self._decode_runs(payload)
                if self._clock() >= deadline:
                    raise MonitorError("timeout")
                return runs
            except urllib.error.HTTPError as exc:
                status = exc.code
                headers = exc.headers or {}
                exc.close()
                rate_limited = self._is_rate_limited(status, headers)
                error = MonitorError(
                    "rate_limited" if rate_limited else _error_code_for_status(status), status
                )
                if (rate_limited or self._should_retry(status)) and attempt < self._config.max_retries:
                    self._wait_before_retry(
                        headers, attempt, deadline, 429 if rate_limited else status
                    )
                    continue
                raise error from None
            except (socket.timeout, TimeoutError):
                error = MonitorError("timeout")
                if attempt < self._config.max_retries and self._clock() < deadline:
                    self._wait_before_retry({}, attempt, deadline, None)
                    continue
                raise error from None
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                    error = MonitorError("timeout")
                else:
                    error = MonitorError("network_error")
                if attempt < self._config.max_retries and self._clock() < deadline:
                    self._wait_before_retry({}, attempt, deadline, None)
                    continue
                raise error from None
            except http.client.HTTPException:
                error = MonitorError("protocol_error")
                if attempt < self._config.max_retries and self._clock() < deadline:
                    self._wait_before_retry({}, attempt, deadline, None)
                    continue
                raise error from None
            except OSError:
                error = MonitorError("network_error")
                if attempt < self._config.max_retries and self._clock() < deadline:
                    self._wait_before_retry({}, attempt, deadline, None)
                    continue
                raise error from None
        raise MonitorError("request_failed")

    @staticmethod
    def _should_retry(status: int) -> bool:
        return status == 429 or status >= 500

    @staticmethod
    def _is_rate_limited(status: int, headers: object) -> bool:
        if status == 429:
            return True
        if status != 403:
            return False
        get = getattr(headers, "get", lambda _key, _default=None: None)
        remaining = get("X-RateLimit-Remaining")
        return get("Retry-After") is not None or str(remaining).strip() == "0"

    def _wait_before_retry(
        self,
        headers: object,
        attempt: int,
        deadline: float,
        status: int | None,
    ) -> None:
        get = getattr(headers, "get", lambda _key, _default=None: None)
        retry_after = _retry_after_seconds(get("Retry-After"), self._utc_clock())
        if retry_after is not None:
            delay = retry_after
            if delay > self._config.max_retry_delay_seconds:
                code = "rate_limited" if status == 429 else _error_code_for_status(status or 0)
                raise MonitorError(code, status)
        else:
            delay = min(0.5 * (2**attempt), self._config.max_retry_delay_seconds)
        if self._clock() + delay >= deadline:
            if status == 429:
                raise MonitorError("rate_limited", status)
            if status is not None:
                raise MonitorError(_error_code_for_status(status), status)
            raise MonitorError("timeout")
        self._sleeper(delay)

    @staticmethod
    def _decode_runs(payload: bytes) -> list[WorkflowRun]:
        try:
            document = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise MonitorError("invalid_response") from None
        if not isinstance(document, dict) or not isinstance(document.get("workflow_runs"), list):
            raise MonitorError("invalid_response")

        runs: list[WorkflowRun] = []
        for raw in document["workflow_runs"]:
            if not isinstance(raw, dict):
                raise MonitorError("invalid_response")
            try:
                run_id = int(raw["id"])
                if run_id <= 0:
                    raise ValueError
                status = raw["status"]
                if not isinstance(status, str) or not status:
                    raise ValueError
                run_number_value = raw.get("run_number")
                run_number = int(run_number_value) if run_number_value is not None else None
            except (KeyError, TypeError, ValueError):
                raise MonitorError("invalid_response") from None
            conclusion_value = raw.get("conclusion")
            name_value = raw.get("name")
            url_value = raw.get("html_url")
            updated_value = raw.get("updated_at")
            runs.append(
                WorkflowRun(
                    run_id=run_id,
                    workflow_name=name_value if isinstance(name_value, str) else "(unknown workflow)",
                    run_number=run_number,
                    status=status,
                    conclusion=conclusion_value if isinstance(conclusion_value, str) else None,
                    html_url=url_value if isinstance(url_value, str) else None,
                    updated_at=updated_value if isinstance(updated_value, str) else None,
                )
            )
        return runs


class SQLiteRunStore:
    """Stores run metadata and state transitions under the local user profile."""

    def __init__(self, database_path: Path, *, timeout_seconds: float = 5.0) -> None:
        if timeout_seconds < 0:
            raise ValueError("timeout_seconds must not be negative")
        self.database_path = Path(database_path)
        self.timeout_seconds = timeout_seconds

    def record_runs(
        self,
        runs: Iterable[WorkflowRun],
        *,
        observed_at: str | None = None,
    ) -> StoreSummary:
        timestamp = observed_at or _utc_now().isoformat(timespec="seconds")
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path, timeout=self.timeout_seconds)
        try:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS runs (
                    run_id INTEGER PRIMARY KEY,
                    workflow_name TEXT NOT NULL,
                    run_number INTEGER,
                    status TEXT NOT NULL,
                    conclusion TEXT,
                    html_url TEXT,
                    updated_at TEXT,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS run_state_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    conclusion TEXT,
                    observed_at TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES runs(run_id)
                )"""
            )
            new_runs = duplicate_runs = state_changes = 0
            with connection:
                for run in runs:
                    previous = connection.execute(
                        "SELECT status, conclusion FROM runs WHERE run_id = ?",
                        (run.run_id,),
                    ).fetchone()
                    if previous is None:
                        connection.execute(
                            """INSERT INTO runs (
                                run_id, workflow_name, run_number, status, conclusion,
                                html_url, updated_at, first_seen_at, last_seen_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                            (
                                run.run_id,
                                run.workflow_name,
                                run.run_number,
                                run.status,
                                run.conclusion,
                                run.html_url,
                                run.updated_at,
                                timestamp,
                                timestamp,
                            ),
                        )
                        connection.execute(
                            "INSERT INTO run_state_history (run_id, status, conclusion, observed_at) VALUES (?, ?, ?, ?)",
                            (run.run_id, run.status, run.conclusion, timestamp),
                        )
                        new_runs += 1
                    else:
                        duplicate_runs += 1
                        if previous != (run.status, run.conclusion):
                            connection.execute(
                                "INSERT INTO run_state_history (run_id, status, conclusion, observed_at) VALUES (?, ?, ?, ?)",
                                (run.run_id, run.status, run.conclusion, timestamp),
                            )
                            state_changes += 1
                        connection.execute(
                            """UPDATE runs SET workflow_name = ?, run_number = ?, status = ?,
                                conclusion = ?, html_url = ?, updated_at = ?, last_seen_at = ?
                                WHERE run_id = ?""",
                            (
                                run.workflow_name,
                                run.run_number,
                                run.status,
                                run.conclusion,
                                run.html_url,
                                run.updated_at,
                                timestamp,
                                run.run_id,
                            ),
                        )
            return StoreSummary(new_runs, duplicate_runs, state_changes)
        finally:
            connection.close()


def default_data_directory(environ: dict[str, str] | os._Environ[str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    local_app_data = env.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return Path(local_app_data) / "OriginAutoPilot"
    return Path.home() / "AppData" / "Local" / "OriginAutoPilot"


class SingleInstanceLock:
    """Cross-platform non-blocking file lock; the lock file stays outside the repo."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = Path(lock_path)
        self._file = None
        self._windows = os.name == "nt"

    def __enter__(self) -> "SingleInstanceLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.lock_path.open("a+b")
        try:
            self._file.seek(0, os.SEEK_END)
            if self._file.tell() == 0:
                self._file.write(b"0")
                self._file.flush()
            self._file.seek(0)
        except BaseException:
            self._file.close()
            self._file = None
            raise
        try:
            if self._windows:
                import msvcrt

                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError):
            self._file.close()
            self._file = None
            raise AlreadyRunning() from None
        except BaseException:
            self._file.close()
            self._file = None
            raise
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self._file is None:
            return
        try:
            self._file.seek(0)
            if self._windows:
                import msvcrt

                msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
        finally:
            self._file.close()
            self._file = None


def main(
    argv: list[str] | None = None,
    *,
    environ: dict[str, str] | os._Environ[str] | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    database_path: Path | None = None,
    client_factory: Callable[[str], GitHubActionsClient] = GitHubActionsClient,
) -> int:
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    parser = _SafeArgumentParser(description="One-shot, read-only ORIGIN Actions monitor")
    try:
        parser.parse_args(argv)
    except ValueError:
        print("Invalid command line; argument values omitted.", file=err)
        return 2
    env = os.environ if environ is None else environ
    try:
        credential = resolve_credential(env)
    except KeyboardInterrupt:
        print("Stopped safely.", file=out)
        return 130
    kaggle_status = NotConfiguredKaggleAdapter().status

    if credential.status == "not_configured":
        print(f"GitHub Actions: not_configured. Kaggle: {kaggle_status}.", file=out)
        return 0
    if credential.status != "configured" or credential.token is None:
        code = (
            credential.status
            if credential.status in SAFE_ERROR_CODES
            and credential.status != "not_configured"
            else "auth_scope_unverified"
        )
        print(f"GitHub Actions: {code}; no request was sent.", file=err)
        print(f"Kaggle: {kaggle_status}.", file=out)
        return 2

    db_path = database_path or default_data_directory(env) / "monitor.sqlite3"
    lock_path = db_path.with_name("monitor.lock")
    try:
        with SingleInstanceLock(lock_path):
            client = client_factory(credential.token)
            deadline = time.monotonic() + MonitorConfig().max_runtime_seconds
            runs = client.list_recent_runs(deadline=deadline)
            summary = SQLiteRunStore(db_path).record_runs(runs)
    except KeyboardInterrupt:
        print("Stopped safely.", file=out)
        return 130
    except AlreadyRunning:
        print("GitHub Actions: already_running; no request was sent.", file=err)
        return 3
    except MonitorError as exc:
        print(f"GitHub Actions: error ({exc.code}); no successful sync recorded.", file=err)
        return 2
    except sqlite3.Error:
        print("GitHub Actions: error (local_database); no successful sync recorded.", file=err)
        return 2
    except OSError:
        print("GitHub Actions: error (local_storage); no successful sync recorded.", file=err)
        return 2

    print(
        "GitHub Actions: ok "
        f"({len(runs)} runs; {summary.new_runs} new; {summary.duplicate_runs} duplicates; "
        f"{summary.state_changes} state changes). Kaggle: {kaggle_status}.",
        file=out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
