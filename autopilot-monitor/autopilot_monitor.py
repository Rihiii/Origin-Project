"""One-shot, read-only GitHub Actions monitor for ORIGIN."""

from __future__ import annotations

import argparse
import base64
import ctypes
import datetime as dt
import http.client
import hashlib
import io
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Iterable, Protocol, TextIO
from ctypes import wintypes

from task_inbox import (
    MAX_TASK_PAYLOAD_BYTES,
    TaskInboxError,
    TaskInboxStore,
)
from task_executor import (
    TaskExecutionError,
    TaskExecutionStore,
    consume_and_run_worker,
    execute_approved_task,
)


OWNER = "Rihiii"
REPOSITORY = "Origin-Project"
EXPECTED_REPOSITORY_ID = 1489789064
SCHEDULE_INTERVAL_MINUTES = 15
TASK_SCHEDULER_NAME = "ORIGIN AutoPilot GitHub Actions Monitor 0.4"
API_URL = f"https://api.github.com/repos/{OWNER}/{REPOSITORY}/actions/runs?per_page=100"
USER_AGENT = "origin-autopilot-read-only-monitor/0.3"
CREDENTIAL_SOURCE_ENV = "ORIGIN_AUTOPILOT_CREDENTIAL_SOURCE"
APP_CLIENT_ID_ENV = "ORIGIN_AUTOPILOT_GITHUB_APP_CLIENT_ID"
REPOSITORY_ID_ENV = "ORIGIN_AUTOPILOT_GITHUB_REPOSITORY_ID"
PRIVATE_KEY_CREDENTIAL_TARGET = "OriginAutoPilot/GitHubApp/PrivateKey"
MAX_CREDENTIAL_BLOB_SIZE = 2560
APP_INSTALLATION_URL = f"https://api.github.com/repos/{OWNER}/{REPOSITORY}/installation"
APP_INSTALLATION_TOKEN_URL = "https://api.github.com/app/installations/{installation_id}/access_tokens"
RUN_JOBS_API_URL_TEMPLATE = (
    f"https://api.github.com/repos/{OWNER}/{REPOSITORY}/actions/runs/{{run_id}}/jobs?per_page=100"
)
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
        "credential_invalid",
        "credential_too_large",
        "credential_unavailable",
        "disallowed_endpoint",
        "forbidden",
        "http_error",
        "invalid_response",
        "invalid_app_config",
        "local_database",
        "local_storage",
        "network_error",
        "not_found",
        "not_configured",
        "protocol_error",
        "rate_limited",
        "redirect_rejected",
        "request_failed",
        "response_too_large",
        "scheduler_failed",
        "scheduler_unavailable",
        "server_error",
        "timeout",
        "unauthorized",
        "crypto_unavailable",
        "credential_store_failed",
        "run_not_found",
        "run_not_failed",
        "invalid_arguments",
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
class WorkflowStep:
    number: int
    name: str
    status: str
    conclusion: str | None


@dataclass(frozen=True)
class WorkflowJob:
    job_id: int
    name: str
    status: str
    conclusion: str | None
    started_at: str | None
    completed_at: str | None
    steps: tuple[WorkflowStep, ...]


@dataclass(frozen=True)
class RunTransition:
    run_id: int
    workflow_name: str
    previous_status: str
    previous_conclusion: str | None
    status: str
    conclusion: str | None
    outcome: str
    # Stable local outbox identity. It is included in future webhook payloads so
    # the receiver can deduplicate retries after an ambiguous network failure.
    event_id: int | None = None
    observed_at: str | None = None


def classify_workflow_run(run: WorkflowRun) -> str:
    """Return a conservative outcome label; unknown values are never success."""
    if run.status == "queued":
        return "queued"
    if run.status == "in_progress":
        return "in_progress"
    if run.status != "completed":
        return "unknown"
    if run.conclusion == "success":
        return "success"
    if run.conclusion == "failure" or run.conclusion in {
        "action_required",
        "startup_failure",
    }:
        return "failure"
    if run.conclusion == "cancelled":
        return "cancelled"
    if run.conclusion == "timed_out":
        return "timed_out"
    return "unknown"


@dataclass(frozen=True)
class StoreSummary:
    new_runs: int
    duplicate_runs: int
    state_changes: int
    transitions: tuple[RunTransition, ...] = ()


@dataclass(frozen=True)
class MuseNotificationSummary:
    status: str
    sent: int = 0
    not_configured: int = 0
    failed: int = 0


class MuseNotifier(Protocol):
    @property
    def status(self) -> str: ...

    def notify(self, transition: RunTransition) -> str: ...


class NotConfiguredMuseNotifier:
    """No external Muse endpoint is configured; this adapter never connects."""

    @property
    def status(self) -> str:
        return "not_configured"

    def notify(self, transition: RunTransition) -> str:
        del transition
        return "not_configured"


MAX_MUSE_NOTIFICATION_BATCH = 100
MUSE_NOTIFICATION_RETRY_BASE_SECONDS = 60
MUSE_NOTIFICATION_RETRY_MAX_SECONDS = 3600

MONITOR_STALE_AFTER = dt.timedelta(minutes=45)
RUN_UPDATE_STALE_AFTER = dt.timedelta(hours=2)
CONSECUTIVE_FAILURE_LIMIT = 3
OUTBOX_BACKLOG_WARNING_LIMIT = MAX_MUSE_NOTIFICATION_BATCH
OUTBOX_RETRY_FAILURE_WARNING_LIMIT = 5

DIAGNOSTIC_SEVERITY_BY_CODE = {
    "no_runs_recorded": "info",
    "monitor_observation_timestamp_invalid": "high",
    "monitor_observation_stale": "medium",
    "long_running_execution": "medium",
    "consecutive_workflow_failures": "high",
    "outbox_schema_incomplete": "high",
    "outbox_backlog_high": "medium",
    "outbox_retries_exhausting": "high",
}
DIAGNOSTIC_RECOMMENDATION_BY_CODE = {
    "no_runs_recorded": "Confirm the monitor has been configured and has completed its first successful observation.",
    "monitor_observation_timestamp_invalid": "Back up the local database, then inspect its observation timestamps. Do not repair the database automatically.",
    "monitor_observation_stale": "Check the Windows scheduled task and its last result, then run a read-only status check. Do not assume GitHub is unavailable.",
    "long_running_execution": "Open the listed workflow runs and inspect their latest job activity before considering any cancellation.",
    "consecutive_workflow_failures": "Review the listed run links, identify the earliest failing job step, fix the underlying cause, and validate with tests before any manual rerun.",
    "outbox_schema_incomplete": "Back up the local database and review the outbox schema. Do not migrate or delete data automatically.",
    "outbox_backlog_high": "Review pending event age and confirm the receiver specification and delivery configuration. Do not delete pending events.",
    "outbox_retries_exhausting": "Inspect the safe delivery error classification and receiver availability. Preserve event IDs and retry history.",
}
DIAGNOSTIC_SEVERITY_ORDER = {"none": 0, "info": 1, "low": 2, "medium": 3, "high": 4, "critical": 5}


SAFETY_STOP_FILENAME = "STOP"
READ_ONLY_ACTIONS = (
    "github_actions_read",
    "local_status",
    "local_audit",
    "local_diagnose",
    "github_failure_forensics",
    "local_health_report",
    "local_task_inbox_read",
)
APPROVAL_REQUIRED_ACTIONS = (
    "code_change",
    "git_commit_push",
    "training_start",
    "training_rerun",
    "workflow_dispatch",
    "workflow_rerun",
    "workflow_cancel",
    "local_health_history_append",
    "local_task_inbox_write",
    "artifact_delete",
    "checkpoint_overwrite",
    "production_deploy",
)
ACTION_POLICIES = MappingProxyType(
    {
        **{action: "allowed" for action in READ_ONLY_ACTIONS},
        **{action: "approval_required" for action in APPROVAL_REQUIRED_ACTIONS},
    }
)


class ApprovalProvider(Protocol):
    """A future action adapter must obtain an explicit human decision."""

    def approve(self, action: str) -> bool: ...


class DenyByDefaultApprovalProvider:
    """Safe default: no mutation is authorized without a real approval provider."""

    def approve(self, action: str) -> bool:
        del action
        return False


def authorize_action(
    action: str,
    *,
    approval_provider: ApprovalProvider | None = None,
) -> str:
    """Fail closed for unknown actions and require explicit approval for mutations."""
    if not isinstance(action, str) or action not in ACTION_POLICIES:
        return "denied"
    policy = ACTION_POLICIES[action]
    if policy == "allowed":
        return "allowed"
    if policy != "approval_required":
        return "denied"
    provider = (
        DenyByDefaultApprovalProvider()
        if approval_provider is None
        else approval_provider
    )
    try:
        approved = provider.approve(action)
    except Exception:
        return "approval_denied"
    if approved is True:
        return "approved"
    return "approval_required" if approval_provider is None else "approval_denied"


def dispatch_muse_notifications(
    transitions: Iterable[RunTransition],
    notifier: MuseNotifier,
    *,
    on_sent: Callable[[RunTransition], None] | None = None,
    on_failed: Callable[[RunTransition], None] | None = None,
) -> MuseNotificationSummary:
    pending = tuple(transitions)
    sent = not_configured = failed = 0
    for transition in pending:
        try:
            result = notifier.notify(transition)
        except Exception:
            result = "failed"
        if result == "sent":
            sent += 1
            if on_sent is not None:
                on_sent(transition)
        elif result == "not_configured":
            not_configured += 1
        else:
            failed += 1
            if on_failed is not None:
                on_failed(transition)
    try:
        notifier_status = notifier.status
    except Exception:
        notifier_status = "failed"
        if not pending:
            failed = 1
    if failed:
        status = "failed"
    elif sent:
        status = "sent"
    elif not_configured or notifier_status == "not_configured":
        status = "not_configured"
    else:
        status = notifier_status
    return MuseNotificationSummary(status, sent, not_configured, failed)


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
    if 300 <= status < 400:
        return "redirect_rejected"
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


def validate_run_jobs_api_url(url: str) -> None:
    """Accept only the fixed repository's jobs endpoint for one numeric run ID."""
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
    match = re.fullmatch(
        rf"/repos/{re.escape(OWNER)}/{re.escape(REPOSITORY)}/actions/runs/([1-9][0-9]*)/jobs",
        parsed.path,
    )
    if (
        parsed.scheme != "https"
        or parsed.hostname != "api.github.com"
        or port not in (None, 443)
        or parsed.username is not None
        or parsed.password is not None
        or match is None
        or query != [("per_page", "100")]
        or parsed.fragment
    ):
        raise MonitorError("disallowed_endpoint")


def validate_github_api_request(method: str, url: str) -> None:
    """Allow only the fixed App-auth and read-only Actions API endpoints."""
    if method == "GET" and url == APP_INSTALLATION_URL:
        return
    if method == "GET":
        try:
            validate_api_url(url)
        except MonitorError:
            validate_run_jobs_api_url(url)
        return
    if method != "POST" or not isinstance(url, str):
        raise MonitorError("disallowed_endpoint")
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except ValueError:
        raise MonitorError("disallowed_endpoint") from None
    if (
        parsed.scheme != "https"
        or parsed.hostname != "api.github.com"
        or port not in (None, 443)
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or not re.fullmatch(r"/app/installations/[1-9][0-9]*/access_tokens", parsed.path)
    ):
        raise MonitorError("disallowed_endpoint")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Do not forward the bearer token if GitHub or a proxy returns a redirect."""

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


def _safe_urlopen(request: urllib.request.Request, *, timeout: float) -> object:
    validate_github_api_request(request.get_method(), request.full_url)
    return urllib.request.build_opener(_NoRedirectHandler()).open(request, timeout=timeout)


class PrivateKeyStore(Protocol):
    def read_private_key(self) -> bytes | bytearray | None: ...

    def write_private_key(self, private_key: bytes | bytearray) -> None: ...


class _FileTime(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


class _CredentialW(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR),
        ("LastWritten", _FileTime),
        ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


class _WindowsCredentialApi:
    """Small CREDENTIALW wrapper. It never formats native errors or blob data."""

    CRED_TYPE_GENERIC = 1
    CRED_PERSIST_LOCAL_MACHINE = 2
    ERROR_NOT_FOUND = 1168

    def __init__(self) -> None:
        if os.name != "nt" or not hasattr(ctypes, "WinDLL"):
            raise MonitorError("credential_unavailable")
        try:
            self._advapi = ctypes.WinDLL("Advapi32.dll", use_last_error=True)
            self._read = self._advapi.CredReadW
            self._read.argtypes = [
                wintypes.LPCWSTR,
                wintypes.DWORD,
                wintypes.DWORD,
                ctypes.POINTER(ctypes.POINTER(_CredentialW)),
            ]
            self._read.restype = wintypes.BOOL
            self._write = self._advapi.CredWriteW
            self._write.argtypes = [ctypes.POINTER(_CredentialW), wintypes.DWORD]
            self._write.restype = wintypes.BOOL
            self._free = self._advapi.CredFree
            self._free.argtypes = [ctypes.c_void_p]
            self._free.restype = None
        except Exception:
            raise MonitorError("credential_unavailable") from None

    def read_generic(self, target: str) -> bytes | None:
        credential = ctypes.POINTER(_CredentialW)()
        if not self._read(target, self.CRED_TYPE_GENERIC, 0, ctypes.byref(credential)):
            if ctypes.get_last_error() == self.ERROR_NOT_FOUND:
                return None
            raise MonitorError("credential_unavailable")
        try:
            size = int(credential.contents.CredentialBlobSize)
            if size > MAX_CREDENTIAL_BLOB_SIZE:
                raise MonitorError("credential_too_large")
            if size == 0:
                return b""
            blob = credential.contents.CredentialBlob
            if not blob:
                raise MonitorError("credential_unavailable")
            return ctypes.string_at(blob, size)
        finally:
            self._free(credential)

    def write_generic(self, target: str, private_key: bytes | bytearray) -> None:
        blob = bytes(private_key)
        if not blob or len(blob) > MAX_CREDENTIAL_BLOB_SIZE:
            raise MonitorError(
                "credential_too_large" if len(blob) > MAX_CREDENTIAL_BLOB_SIZE else "credential_invalid"
            )
        native_blob = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
        credential = _CredentialW()
        credential.Type = self.CRED_TYPE_GENERIC
        credential.TargetName = target
        credential.CredentialBlobSize = len(blob)
        credential.CredentialBlob = ctypes.cast(
            native_blob, ctypes.POINTER(ctypes.c_ubyte)
        )
        credential.Persist = self.CRED_PERSIST_LOCAL_MACHINE
        if not self._write(ctypes.byref(credential), 0):
            raise MonitorError("credential_store_failed")


class WindowsCredentialManagerStore:
    """Stores only the App PEM in a per-user generic Windows credential."""

    CRED_TYPE_GENERIC = 1
    CRED_PERSIST_LOCAL_MACHINE = 2

    def __init__(self, *, api: object | None = None) -> None:
        self._api = _WindowsCredentialApi() if api is None else api

    def read_private_key(self) -> bytes | None:
        try:
            blob = self._api.read_generic(PRIVATE_KEY_CREDENTIAL_TARGET)  # type: ignore[attr-defined]
        except MonitorError:
            raise
        except Exception:
            raise MonitorError("credential_unavailable") from None
        if blob is None:
            return None
        try:
            size = len(blob)
        except Exception:
            raise MonitorError("credential_unavailable") from None
        if size > MAX_CREDENTIAL_BLOB_SIZE:
            raise MonitorError("credential_too_large")
        if not isinstance(blob, (bytes, bytearray)):
            raise MonitorError("credential_unavailable")
        return bytes(blob)

    def write_private_key(self, private_key: bytes | bytearray) -> None:
        if not isinstance(private_key, (bytes, bytearray)) or not private_key:
            raise MonitorError("credential_invalid")
        if len(private_key) > MAX_CREDENTIAL_BLOB_SIZE:
            raise MonitorError("credential_too_large")
        try:
            self._api.write_generic(  # type: ignore[attr-defined]
                PRIVATE_KEY_CREDENTIAL_TARGET, bytes(private_key)
            )
        except MonitorError:
            raise
        except Exception:
            raise MonitorError("credential_store_failed") from None


@dataclass(frozen=True)
class GitHubAppConfig:
    client_id: str
    repository_id: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.repository_id, bool)
            or not isinstance(self.repository_id, int)
            or self.repository_id != EXPECTED_REPOSITORY_ID
        ):
            raise MonitorError("invalid_app_config")

    @classmethod
    def from_environment(
        cls, environ: dict[str, str] | os._Environ[str]
    ) -> "GitHubAppConfig | None":
        client_id = environ.get(APP_CLIENT_ID_ENV, "").strip()
        repository_id_value = environ.get(REPOSITORY_ID_ENV, "")
        if not client_id and not repository_id_value:
            return None
        if (
            not client_id
            or len(client_id) > 256
            or any(ord(char) < 33 or ord(char) == 127 for char in client_id)
            or not repository_id_value.isascii()
            or not repository_id_value.isdecimal()
            or repository_id_value != str(EXPECTED_REPOSITORY_ID)
        ):
            raise MonitorError("invalid_app_config")
        return cls(client_id=client_id, repository_id=EXPECTED_REPOSITORY_ID)


@dataclass(frozen=True)
class InstallationToken:
    value: str = field(repr=False)
    expires_at: dt.datetime


class RS256Signer(Protocol):
    def sign_rs256(self, message: bytes) -> bytes: ...


class _CryptographyRS256Signer:
    def __init__(self, pem: bytes | bytearray) -> None:
        try:
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import padding, rsa
        except ImportError:
            raise MonitorError("crypto_unavailable") from None
        try:
            key = serialization.load_pem_private_key(bytes(pem), password=None)
            if not isinstance(key, rsa.RSAPrivateKey):
                raise ValueError
        except Exception:
            raise MonitorError("credential_invalid") from None
        self._key = key
        self._hashes = hashes
        self._padding = padding

    def sign_rs256(self, message: bytes) -> bytes:
        try:
            return self._key.sign(
                message,
                self._padding.PKCS1v15(),
                self._hashes.SHA256(),
            )
        except Exception:
            raise MonitorError("credential_invalid") from None


def _base64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def generate_app_jwt(client_id: str, signer: RS256Signer, *, now: int) -> str:
    """Build a short-lived RS256 App JWT without exposing it to logs."""
    if not client_id or now <= 0:
        raise MonitorError("invalid_app_config")
    header = _base64url(b'{"alg":"RS256","typ":"JWT"}')
    claims = {"iat": now - 60, "exp": now + 540, "iss": client_id}
    payload = _base64url(
        json.dumps(claims, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    unsigned = f"{header}.{payload}".encode("ascii")
    try:
        signature = signer.sign_rs256(unsigned)
    except MonitorError:
        raise
    except Exception:
        raise MonitorError("credential_invalid") from None
    if not isinstance(signature, bytes) or not signature:
        raise MonitorError("credential_invalid")
    return f"{header}.{payload}.{_base64url(signature)}"


def _safe_http_request(
    opener: Callable[..., object],
    *,
    method: str,
    url: str,
    bearer: str,
    body: dict[str, object] | None,
    timeout: float,
    expected_status: int,
) -> dict[str, object]:
    validate_github_api_request(method, url)
    if not _is_safe_bearer_value(bearer):
        raise MonitorError("credential_invalid")
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {bearer}",
        "User-Agent": "origin-autopilot-github-app-monitor/0.3",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body, separators=(",", ":")).encode("utf-8")
    try:
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        response = opener(request, timeout=timeout)
        with response as opened:  # type: ignore[attr-defined]
            status = opened.getcode()
            if status != expected_status:
                raise MonitorError(_error_code_for_status(status), status)
            raw = opened.read(MonitorConfig().max_response_bytes + 1)
            if not isinstance(raw, bytes):
                raise MonitorError("invalid_response")
    except urllib.error.HTTPError as exc:
        status = exc.code
        try:
            exc.close()
        except Exception:
            pass
        raise MonitorError(_error_code_for_status(status), status) from None
    except MonitorError:
        raise
    except (socket.timeout, TimeoutError):
        raise MonitorError("timeout") from None
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (socket.timeout, TimeoutError)):
            raise MonitorError("timeout") from None
        raise MonitorError("network_error") from None
    except http.client.HTTPException:
        raise MonitorError("protocol_error") from None
    except OSError:
        raise MonitorError("network_error") from None
    except Exception:
        # Never allow an HTTP adapter's exception text or response details to reach
        # the CLI, even if a platform-specific error type was not anticipated.
        raise MonitorError("request_failed") from None
    if len(raw) > MonitorConfig().max_response_bytes:
        raise MonitorError("response_too_large")
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise MonitorError("invalid_response") from None
    if not isinstance(document, dict):
        raise MonitorError("invalid_response")
    return document


def _is_safe_bearer_value(value: object) -> bool:
    """Check only HTTP header safety; token length and prefix remain opaque."""
    if not isinstance(value, str) or not value:
        return False
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        return False
    try:
        value.encode("latin-1")
    except UnicodeEncodeError:
        return False
    return True


def _validate_permission_map(permissions: object) -> None:
    if not isinstance(permissions, dict) or permissions.get("actions") != "read":
        raise MonitorError("auth_scope_unverified")
    for permission, level in permissions.items():
        if permission not in {"actions", "metadata"} or level != "read":
            raise MonitorError("auth_scope_unverified")


def _parse_expiry(value: object) -> dt.datetime:
    if not isinstance(value, str) or not value:
        raise MonitorError("auth_scope_unverified")
    try:
        normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
        expiry = dt.datetime.fromisoformat(normalized)
    except (TypeError, ValueError, OverflowError):
        raise MonitorError("auth_scope_unverified") from None
    if expiry.tzinfo is None:
        raise MonitorError("auth_scope_unverified")
    return expiry.astimezone(dt.timezone.utc)


class GitHubAppTokenProvider:
    """Mints narrowly scoped Installation tokens and keeps them only in memory."""

    REFRESH_MARGIN = dt.timedelta(minutes=5)
    MAX_TOKEN_LIFETIME = dt.timedelta(hours=1)
    EXPIRY_CLOCK_SKEW = dt.timedelta(minutes=5)

    def __init__(
        self,
        config: GitHubAppConfig,
        key_store: PrivateKeyStore,
        *,
        opener: Callable[..., object] = _safe_urlopen,
        signer_factory: Callable[[bytes | bytearray], RS256Signer] = _CryptographyRS256Signer,
        utc_clock: Callable[[], dt.datetime] = _utc_now,
        monotonic_clock: Callable[[], float] = time.monotonic,
        request_timeout_seconds: float = 5.0,
    ) -> None:
        self._config = config
        self._key_store = key_store
        self._opener = opener
        self._signer_factory = signer_factory
        self._utc_clock = utc_clock
        self._monotonic_clock = monotonic_clock
        self._request_timeout_seconds = request_timeout_seconds
        self._lock = threading.RLock()
        self._cached: InstallationToken | None = None

    def get_token(self, *, deadline: float | None = None) -> InstallationToken:
        with self._lock:
            now = self._now()
            if (
                self._cached is not None
                and self._cached.expires_at - now > self.REFRESH_MARGIN
            ):
                return self._cached
            self._cached = None
            signer = self._load_signer()
            jwt = generate_app_jwt(
                self._config.client_id,
                signer,
                now=int(now.timestamp()),
            )
            installation = _safe_http_request(
                self._opener,
                method="GET",
                url=APP_INSTALLATION_URL,
                bearer=jwt,
                body=None,
                timeout=self._timeout(deadline),
                expected_status=200,
            )
            installation_id = self._validate_installation(installation)
            url = APP_INSTALLATION_TOKEN_URL.format(installation_id=installation_id)
            issuance_started_at = self._now()
            issued = _safe_http_request(
                self._opener,
                method="POST",
                url=url,
                bearer=jwt,
                body={
                    "repository_ids": [EXPECTED_REPOSITORY_ID],
                    "permissions": {"actions": "read"},
                },
                timeout=self._timeout(deadline),
                expected_status=201,
            )
            token = self._validate_token(
                issued,
                now=self._now(),
                issuance_started_at=issuance_started_at,
            )
            self._cached = token
            return token

    def invalidate(self, token: InstallationToken | None = None) -> None:
        with self._lock:
            if token is None or self._cached == token:
                self._cached = None

    def _now(self) -> dt.datetime:
        now = self._utc_clock()
        if now.tzinfo is None:
            raise MonitorError("request_failed")
        return now.astimezone(dt.timezone.utc)

    def _timeout(self, deadline: float | None) -> float:
        timeout = self._request_timeout_seconds
        if deadline is not None:
            remaining = deadline - self._monotonic_clock()
            if remaining <= 0:
                raise MonitorError("timeout")
            timeout = min(timeout, remaining)
        return timeout

    def _load_signer(self) -> RS256Signer:
        try:
            private_key = self._key_store.read_private_key()
        except MonitorError:
            raise
        except Exception:
            raise MonitorError("credential_unavailable") from None
        if private_key is None:
            raise MonitorError("not_configured")
        if not isinstance(private_key, (bytes, bytearray)):
            raise MonitorError("credential_invalid")
        if len(private_key) > MAX_CREDENTIAL_BLOB_SIZE:
            raise MonitorError("credential_too_large")
        if not private_key:
            raise MonitorError("credential_invalid")
        key_buffer = bytearray(private_key)
        try:
            return self._signer_factory(key_buffer)
        except MonitorError:
            raise
        except Exception:
            raise MonitorError("credential_invalid") from None
        finally:
            for index in range(len(key_buffer)):
                key_buffer[index] = 0

    @staticmethod
    def _validate_installation(document: dict[str, object]) -> int:
        installation_id = document.get("id")
        account = document.get("account")
        if (
            isinstance(installation_id, bool)
            or not isinstance(installation_id, int)
            or installation_id <= 0
            or not isinstance(account, dict)
            or account.get("login") != OWNER
            or document.get("repository_selection") != "selected"
        ):
            raise MonitorError("auth_scope_unverified")
        _validate_permission_map(document.get("permissions"))
        return installation_id

    def _validate_token(
        self,
        document: dict[str, object],
        *,
        now: dt.datetime,
        issuance_started_at: dt.datetime,
    ) -> InstallationToken:
        token_value = document.get("token")
        expiry = _parse_expiry(document.get("expires_at"))
        repositories = document.get("repositories")
        if now.tzinfo is None or issuance_started_at.tzinfo is None:
            raise MonitorError("auth_scope_unverified")
        current_time = now.astimezone(dt.timezone.utc)
        issued_at = issuance_started_at.astimezone(dt.timezone.utc)
        if (
            not isinstance(token_value, str)
            or not token_value
            or not _is_safe_bearer_value(token_value)
            or expiry <= current_time + self.REFRESH_MARGIN
            or expiry > issued_at + self.MAX_TOKEN_LIFETIME + self.EXPIRY_CLOCK_SKEW
            or not isinstance(repositories, list)
            or len(repositories) != 1
        ):
            raise MonitorError("auth_scope_unverified")
        repository = repositories[0]
        repository_id = repository.get("id") if isinstance(repository, dict) else None
        if (
            not isinstance(repository, dict)
            or isinstance(repository_id, bool)
            or not isinstance(repository_id, int)
            or repository_id != EXPECTED_REPOSITORY_ID
            or repository.get("full_name") != f"{OWNER}/{REPOSITORY}"
        ):
            raise MonitorError("auth_scope_unverified")
        _validate_permission_map(document.get("permissions"))
        return InstallationToken(value=token_value, expires_at=expiry)


class GitHubActionsClient:
    """Read recent runs or one run's job metadata from the fixed repository."""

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
            except MonitorError:
                raise
            except urllib.error.HTTPError as exc:
                status = exc.code
                headers = exc.headers or {}
                try:
                    exc.close()
                except Exception:
                    pass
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
            except Exception:
                raise MonitorError("request_failed") from None
        raise MonitorError("request_failed")

    def get_run_jobs(
        self,
        run_id: int,
        *,
        deadline: float | None = None,
    ) -> tuple[int, tuple[WorkflowJob, ...]]:
        """Fetch bounded job/step metadata for one run; never fetch raw logs."""
        if (
            isinstance(run_id, bool)
            or not isinstance(run_id, int)
            or run_id <= 0
        ):
            raise MonitorError("invalid_arguments")
        if deadline is None:
            deadline = self._clock() + self._config.max_runtime_seconds
        remaining = deadline - self._clock()
        if remaining <= 0:
            raise MonitorError("timeout")
        url = RUN_JOBS_API_URL_TEMPLATE.format(run_id=run_id)
        document = _safe_http_request(
            self._opener,
            method="GET",
            url=url,
            bearer=self._token,
            body=None,
            timeout=min(self._config.timeout_seconds, remaining),
            expected_status=200,
        )
        if not isinstance(document.get("total_count"), int) or isinstance(
            document.get("total_count"), bool
        ):
            raise MonitorError("invalid_response")
        raw_jobs = document.get("jobs")
        if not isinstance(raw_jobs, list) or len(raw_jobs) > 100:
            raise MonitorError("invalid_response")

        jobs: list[WorkflowJob] = []
        for raw_job in raw_jobs:
            if not isinstance(raw_job, dict):
                raise MonitorError("invalid_response")
            job_id = raw_job.get("id")
            name = raw_job.get("name")
            status = raw_job.get("status")
            conclusion = raw_job.get("conclusion")
            started_at = raw_job.get("started_at")
            completed_at = raw_job.get("completed_at")
            raw_steps = raw_job.get("steps", [])
            if (
                isinstance(job_id, bool)
                or not isinstance(job_id, int)
                or job_id <= 0
                or not isinstance(name, str)
                or not name
                or not isinstance(status, str)
                or not status
                or (conclusion is not None and not isinstance(conclusion, str))
                or (started_at is not None and (
                    not isinstance(started_at, str) or len(started_at) > 64
                ))
                or (completed_at is not None and (
                    not isinstance(completed_at, str) or len(completed_at) > 64
                ))
                or not isinstance(raw_steps, list)
                or len(raw_steps) > 200
            ):
                raise MonitorError("invalid_response")

            steps: list[WorkflowStep] = []
            for raw_step in raw_steps:
                if not isinstance(raw_step, dict):
                    raise MonitorError("invalid_response")
                number = raw_step.get("number")
                step_name = raw_step.get("name")
                step_status = raw_step.get("status")
                step_conclusion = raw_step.get("conclusion")
                if (
                    isinstance(number, bool)
                    or not isinstance(number, int)
                    or number <= 0
                    or not isinstance(step_name, str)
                    or not step_name
                    or not isinstance(step_status, str)
                    or not step_status
                    or (
                        step_conclusion is not None
                        and not isinstance(step_conclusion, str)
                    )
                ):
                    raise MonitorError("invalid_response")
                # Step labels are metadata, not logs. Strip control characters and
                # cap lengths so repository-defined names cannot flood the report.
                safe_name = "".join(
                    char if ord(char) >= 32 and ord(char) != 127 else " "
                    for char in step_name
                )[:200]
                steps.append(
                    WorkflowStep(
                        number=number,
                        name=safe_name,
                        status=step_status[:32],
                        conclusion=(
                            step_conclusion[:32]
                            if isinstance(step_conclusion, str)
                            else None
                        ),
                    )
                )
            safe_job_name = "".join(
                char if ord(char) >= 32 and ord(char) != 127 else " "
                for char in name
            )[:200]
            jobs.append(
                WorkflowJob(
                    job_id=job_id,
                    name=safe_job_name,
                    status=status[:32],
                    conclusion=conclusion[:32] if isinstance(conclusion, str) else None,
                    started_at=started_at,
                    completed_at=completed_at,
                    steps=tuple(steps),
                )
            )
        total_count = document["total_count"]
        if total_count < len(jobs):
            raise MonitorError("invalid_response")
        return total_count, tuple(jobs)

    @staticmethod
    def _should_retry(status: int) -> bool:
        return status == 429 or status >= 500

    @staticmethod
    def _is_rate_limited(status: int, headers: object) -> bool:
        # A 403 can mean missing authorization. Never retry it, even if headers
        # resemble a rate limit; only explicit HTTP 429 responses are retryable.
        return status == 429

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


class GitHubAppActionsClient:
    """Retries one read request after 401 by replacing its in-memory token once."""

    def __init__(
        self,
        token_provider: GitHubAppTokenProvider,
        *,
        config: MonitorConfig = MonitorConfig(),
        opener: Callable[..., object] = _safe_urlopen,
        client_factory: Callable[[str], GitHubActionsClient] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        utc_clock: Callable[[], dt.datetime] = _utc_now,
    ) -> None:
        self._token_provider = token_provider
        self._config = config
        self._opener = opener
        self._client_factory = client_factory
        self._clock = clock
        self._sleeper = sleeper
        self._utc_clock = utc_clock

    def list_recent_runs(self, *, deadline: float | None = None) -> list[WorkflowRun]:
        if deadline is None:
            deadline = self._clock() + self._config.max_runtime_seconds
        for auth_attempt in range(2):
            token = self._token_provider.get_token(deadline=deadline)
            if self._client_factory is None:
                client = GitHubActionsClient(
                    token.value,
                    config=self._config,
                    opener=self._opener,
                    clock=self._clock,
                    sleeper=self._sleeper,
                    utc_clock=self._utc_clock,
                )
            else:
                client = self._client_factory(token.value)
            try:
                return client.list_recent_runs(deadline=deadline)
            except MonitorError as exc:
                if exc.code != "unauthorized" or auth_attempt == 1:
                    raise
                self._token_provider.invalidate(token)
        raise MonitorError("request_failed")

    def get_run_jobs(
        self,
        run_id: int,
        *,
        deadline: float | None = None,
    ) -> tuple[int, tuple[WorkflowJob, ...]]:
        """Fetch job metadata with the same one-time 401 token refresh policy."""
        if deadline is None:
            deadline = self._clock() + self._config.max_runtime_seconds
        for auth_attempt in range(2):
            token = self._token_provider.get_token(deadline=deadline)
            if self._client_factory is None:
                client = GitHubActionsClient(
                    token.value,
                    config=self._config,
                    opener=self._opener,
                    clock=self._clock,
                    sleeper=self._sleeper,
                    utc_clock=self._utc_clock,
                )
            else:
                client = self._client_factory(token.value)
            try:
                return client.get_run_jobs(run_id, deadline=deadline)
            except MonitorError as exc:
                if exc.code != "unauthorized" or auth_attempt == 1:
                    raise
                self._token_provider.invalidate(token)
        raise MonitorError("request_failed")


class SQLiteRunStore:
    """Stores run metadata and state transitions under the local user profile."""

    def __init__(self, database_path: Path, *, timeout_seconds: float = 5.0) -> None:
        if timeout_seconds < 0:
            raise ValueError("timeout_seconds must not be negative")
        self.database_path = Path(database_path)
        self.timeout_seconds = timeout_seconds

    def _ensure_schema(self, connection: sqlite3.Connection) -> None:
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
        connection.execute(
            """CREATE TABLE IF NOT EXISTS muse_notification_outbox (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                workflow_name TEXT NOT NULL,
                previous_status TEXT NOT NULL,
                previous_conclusion TEXT,
                status TEXT NOT NULL,
                conclusion TEXT,
                outcome TEXT NOT NULL,
                observed_at TEXT NOT NULL,
                delivery_status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (delivery_status IN ('pending', 'sent')),
                attempt_count INTEGER NOT NULL DEFAULT 0,
                next_attempt_at TEXT NOT NULL,
                last_attempt_at TEXT,
                last_error_code TEXT,
                sent_at TEXT,
                FOREIGN KEY(run_id) REFERENCES runs(run_id)
            )"""
        )
        connection.execute(
            """CREATE INDEX IF NOT EXISTS idx_muse_outbox_pending
               ON muse_notification_outbox(delivery_status, next_attempt_at, event_id)"""
        )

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
            self._ensure_schema(connection)
            new_runs = duplicate_runs = state_changes = 0
            transitions: list[RunTransition] = []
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
                            transition = RunTransition(
                                run_id=run.run_id,
                                workflow_name=run.workflow_name,
                                previous_status=previous[0],
                                previous_conclusion=previous[1],
                                status=run.status,
                                conclusion=run.conclusion,
                                outcome=classify_workflow_run(run),
                                observed_at=timestamp,
                            )
                            outbox_cursor = connection.execute(
                                """INSERT INTO muse_notification_outbox (
                                    run_id, workflow_name, previous_status,
                                    previous_conclusion, status, conclusion,
                                    outcome, observed_at, next_attempt_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                                (
                                    transition.run_id,
                                    transition.workflow_name,
                                    transition.previous_status,
                                    transition.previous_conclusion,
                                    transition.status,
                                    transition.conclusion,
                                    transition.outcome,
                                    timestamp,
                                    timestamp,
                                ),
                            )
                            transition = RunTransition(
                                run_id=transition.run_id,
                                workflow_name=transition.workflow_name,
                                previous_status=transition.previous_status,
                                previous_conclusion=transition.previous_conclusion,
                                status=transition.status,
                                conclusion=transition.conclusion,
                                outcome=transition.outcome,
                                event_id=int(outbox_cursor.lastrowid),
                                observed_at=timestamp,
                            )
                            transitions.append(transition)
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
            return StoreSummary(
                new_runs,
                duplicate_runs,
                state_changes,
                tuple(transitions),
            )
        finally:
            connection.close()

    def pending_notifications(
        self,
        *,
        limit: int = MAX_MUSE_NOTIFICATION_BATCH,
        now: dt.datetime | None = None,
    ) -> tuple[RunTransition, ...]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("notification limit must be between 1 and 1000")
        current = now or _utc_now()
        if current.tzinfo is None:
            raise ValueError("notification clock must be timezone-aware")
        current_text = current.astimezone(dt.timezone.utc).isoformat(timespec="seconds")
        if not self.database_path.exists():
            return ()
        connection = sqlite3.connect(self.database_path, timeout=self.timeout_seconds)
        try:
            self._ensure_schema(connection)
            rows = connection.execute(
                """SELECT event_id, run_id, workflow_name, previous_status,
                          previous_conclusion, status, conclusion, outcome, observed_at
                   FROM muse_notification_outbox
                   WHERE delivery_status = 'pending'
                     AND julianday(next_attempt_at) <= julianday(?)
                   ORDER BY event_id ASC LIMIT ?""",
                (current_text, limit),
            ).fetchall()
            return tuple(
                RunTransition(
                    run_id=row[1],
                    workflow_name=row[2],
                    previous_status=row[3],
                    previous_conclusion=row[4],
                    status=row[5],
                    conclusion=row[6],
                    outcome=row[7],
                    event_id=row[0],
                    observed_at=row[8],
                )
                for row in rows
            )
        finally:
            connection.close()

    def pending_notification_count(self) -> int:
        if not self.database_path.exists():
            return 0
        connection = sqlite3.connect(self.database_path, timeout=self.timeout_seconds)
        try:
            self._ensure_schema(connection)
            row = connection.execute(
                "SELECT COUNT(*) FROM muse_notification_outbox WHERE delivery_status = 'pending'"
            ).fetchone()
            return int(row[0])
        finally:
            connection.close()

    def mark_notification_sent(
        self, event_id: int, *, sent_at: dt.datetime | None = None
    ) -> bool:
        if isinstance(event_id, bool) or not isinstance(event_id, int) or event_id < 1:
            raise ValueError("event_id must be a positive integer")
        current = sent_at or _utc_now()
        if current.tzinfo is None:
            raise ValueError("sent_at must be timezone-aware")
        timestamp = current.astimezone(dt.timezone.utc).isoformat(timespec="seconds")
        connection = sqlite3.connect(self.database_path, timeout=self.timeout_seconds)
        try:
            with connection:
                cursor = connection.execute(
                    """UPDATE muse_notification_outbox
                       SET delivery_status = 'sent', sent_at = ?, last_attempt_at = ?,
                           last_error_code = NULL
                       WHERE event_id = ? AND delivery_status = 'pending'""",
                    (timestamp, timestamp, event_id),
                )
            return cursor.rowcount == 1
        finally:
            connection.close()

    def mark_notification_failed(
        self,
        event_id: int,
        *,
        attempted_at: dt.datetime | None = None,
    ) -> bool:
        if isinstance(event_id, bool) or not isinstance(event_id, int) or event_id < 1:
            raise ValueError("event_id must be a positive integer")
        current = attempted_at or _utc_now()
        if current.tzinfo is None:
            raise ValueError("attempted_at must be timezone-aware")
        current = current.astimezone(dt.timezone.utc)
        timestamp = current.isoformat(timespec="seconds")
        connection = sqlite3.connect(self.database_path, timeout=self.timeout_seconds)
        try:
            with connection:
                row = connection.execute(
                    """SELECT attempt_count FROM muse_notification_outbox
                       WHERE event_id = ? AND delivery_status = 'pending'""",
                    (event_id,),
                ).fetchone()
                if row is None:
                    return False
                attempt_count = int(row[0]) + 1
                exponent = min(attempt_count - 1, 10)
                delay = min(
                    MUSE_NOTIFICATION_RETRY_BASE_SECONDS * (2 ** exponent),
                    MUSE_NOTIFICATION_RETRY_MAX_SECONDS,
                )
                next_attempt = (current + dt.timedelta(seconds=delay)).isoformat(
                    timespec="seconds"
                )
                connection.execute(
                    """UPDATE muse_notification_outbox
                       SET attempt_count = ?, next_attempt_at = ?, last_attempt_at = ?,
                           last_error_code = 'delivery_failed'
                       WHERE event_id = ? AND delivery_status = 'pending'""",
                    (attempt_count, next_attempt, timestamp, event_id),
                )
            return True
        finally:
            connection.close()


def default_data_directory(environ: dict[str, str] | os._Environ[str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    local_app_data = env.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return Path(local_app_data) / "OriginAutoPilot"
    return Path.home() / "AppData" / "Local" / "OriginAutoPilot"


def safety_stop_is_engaged(stop_path: Path) -> bool:
    """Treat existing or uninspectable stop paths as engaged (fail closed)."""
    try:
        Path(stop_path).lstat()
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return True


def engage_safety_stop(stop_path: Path) -> bool:
    """Atomically create a persistent stop marker; never overwrite an existing entry."""
    path = Path(stop_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(
            str(path),
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as marker:
        marker.write("ORIGIN_AUTOPILOT_SAFETY_STOP_V1\n")
        marker.flush()
        os.fsync(marker.fileno())
    return True


def release_safety_stop(stop_path: Path) -> bool:
    """Remove only the explicit stop marker; no task or service is started."""
    try:
        Path(stop_path).unlink()
        return True
    except FileNotFoundError:
        return False


def print_safety_status(stop_path: Path, *, stdout: TextIO) -> int:
    engaged = safety_stop_is_engaged(stop_path)
    print(
        f"Safety stop switch: {'engaged' if engaged else 'released'}",
        file=stdout,
    )
    print(
        "GitHub monitor: blocked" if engaged else "GitHub monitor: permitted",
        file=stdout,
    )
    print("Read-only actions: " + ", ".join(READ_ONLY_ACTIONS), file=stdout)
    print(
        "Approval-required actions: " + ", ".join(APPROVAL_REQUIRED_ACTIONS),
        file=stdout,
    )
    print("Unknown actions: denied", file=stdout)
    print("Default approval provider: deny", file=stdout)
    return 0


class TaskSchedulerController:
    """Manage one-shot runs through a per-user Windows scheduled task."""

    def __init__(
        self,
        *,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        is_windows: bool | None = None,
        python_executable: str | Path | None = None,
        script_path: str | Path | None = None,
    ) -> None:
        self._runner = runner
        self._is_windows = os.name == "nt" if is_windows is None else is_windows
        self._python_executable = str(python_executable or sys.executable)
        self._script_path = Path(script_path or __file__).resolve()

    def install(self, *, client_id: str) -> None:
        self._require_windows()
        action = subprocess.list2cmdline(
            [
                self._python_executable,
                str(self._script_path),
                "--app-client-id",
                client_id,
                "--repository-id",
                str(EXPECTED_REPOSITORY_ID),
            ]
        )
        self._run(
            [
                "schtasks.exe",
                "/Create",
                "/TN",
                TASK_SCHEDULER_NAME,
                "/SC",
                "MINUTE",
                "/MO",
                str(SCHEDULE_INTERVAL_MINUTES),
                "/TR",
                action,
                "/IT",
            ]
        )

    def pause(self) -> None:
        self._require_windows()
        self._run(
            [
                "schtasks.exe",
                "/Change",
                "/TN",
                TASK_SCHEDULER_NAME,
                "/DISABLE",
            ]
        )

    def resume(self) -> None:
        self._require_windows()
        self._run(
            [
                "schtasks.exe",
                "/Change",
                "/TN",
                TASK_SCHEDULER_NAME,
                "/ENABLE",
            ]
        )

    def _require_windows(self) -> None:
        if not self._is_windows:
            raise MonitorError("scheduler_unavailable")

    def _run(self, command: list[str]) -> None:
        try:
            result = self._runner(
                command,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except Exception:
            raise MonitorError("scheduler_unavailable") from None
        if result.returncode != 0:
            # Task Scheduler error text may contain user-specific paths or values.
            raise MonitorError("scheduler_failed")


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


def store_private_key_from_file(
    key_store: WindowsCredentialManagerStore,
    key_path: str | Path,
    *,
    signer_factory: Callable[[bytes | bytearray], RS256Signer] = _CryptographyRS256Signer,
) -> None:
    """Import a user-selected PEM into Credential Manager without copying it to disk."""
    try:
        path = Path(key_path)
        if path.stat().st_size > MAX_CREDENTIAL_BLOB_SIZE:
            raise MonitorError("credential_too_large")
        with path.open("rb") as key_file:
            material = bytearray(key_file.read(MAX_CREDENTIAL_BLOB_SIZE + 1))
    except MonitorError:
        raise
    except OSError:
        raise MonitorError("credential_unavailable") from None
    if not material:
        raise MonitorError("credential_invalid")
    if len(material) > MAX_CREDENTIAL_BLOB_SIZE:
        for index in range(len(material)):
            material[index] = 0
        raise MonitorError("credential_too_large")
    try:
        signer_factory(material)
        key_store.write_private_key(material)
    except MonitorError:
        raise
    except Exception:
        raise MonitorError("credential_invalid") from None
    finally:
        for index in range(len(material)):
            material[index] = 0


def _pick_private_key_file() -> str | None:
    if os.name != "nt":
        raise MonitorError("credential_unavailable")
    try:
        import tkinter
        from tkinter import filedialog

        root = tkinter.Tk()
        root.withdraw()
        try:
            return filedialog.askopenfilename(
                title="Select GitHub App private key PEM",
                filetypes=(("PEM private key", "*.pem"), ("All files", "*.*")),
            ) or None
        finally:
            root.destroy()
    except Exception:
        raise MonitorError("credential_unavailable") from None



def print_local_status(database_path: Path, *, stdout: TextIO) -> int:
    """Print local SQLite status without creating or modifying the database."""
    path = Path(database_path)
    if not path.is_file():
        print("AutoPilot status: no_local_database", file=stdout)
        print(f"Database: {path}", file=stdout)
        return 0

    try:
        read_only_uri = path.resolve().as_uri() + "?mode=ro"
        connection = sqlite3.connect(
            read_only_uri, uri=True, timeout=5.0
        )
        try:
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            if "runs" not in tables:
                print("AutoPilot status: database_schema_missing", file=stdout)
                return 0
            total_runs = int(
                connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            )
            status_rows = connection.execute(
                "SELECT status, COUNT(*) FROM runs GROUP BY status ORDER BY status"
            ).fetchall()
            latest = connection.execute(
                "SELECT MAX(last_seen_at) FROM runs"
            ).fetchone()[0]
            outbox_table = (
                "present" if "muse_notification_outbox" in tables else "missing"
            )
            pending = sent = retrying = max_retry_failures = 0
            oldest_pending = next_retry = latest_attempt = None
            if outbox_table == "present":
                outbox_metrics = connection.execute(
                    """SELECT
                           COALESCE(SUM(CASE WHEN delivery_status = 'pending' THEN 1 ELSE 0 END), 0),
                           COALESCE(SUM(CASE WHEN delivery_status = 'sent' THEN 1 ELSE 0 END), 0),
                           COALESCE(SUM(
                               CASE WHEN delivery_status = 'pending' AND attempt_count > 0
                                    THEN 1 ELSE 0 END
                           ), 0),
                           COALESCE(MAX(attempt_count), 0),
                           MIN(CASE WHEN delivery_status = 'pending' THEN observed_at END),
                           MIN(CASE WHEN delivery_status = 'pending' THEN next_attempt_at END),
                           MAX(last_attempt_at)
                       FROM muse_notification_outbox"""
                ).fetchone()
                if outbox_metrics is not None:
                    (
                        pending,
                        sent,
                        retrying,
                        max_retry_failures,
                        oldest_pending,
                        next_retry,
                        latest_attempt,
                    ) = outbox_metrics
                    pending = int(pending or 0)
                    sent = int(sent or 0)
                    retrying = int(retrying or 0)
                    max_retry_failures = int(max_retry_failures or 0)
        finally:
            connection.close()
    except (OSError, sqlite3.Error, ValueError):
        print("AutoPilot status: local_database_unavailable", file=stdout)
        return 2

    print("AutoPilot status: local_database_readable", file=stdout)
    print(f"Database: {path}", file=stdout)
    print(f"GitHub runs recorded: {total_runs}", file=stdout)
    print(
        "Run states: "
        + (", ".join(f"{name}={count}" for name, count in status_rows) or "none"),
        file=stdout,
    )
    print(f"Latest run observation: {latest or 'none'}", file=stdout)
    print(
        "Muse outbox: "
        f"table={outbox_table}; pending={pending}; sent={sent}; retrying={retrying}; "
        f"max_retry_failures={max_retry_failures}; "
        f"oldest_pending={oldest_pending or 'none'}; "
        f"next_retry={next_retry or 'none'}; "
        f"latest_attempt={latest_attempt or 'none'}; sender=not_configured",
        file=stdout,
    )
    return 0



def audit_local_database(database_path: Path, *, stdout: TextIO) -> int:
    """Audit local SQLite integrity through a read-only connection; never repair."""
    path = Path(database_path)
    if not path.is_file():
        print("AutoPilot audit: failed", file=stdout)
        print("Reason: no_local_database", file=stdout)
        return 2

    connection = None
    try:
        read_only_uri = path.resolve().as_uri() + "?mode=ro"
        connection = sqlite3.connect(read_only_uri, uri=True, timeout=5.0)
        quick_rows = connection.execute("PRAGMA quick_check").fetchall()
        quick_ok = len(quick_rows) == 1 and quick_rows[0][0] == "ok"

        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        required_columns = {
            "runs": {
                "run_id", "workflow_name", "run_number", "status", "conclusion",
                "html_url", "updated_at", "first_seen_at", "last_seen_at",
            },
            "run_state_history": {
                "id", "run_id", "status", "conclusion", "observed_at",
            },
            "muse_notification_outbox": {
                "event_id", "run_id", "workflow_name", "previous_status",
                "previous_conclusion", "status", "conclusion", "outcome",
                "observed_at", "delivery_status", "attempt_count",
                "next_attempt_at", "last_attempt_at", "last_error_code", "sent_at",
            },
        }
        schema_issues = 0
        for table in ("runs", "run_state_history"):
            if table not in tables:
                schema_issues += 1
                continue
            columns = {
                row[1]
                for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
            }
            schema_issues += len(required_columns[table] - columns)

        outbox_state = "missing_optional"
        outbox_violations = 0
        if "muse_notification_outbox" in tables:
            columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(muse_notification_outbox)"
                ).fetchall()
            }
            missing_outbox_columns = (
                required_columns["muse_notification_outbox"] - columns
            )
            if missing_outbox_columns:
                schema_issues += len(missing_outbox_columns)
                outbox_state = "invalid_schema"
            else:
                outbox_state = "valid"
                outbox_violations = int(
                    connection.execute(
                        """SELECT COUNT(*) FROM muse_notification_outbox
                           WHERE delivery_status IS NULL
                              OR delivery_status NOT IN ('pending', 'sent')
                              OR attempt_count < 0
                              OR next_attempt_at IS NULL
                              OR (attempt_count > 0 AND last_attempt_at IS NULL)
                              OR (delivery_status = 'sent' AND sent_at IS NULL)
                              OR (delivery_status = 'pending' AND sent_at IS NOT NULL)"""
                    ).fetchone()[0]
                )

        foreign_key_violations = len(
            connection.execute("PRAGMA foreign_key_check").fetchall()
        )
    except (OSError, sqlite3.Error, ValueError):
        print("AutoPilot audit: failed", file=stdout)
        print("Reason: local_database_unavailable", file=stdout)
        return 2
    finally:
        if connection is not None:
            connection.close()

    passed = (
        quick_ok
        and schema_issues == 0
        and foreign_key_violations == 0
        and outbox_violations == 0
    )
    print(f"AutoPilot audit: {'passed' if passed else 'failed'}", file=stdout)
    print(f"Database: {path}", file=stdout)
    print(f"SQLite quick_check: {'ok' if quick_ok else 'failed'}", file=stdout)
    print(f"Core schema issues: {schema_issues}", file=stdout)
    print(f"Muse outbox schema: {outbox_state}", file=stdout)
    print(f"Foreign key violations: {foreign_key_violations}", file=stdout)
    print(f"Outbox invariant violations: {outbox_violations}", file=stdout)
    print("Repair: not performed (read-only audit)", file=stdout)
    return 0 if passed else 2



def load_failed_run_record(database_path: Path, run_id: int) -> dict[str, object]:
    """Read one previously observed failed run without creating or changing SQLite."""
    if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id <= 0:
        raise MonitorError("invalid_arguments")
    path = Path(database_path)
    if not path.is_file():
        raise MonitorError("run_not_found")
    connection = None
    try:
        connection = sqlite3.connect(
            path.resolve().as_uri() + "?mode=ro",
            uri=True,
            timeout=5.0,
        )
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if "runs" not in tables:
            raise MonitorError("run_not_found")
        columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(runs)").fetchall()
        }
        required = {"run_id", "workflow_name", "run_number", "status", "conclusion"}
        if not required.issubset(columns):
            raise MonitorError("run_not_found")
        row = connection.execute(
            """SELECT run_id, workflow_name, run_number, status, conclusion
               FROM runs WHERE run_id = ?""",
            (run_id,),
        ).fetchone()
        if row is None:
            raise MonitorError("run_not_found")
        if row[3] != "completed" or row[4] != "failure":
            raise MonitorError("run_not_failed")
        workflow_name = "".join(
            char if ord(char) >= 32 and ord(char) != 127 else " "
            for char in str(row[1])
        )[:200]
        return {
            "run_id": int(row[0]),
            "workflow_name": workflow_name,
            "run_number": int(row[2]) if row[2] is not None else None,
            "status": str(row[3]),
            "conclusion": str(row[4]),
            "url": f"https://github.com/{OWNER}/{REPOSITORY}/actions/runs/{int(row[0])}",
        }
    except MonitorError:
        raise
    except (OSError, sqlite3.Error, TypeError, ValueError):
        raise MonitorError("local_database") from None
    finally:
        if connection is not None:
            connection.close()


def build_failure_forensics_report(
    run_record: dict[str, object],
    *,
    total_count: int,
    jobs: tuple[WorkflowJob, ...],
    inspected_at: dt.datetime,
) -> dict[str, object]:
    """Create a safe report from job/step metadata; raw log text is never included."""
    if inspected_at.tzinfo is None:
        raise MonitorError("invalid_arguments")
    job_items: list[dict[str, object]] = []
    failed_jobs = 0
    failed_steps = 0
    for job in jobs:
        is_failed = job.conclusion == "failure"
        failed_jobs += int(is_failed)
        step_items = []
        for step in job.steps:
            is_failed_step = step.conclusion == "failure"
            failed_steps += int(is_failed_step)
            step_items.append({
                "number": step.number,
                "name": step.name,
                "status": step.status,
                "conclusion": step.conclusion,
                "failed": is_failed_step,
            })
        job_items.append({
            "job_id": job.job_id,
            "name": job.name,
            "status": job.status,
            "conclusion": job.conclusion,
            "started_at": job.started_at,
            "completed_at": job.completed_at,
            "url": (
                f"https://github.com/{OWNER}/{REPOSITORY}/actions/runs/"
                f"{int(run_record['run_id'])}/job/{job.job_id}"
            ),
            "failed": is_failed,
            "steps": step_items,
        })
    if failed_steps:
        summary = "failed_step_metadata_found"
    elif failed_jobs:
        summary = "failed_jobs_without_failed_step_metadata"
    else:
        summary = "no_failed_job_metadata_found"
    return {
        "schema_version": 1,
        "status": "ok",
        "repository": f"{OWNER}/{REPOSITORY}",
        "inspected_at": inspected_at.astimezone(dt.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "run": run_record,
        "summary": {
            "classification": summary,
            "total_job_count": total_count,
            "returned_job_count": len(job_items),
            "jobs_truncated": total_count > len(job_items),
            "failed_job_count": failed_jobs,
            "failed_step_count": failed_steps,
        },
        "jobs": job_items,
        "network_accessed": True,
        "raw_logs_requested": False,
        "raw_logs_stored": False,
        "automatic_actions_allowed": False,
        "actions_taken": [],
        "next_step": (
            "Review the listed failed steps and their GitHub job pages. "
            "Raw logs were not fetched; reruns and cancellations are not performed."
        ),
    }


def _parse_diagnostic_timestamp(value: object) -> dt.datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = value.strip()
    if candidate.endswith("Z"):
        candidate = candidate[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(candidate)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(dt.timezone.utc)


def diagnose_local_database(
    database_path: Path,
    *,
    stdout: TextIO,
    now: dt.datetime | None = None,
    output_format: str = "text",
) -> int:
    """Report deterministic local monitoring anomalies without writes or network."""
    path = Path(database_path)

    def unavailable(reason: str) -> int:
        if output_format == "json":
            payload = {
                "schema_version": 1,
                "status": "unavailable",
                "reason": reason,
                "automatic_actions_allowed": False,
                "actions_taken": [],
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2), file=stdout)
        else:
            print("AutoPilot diagnosis: unavailable", file=stdout)
            print(f"Reason: {reason}", file=stdout)
        return 2

    if output_format not in {"text", "json"}:
        return unavailable("invalid_output_format")
    if not path.is_file():
        return unavailable("no_local_database")

    current = now or _utc_now()
    if current.tzinfo is None:
        return unavailable("invalid_diagnostic_clock")
    current = current.astimezone(dt.timezone.utc)

    findings: list[tuple[str, str, str]] = []
    evidence_by_code: dict[str, dict[str, object]] = {}
    connection = None
    try:
        read_only_uri = path.resolve().as_uri() + "?mode=ro"
        connection = sqlite3.connect(read_only_uri, uri=True, timeout=5.0)
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if "runs" not in tables:
            return unavailable("database_schema_missing")

        run_columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(runs)").fetchall()
        }
        required_run_columns = {
            "run_id", "workflow_name", "run_number", "status", "conclusion",
            "updated_at", "last_seen_at",
        }
        if not required_run_columns.issubset(run_columns):
            return unavailable("runs_schema_incomplete")

        run_rows = connection.execute(
            """SELECT run_id, workflow_name, run_number, status, conclusion,
                      updated_at, last_seen_at
               FROM runs"""
        ).fetchall()
        parsed_observations = [
            parsed
            for row in run_rows
            if (parsed := _parse_diagnostic_timestamp(row[6])) is not None
        ]
        latest_observation = max(parsed_observations) if parsed_observations else None
        monitor_age = current - latest_observation if latest_observation is not None else None
        if not run_rows:
            findings.append(("INFO", "no_runs_recorded", "No GitHub run records exist yet."))
            evidence_by_code["no_runs_recorded"] = {"recorded_run_count": 0}
        elif latest_observation is None:
            findings.append((
                "WARNING",
                "monitor_observation_timestamp_invalid",
                "Run records exist but no valid last_seen_at timestamp was found.",
            ))
            evidence_by_code["monitor_observation_timestamp_invalid"] = {
                "recorded_run_count": len(run_rows),
                "valid_observation_count": 0,
            }
        elif monitor_age is not None and monitor_age > MONITOR_STALE_AFTER:
            age_minutes = round(monitor_age.total_seconds() / 60, 1)
            threshold_minutes = int(MONITOR_STALE_AFTER.total_seconds() // 60)
            findings.append((
                "WARNING",
                "monitor_observation_stale",
                f"Latest monitor observation is older than {threshold_minutes} minutes.",
            ))
            evidence_by_code["monitor_observation_stale"] = {
                "latest_observation": latest_observation.isoformat(timespec="seconds"),
                "age_minutes": age_minutes,
                "threshold_minutes": threshold_minutes,
            }

        in_progress_rows = [row for row in run_rows if row[3] == "in_progress"]
        stale_runs: list[dict[str, object]] = []
        for row in in_progress_rows:
            updated = _parse_diagnostic_timestamp(row[5])
            if updated is not None and current - updated > RUN_UPDATE_STALE_AFTER:
                run_id = int(row[0])
                age_minutes = round((current - updated).total_seconds() / 60, 1)
                stale_runs.append({
                    "workflow_name": str(row[1]),
                    "run_number": row[2],
                    "run_id": run_id,
                    "updated_at": updated.isoformat(timespec="seconds"),
                    "age_minutes": age_minutes,
                    "url": f"https://github.com/{OWNER}/{REPOSITORY}/actions/runs/{run_id}",
                })
        if stale_runs:
            threshold_minutes = int(RUN_UPDATE_STALE_AFTER.total_seconds() // 60)
            findings.append((
                "WARNING",
                "long_running_execution",
                f"{len(stale_runs)} in-progress run(s) have no GitHub update for more than "
                f"{threshold_minutes} minutes.",
            ))
            evidence_by_code["long_running_execution"] = {
                "threshold_minutes": threshold_minutes,
                "stale_runs": stale_runs,
            }

        completed_by_workflow: dict[str, list[tuple[int, str | None, int]]] = {}
        for row in run_rows:
            if row[3] != "completed" or row[2] is None:
                continue
            try:
                run_number = int(row[2])
                run_id = int(row[0])
            except (TypeError, ValueError):
                continue
            completed_by_workflow.setdefault(str(row[1]), []).append(
                (run_number, row[4] if isinstance(row[4], str) else None, run_id)
            )

        consecutive_failure_workflows: list[dict[str, object]] = []
        for workflow_name, completed in completed_by_workflow.items():
            latest_completed = sorted(
                completed, key=lambda item: item[0], reverse=True
            )[:CONSECUTIVE_FAILURE_LIMIT]
            if (
                len(latest_completed) == CONSECUTIVE_FAILURE_LIMIT
                and all(conclusion == "failure" for _, conclusion, _ in latest_completed)
            ):
                consecutive_failure_workflows.append({
                    "workflow_name": workflow_name,
                    "runs": [
                        {
                            "run_number": run_number,
                            "run_id": run_id,
                            "conclusion": conclusion,
                            "url": f"https://github.com/{OWNER}/{REPOSITORY}/actions/runs/{run_id}",
                        }
                        for run_number, conclusion, run_id in latest_completed
                    ],
                })
        if consecutive_failure_workflows:
            names = ", ".join(
                str(item["workflow_name"])
                for item in consecutive_failure_workflows[:5]
            )
            findings.append((
                "WARNING",
                "consecutive_workflow_failures",
                f"{len(consecutive_failure_workflows)} workflow(s) have "
                f"{CONSECUTIVE_FAILURE_LIMIT} consecutive recent failures: {names}.",
            ))
            evidence_by_code["consecutive_workflow_failures"] = {
                "consecutive_failure_limit": CONSECUTIVE_FAILURE_LIMIT,
                "workflow_count": len(consecutive_failure_workflows),
                "workflows": consecutive_failure_workflows,
                "scope": "latest completed runs recorded in the local cache",
            }

        outbox_state = "missing_optional"
        pending_count = sent_count = retrying_count = max_retry_failures = 0
        if "muse_notification_outbox" in tables:
            outbox_columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(muse_notification_outbox)"
                ).fetchall()
            }
            required_outbox_columns = {
                "delivery_status", "attempt_count", "observed_at",
                "last_attempt_at", "next_attempt_at",
            }
            if not required_outbox_columns.issubset(outbox_columns):
                outbox_state = "invalid_schema"
                missing_columns = sorted(required_outbox_columns - outbox_columns)
                findings.append((
                    "WARNING",
                    "outbox_schema_incomplete",
                    "Muse outbox exists but required diagnostic columns are missing.",
                ))
                evidence_by_code["outbox_schema_incomplete"] = {
                    "missing_columns": missing_columns,
                }
            else:
                outbox_state = "present"
                outbox_rows = connection.execute(
                    """SELECT delivery_status, attempt_count, observed_at,
                              last_attempt_at, next_attempt_at
                       FROM muse_notification_outbox"""
                ).fetchall()
                pending_rows = [row for row in outbox_rows if row[0] == "pending"]
                sent_count = sum(1 for row in outbox_rows if row[0] == "sent")
                pending_count = len(pending_rows)
                retry_attempts = [
                    int(row[1])
                    for row in pending_rows
                    if isinstance(row[1], int) and row[1] > 0
                ]
                retrying_count = len(retry_attempts)
                max_retry_failures = max(retry_attempts, default=0)
                if pending_count >= OUTBOX_BACKLOG_WARNING_LIMIT:
                    findings.append((
                        "WARNING",
                        "outbox_backlog_high",
                        f"Muse outbox has {pending_count} pending event(s), reaching the "
                        f"{OUTBOX_BACKLOG_WARNING_LIMIT}-event warning threshold.",
                    ))
                    evidence_by_code["outbox_backlog_high"] = {
                        "pending_count": pending_count,
                        "threshold": OUTBOX_BACKLOG_WARNING_LIMIT,
                    }
                if max_retry_failures >= OUTBOX_RETRY_FAILURE_WARNING_LIMIT:
                    findings.append((
                        "WARNING",
                        "outbox_retries_exhausting",
                        f"At least one pending event has failed delivery "
                        f"{max_retry_failures} times.",
                    ))
                    evidence_by_code["outbox_retries_exhausting"] = {
                        "max_retry_failures": max_retry_failures,
                        "threshold": OUTBOX_RETRY_FAILURE_WARNING_LIMIT,
                    }
    except (OSError, sqlite3.Error, ValueError):
        return unavailable("local_database_unavailable")
    finally:
        if connection is not None:
            connection.close()

    warning_count = sum(1 for severity, _, _ in findings if severity == "WARNING")
    result = "attention_required" if warning_count else "healthy"
    severity_values = [
        DIAGNOSTIC_SEVERITY_BY_CODE.get(code, "medium")
        for _, code, _ in findings
    ]
    overall_severity = max(
        severity_values,
        key=lambda value: DIAGNOSTIC_SEVERITY_ORDER.get(value, 0),
        default="none",
    )
    if output_format == "json":
        report_findings = []
        for severity, code, message in findings:
            report_findings.append({
                "severity": DIAGNOSTIC_SEVERITY_BY_CODE.get(code, "medium"),
                "code": code,
                "message": message,
                "evidence": evidence_by_code.get(code, {}),
                "recommended_action": DIAGNOSTIC_RECOMMENDATION_BY_CODE.get(
                    code,
                    "Review the local evidence and preserve existing state before taking action.",
                ),
                "automatic_action": "none",
            })
        payload = {
            "schema_version": 1,
            "status": result,
            "decision": "manual_review_required" if warning_count else "no_action_required",
            "overall_severity": overall_severity,
            "evaluation_time": current.isoformat(timespec="seconds"),
            "database": str(path),
            "scope": "local_sqlite_cache_only",
            "read_only": True,
            "network_accessed": False,
            "automatic_actions_allowed": False,
            "monitor": {
                "latest_observation": (
                    latest_observation.isoformat(timespec="seconds")
                    if latest_observation else None
                ),
                "in_progress_runs": len(in_progress_rows),
                "stale_updates": len(stale_runs),
            },
            "muse_outbox": {
                "table": outbox_state,
                "pending": pending_count,
                "sent": sent_count,
                "retrying": retrying_count,
                "max_retry_failures": max_retry_failures,
            },
            "finding_count": len(report_findings),
            "warning_count": warning_count,
            "findings": report_findings,
            "actions_taken": [],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), file=stdout)
        return 1 if warning_count else 0

    print(f"AutoPilot diagnosis: {result}", file=stdout)
    print(f"Database: {path}", file=stdout)
    print(f"Evaluation time: {current.isoformat(timespec='seconds')}", file=stdout)
    print(
        f"Thresholds: monitor_stale_minutes={int(MONITOR_STALE_AFTER.total_seconds() // 60)}; "
        f"run_update_stale_minutes={int(RUN_UPDATE_STALE_AFTER.total_seconds() // 60)}; "
        f"consecutive_failures={CONSECUTIVE_FAILURE_LIMIT}; "
        f"outbox_backlog={OUTBOX_BACKLOG_WARNING_LIMIT}; "
        f"retry_failures={OUTBOX_RETRY_FAILURE_WARNING_LIMIT}",
        file=stdout,
    )
    print(
        "Latest monitor observation: "
        + (latest_observation.isoformat(timespec="seconds") if latest_observation else "none"),
        file=stdout,
    )
    print(
        f"In-progress runs: {len(in_progress_rows)}; stale_updates={len(stale_runs)}",
        file=stdout,
    )
    print(
        f"Muse outbox: table={outbox_state}; pending={pending_count}; sent={sent_count}; "
        f"retrying={retrying_count}; max_retry_failures={max_retry_failures}",
        file=stdout,
    )
    if findings:
        print("Findings:", file=stdout)
        for severity, code, message in findings:
            print(f"- {severity} {code}: {message}", file=stdout)
    else:
        print("Findings: none", file=stdout)
    print("Actions taken: none (diagnosis only)", file=stdout)
    return 1 if warning_count else 0



def _health_finding_map(payload: dict[str, object]) -> dict[str, dict[str, str]]:
    """Build stable finding identities without volatile messages or timestamps."""
    monitor = payload.get("monitor")
    findings = monitor.get("findings", []) if isinstance(monitor, dict) else []
    if not isinstance(findings, list):
        return {}
    result: dict[str, dict[str, str]] = {}
    for finding in findings:
        if not isinstance(finding, dict):
            continue
        code = finding.get("code")
        severity = finding.get("severity")
        if not isinstance(code, str) or not code:
            continue
        if not isinstance(severity, str) or not severity:
            severity = "unknown"
        evidence = finding.get("evidence")
        subjects: list[str] = []
        if isinstance(evidence, dict):
            workflows = evidence.get("workflows")
            if isinstance(workflows, list):
                subjects.extend(
                    str(item.get("workflow_name"))
                    for item in workflows
                    if isinstance(item, dict) and isinstance(item.get("workflow_name"), str)
                )
            stale_runs = evidence.get("stale_runs")
            if isinstance(stale_runs, list):
                subjects.extend(
                    f"run:{item.get('run_id')}"
                    for item in stale_runs
                    if isinstance(item, dict) and item.get("run_id") is not None
                )
        identity = json.dumps(
            {"code": code, "subjects": sorted(set(subjects))},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        result[identity] = {
            "code": code,
            "severity": severity,
        }
    return result


def _health_state_fingerprint(payload: dict[str, object]) -> str:
    """Hash only operational state, excluding timestamps and volatile counters."""
    database = payload.get("database")
    audit = database.get("audit") if isinstance(database, dict) else None
    monitor = payload.get("monitor")
    safety = payload.get("safety")
    integrations = payload.get("integrations")
    state = {
        "status": payload.get("status"),
        "decision": payload.get("decision"),
        "audit_status": audit.get("status") if isinstance(audit, dict) else None,
        "diagnosis_status": monitor.get("diagnosis_status") if isinstance(monitor, dict) else None,
        "overall_severity": monitor.get("overall_severity") if isinstance(monitor, dict) else None,
        "findings": sorted(
            (
                {"identity": key, **value}
                for key, value in _health_finding_map(payload).items()
            ),
            key=lambda item: (item["identity"], item["severity"]),
        ),
        "stop_switch": safety.get("stop_switch") if isinstance(safety, dict) else None,
        "integrations": integrations if isinstance(integrations, dict) else {},
    }
    encoded = json.dumps(
        state,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class HealthHistoryStore:
    """Append-only local history, isolated from the operational monitor database."""

    TABLE_NAME = "health_snapshots"
    REQUIRED_COLUMNS = frozenset(
        {"id", "evaluated_at", "status", "decision", "fingerprint", "snapshot_json"}
    )

    def __init__(self, database_path: Path, *, timeout_seconds: float = 5.0) -> None:
        if timeout_seconds < 0:
            raise ValueError("timeout_seconds must not be negative")
        self.database_path = Path(database_path)
        self.timeout_seconds = timeout_seconds

    def record_snapshot(self, payload: dict[str, object]) -> dict[str, object]:
        if not isinstance(payload, dict):
            raise ValueError("health payload must be an object")
        evaluated_at = payload.get("evaluated_at")
        status = payload.get("status")
        decision = payload.get("decision")
        if not isinstance(evaluated_at, str) or not evaluated_at:
            raise ValueError("health evaluation timestamp is missing")
        if not isinstance(status, str) or not status:
            raise ValueError("health status is missing")
        if not isinstance(decision, str) or not decision:
            raise ValueError("health decision is missing")

        state_fingerprint = _health_state_fingerprint(payload)
        snapshot_json = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            self.database_path,
            timeout=self.timeout_seconds,
        )
        try:
            integrity = connection.execute("PRAGMA quick_check").fetchone()
            if not integrity or integrity[0] != "ok":
                raise sqlite3.DatabaseError("health history integrity check failed")
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            if self.TABLE_NAME not in tables:
                if tables:
                    raise sqlite3.DatabaseError("unexpected health history database schema")
                connection.execute(
                    """CREATE TABLE health_snapshots (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        evaluated_at TEXT NOT NULL,
                        status TEXT NOT NULL,
                        decision TEXT NOT NULL,
                        fingerprint TEXT NOT NULL,
                        snapshot_json TEXT NOT NULL
                    )"""
                )
            else:
                columns = {
                    row[1]
                    for row in connection.execute(
                        f"PRAGMA table_info({self.TABLE_NAME})"
                    ).fetchall()
                }
                if not self.REQUIRED_COLUMNS.issubset(columns):
                    raise sqlite3.DatabaseError("health history schema is incomplete")

            previous_row = connection.execute(
                """SELECT id, evaluated_at, status, decision, fingerprint, snapshot_json
                   FROM health_snapshots ORDER BY id DESC LIMIT 1"""
            ).fetchone()
            previous_payload: dict[str, object] | None = None
            if previous_row is not None:
                try:
                    decoded = json.loads(previous_row[5])
                except (TypeError, ValueError):
                    raise sqlite3.DatabaseError("stored health snapshot is invalid") from None
                if not isinstance(decoded, dict):
                    raise sqlite3.DatabaseError("stored health snapshot is invalid")
                previous_payload = decoded

            current_findings = _health_finding_map(payload)
            previous_findings = (
                _health_finding_map(previous_payload)
                if previous_payload is not None
                else {}
            )
            new_keys = sorted(set(current_findings) - set(previous_findings))
            resolved_keys = sorted(set(previous_findings) - set(current_findings))
            continuing_keys = sorted(set(current_findings) & set(previous_findings))
            severity_changes = [
                {
                    "code": current_findings[key]["code"],
                    "from": previous_findings[key]["severity"],
                    "to": current_findings[key]["severity"],
                }
                for key in continuing_keys
                if current_findings[key]["severity"] != previous_findings[key]["severity"]
            ]
            previous_fingerprint = previous_row[4] if previous_row is not None else None
            changed = (
                previous_fingerprint != state_fingerprint
                if previous_row is not None
                else False
            )
            with connection:
                cursor = connection.execute(
                    """INSERT INTO health_snapshots (
                        evaluated_at, status, decision, fingerprint, snapshot_json
                    ) VALUES (?, ?, ?, ?, ?)""",
                    (
                        evaluated_at,
                        status,
                        decision,
                        state_fingerprint,
                        snapshot_json,
                    ),
                )
                snapshot_id = int(cursor.lastrowid)
                snapshot_count = int(
                    connection.execute(
                        "SELECT COUNT(*) FROM health_snapshots"
                    ).fetchone()[0]
                )
            previous_status = previous_row[2] if previous_row is not None else None
            previous_decision = previous_row[3] if previous_row is not None else None
            return {
                "storage": "local_append_only_sqlite",
                "database": self.database_path.name,
                "recorded": True,
                "snapshot_id": snapshot_id,
                "snapshot_count": snapshot_count,
                "baseline": previous_row is None,
                "previous_evaluated_at": previous_row[1] if previous_row is not None else None,
                "changed": changed,
                "status_transition": {
                    "from": previous_status,
                    "to": status,
                    "changed": previous_status != status if previous_row is not None else False,
                },
                "decision_transition": {
                    "from": previous_decision,
                    "to": decision,
                    "changed": previous_decision != decision if previous_row is not None else False,
                },
                "finding_changes": {
                    "new": [current_findings[key] for key in new_keys],
                    "resolved": [previous_findings[key] for key in resolved_keys],
                    "continuing": [current_findings[key] for key in continuing_keys],
                    "severity_changed": severity_changes,
                },
            }
        finally:
            connection.close()


def print_operational_health_history_report(
    database_path: Path,
    history_path: Path,
    *,
    stop_path: Path,
    stdout: TextIO,
    now: dt.datetime | None = None,
) -> int:
    """Record one local snapshot and report deterministic differences from the prior one."""
    monitor_path = Path(database_path).resolve()
    history_database_path = Path(history_path).resolve()
    safety_path = Path(stop_path).resolve()
    if history_database_path in {monitor_path, safety_path}:
        payload = {
            "schema_version": 1,
            "status": "history_unavailable",
            "reason": "history_path_conflicts_with_protected_state",
            "history_recorded": False,
            "network_accessed": False,
            "automatic_actions_allowed": False,
            "actions_taken": [],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), file=stdout)
        return 2

    health_output = io.StringIO()
    health_exit_code = print_operational_health_report(
        Path(database_path),
        stop_path=Path(stop_path),
        stdout=health_output,
        now=now,
    )
    try:
        health_payload = json.loads(health_output.getvalue())
        if not isinstance(health_payload, dict):
            raise ValueError("health report is not an object")
        history = HealthHistoryStore(history_database_path).record_snapshot(health_payload)
    except (OSError, sqlite3.Error, TypeError, ValueError):
        payload = {
            "schema_version": 1,
            "status": "history_unavailable",
            "reason": "local_history_storage_error",
            "history_recorded": False,
            "network_accessed": False,
            "automatic_actions_allowed": False,
            "actions_taken": [],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), file=stdout)
        return 2

    payload = {
        "schema_version": 1,
        "health": health_payload,
        "history": history,
        "read_only_monitor_database": True,
        "network_accessed": False,
        "automatic_actions_allowed": False,
        "actions_taken": [],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), file=stdout)
    return health_exit_code


def print_operational_health_report(
    database_path: Path,
    *,
    stop_path: Path,
    stdout: TextIO,
    now: dt.datetime | None = None,
) -> int:
    """Emit a unified, local-only health snapshot; never repair or contact services."""
    path = Path(database_path)
    current = now or _utc_now()
    if current.tzinfo is None:
        current_iso = None
    else:
        current_iso = current.astimezone(dt.timezone.utc).isoformat(timespec="seconds")

    audit_output = io.StringIO()
    audit_exit = audit_local_database(path, stdout=audit_output)
    audit_lines = audit_output.getvalue().splitlines()
    audit_fields: dict[str, str] = {}
    for line in audit_lines:
        if ": " not in line:
            continue
        key, value = line.split(": ", 1)
        if key in {
            "Reason",
            "SQLite quick_check",
            "Core schema issues",
            "Muse outbox schema",
            "Foreign key violations",
            "Outbox invariant violations",
        }:
            audit_fields[key] = value
    audit_status_line = next(
        (line for line in audit_lines if line.startswith("AutoPilot audit: ")),
        "AutoPilot audit: failed",
    )
    audit_status = (
        "passed" if audit_status_line.endswith("passed") else "failed"
    )
    def audit_count(field_name: str) -> int | None:
        value = audit_fields.get(field_name)
        if value is None:
            return None
        try:
            return int(value)
        except ValueError:
            return None

    audit = {
        "status": audit_status,
        "exit_code": audit_exit,
        "reason": audit_fields.get("Reason"),
        "sqlite_quick_check": audit_fields.get("SQLite quick_check"),
        "core_schema_issues": audit_count("Core schema issues"),
        "muse_outbox_schema": audit_fields.get("Muse outbox schema"),
        "foreign_key_violations": audit_count("Foreign key violations"),
        "outbox_invariant_violations": audit_count("Outbox invariant violations"),
        "repair_performed": False,
    }

    diagnosis_output = io.StringIO()
    diagnosis_exit = diagnose_local_database(
        path,
        stdout=diagnosis_output,
        now=current,
        output_format="json",
    )
    try:
        diagnosis = json.loads(diagnosis_output.getvalue())
    except (TypeError, ValueError):
        diagnosis = {
            "status": "unavailable",
            "reason": "diagnostic_report_invalid",
            "findings": [],
            "warning_count": 0,
        }
        diagnosis_exit = 2
    if not isinstance(diagnosis, dict):
        diagnosis = {
            "status": "unavailable",
            "reason": "diagnostic_report_invalid",
            "findings": [],
            "warning_count": 0,
        }
        diagnosis_exit = 2

    stop_engaged = safety_stop_is_engaged(Path(stop_path))
    database_exists = path.is_file()
    diagnosis_status = diagnosis.get("status")
    findings = diagnosis.get("findings", [])
    if not isinstance(findings, list):
        findings = []
    warning_count = diagnosis.get("warning_count", 0)
    if isinstance(warning_count, bool) or not isinstance(warning_count, int):
        warning_count = 0

    recommendations: list[str] = []
    for finding in findings:
        if isinstance(finding, dict):
            recommendation = finding.get("recommended_action")
            if isinstance(recommendation, str) and recommendation:
                recommendations.append(recommendation)
    if audit_status != "passed":
        recommendations.insert(
            0,
            "Back up the local database and investigate the audit failure; do not repair or delete it automatically.",
        )
    if stop_engaged:
        recommendations.append(
            "The persistent safety stop is engaged; GitHub network monitoring remains blocked until the user explicitly releases it."
        )

    if not database_exists:
        status = "unavailable"
        decision = "local_database_required"
        exit_code = 2
    elif audit_status != "passed" or diagnosis_status == "unavailable":
        status = "attention_required"
        decision = "manual_review_required"
        exit_code = 1
    elif diagnosis_status == "attention_required" or warning_count > 0:
        status = "attention_required"
        decision = "manual_review_required"
        exit_code = 1
    elif stop_engaged:
        status = "safe_stopped"
        decision = "network_blocked_by_safety_stop"
        exit_code = 0
    else:
        status = "healthy"
        decision = "no_action_required"
        exit_code = 0

    payload = {
        "schema_version": 1,
        "status": status,
        "decision": decision,
        "evaluated_at": current_iso,
        "scope": "local_autopilot_snapshot",
        "snapshot_consistency": "sequential_read_only_checks",
        "database": {
            "present": database_exists,
            "audit": audit,
        },
        "monitor": {
            "diagnosis_status": diagnosis_status,
            "diagnosis_exit_code": diagnosis_exit,
            "diagnosis_reason": diagnosis.get("reason"),
            "overall_severity": diagnosis.get("overall_severity"),
            "latest_observation": (
                diagnosis.get("monitor", {}).get("latest_observation")
                if isinstance(diagnosis.get("monitor"), dict)
                else None
            ),
            "in_progress_runs": (
                diagnosis.get("monitor", {}).get("in_progress_runs")
                if isinstance(diagnosis.get("monitor"), dict)
                else None
            ),
            "stale_updates": (
                diagnosis.get("monitor", {}).get("stale_updates")
                if isinstance(diagnosis.get("monitor"), dict)
                else None
            ),
            "muse_outbox": diagnosis.get("muse_outbox"),
            "finding_count": len(findings),
            "warning_count": warning_count,
            "findings": findings,
        },
        "safety": {
            "stop_switch": "engaged" if stop_engaged else "released",
            "github_network_permitted_by_stop_switch": not stop_engaged,
            "automatic_actions_allowed": False,
        },
        "integrations": {
            "github_authentication": "not_checked_offline",
            "muse_notification_sender": "not_configured",
            "kaggle": "not_configured",
        },
        "recommendations": recommendations,
        "read_only": True,
        "network_accessed": False,
        "automatic_actions_allowed": False,
        "actions_taken": [],
    }
    print(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        file=stdout,
    )
    return exit_code




def _run_fixed_task_action(
    action: str,
    arguments: dict[str, object],
    *,
    database_path: Path,
    stop_path: Path,
    now: dt.datetime,
) -> dict[str, object]:
    """Dispatch only the three v1.3 local, read-only task types."""
    if arguments:
        raise TaskExecutionError("action_not_supported")
    captured = io.StringIO()
    if action == "local_health_report":
        exit_code = print_operational_health_report(
            database_path, stop_path=stop_path, stdout=captured, now=now,
        )
        try:
            result = json.loads(captured.getvalue())
        except (TypeError, ValueError):
            raise TaskExecutionError("worker_failed") from None
        if not isinstance(result, dict):
            raise TaskExecutionError("worker_failed")
        return {"command_exit_code": exit_code, "report": result}

    if action == "local_database_audit":
        exit_code = audit_local_database(database_path, stdout=captured)
        allowed_prefixes = (
            "AutoPilot audit:", "SQLite quick_check:", "Core schema issues:",
            "Muse outbox schema:", "Foreign key violations:",
            "Outbox invariant violations:", "Reason:",
        )
        summary = [
            line for line in captured.getvalue().splitlines()
            if line.startswith(allowed_prefixes)
        ]
        return {
            "command_exit_code": exit_code,
            "summary": summary,
            "read_only": True,
            "network_accessed": False,
        }

    if action == "local_monitor_diagnosis":
        exit_code = diagnose_local_database(
            database_path, stdout=captured, now=now, output_format="json",
        )
        try:
            report = json.loads(captured.getvalue())
        except (TypeError, ValueError):
            raise TaskExecutionError("worker_failed") from None
        if not isinstance(report, dict):
            raise TaskExecutionError("worker_failed")
        # Never disclose a local filesystem path from a worker result.
        report.pop("database", None)
        return {"command_exit_code": exit_code, "report": report}

    raise TaskExecutionError("action_not_supported")



def main(
    argv: list[str] | None = None,
    *,
    environ: dict[str, str] | os._Environ[str] | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    database_path: Path | None = None,
    safety_stop_path: Path | None = None,
    credential_store: PrivateKeyStore | None = None,
    private_key_file_picker: Callable[[], str | None] = _pick_private_key_file,
    signer_factory: Callable[[bytes | bytearray], RS256Signer] = _CryptographyRS256Signer,
    opener: Callable[..., object] = _safe_urlopen,
    client_factory: Callable[[str], GitHubActionsClient] | None = None,
    scheduler_controller: TaskSchedulerController | None = None,
    muse_notifier: MuseNotifier | None = None,
    utc_clock: Callable[[], dt.datetime] = _utc_now,
    monotonic_clock: Callable[[], float] = time.monotonic,
    health_history_path: Path | None = None,
    task_inbox_path: Path | None = None,
    task_execution_path: Path | None = None,
    stdin: TextIO | None = None,
) -> int:
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    parser = _SafeArgumentParser(description="One-shot, read-only ORIGIN Actions monitor")
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument(
        "--health-json",
        action="store_true",
        help="Emit one unified local-only operational health snapshot as JSON",
    )
    commands.add_argument(
        "--health-history-json",
        action="store_true",
        help="Append a local health snapshot and report changes since the prior snapshot",
    )
    commands.add_argument(
        "--task-enqueue-stdin",
        action="store_true",
        help="Read one typed task proposal from stdin into the local approval inbox",
    )
    commands.add_argument(
        "--task-list-json",
        action="store_true",
        help="List local task proposals as JSON without creating a database",
    )
    commands.add_argument(
        "--task-approve",
        metavar="TASK_ID",
        help="Record explicit human approval for a pending task (does not execute it)",
    )
    commands.add_argument(
        "--task-reject",
        metavar="TASK_ID",
        help="Record human rejection for a pending task",
    )
    commands.add_argument(
        "--task-cancel",
        metavar="TASK_ID",
        help="Cancel a pending or approved task proposal",
    )
    commands.add_argument(
        "--task-events-json",
        metavar="TASK_ID",
        help="List append-only review events for one task",
    )
    commands.add_argument(
        "--task-execute",
        metavar="TASK_ID",
        help="Execute one approved allow-listed local task exactly once",
    )
    commands.add_argument(
        "--task-execution-status-json",
        metavar="TASK_ID",
        help="Read the separate local task execution ledger",
    )
    commands.add_argument(
        "--task-execution-events-json",
        metavar="TASK_ID",
        help="Read append-only execution events for one task",
    )
    commands.add_argument(
        "--_task-worker",
        metavar="TASK_ID",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--task-status-filter",
        choices=("all", "pending_approval", "approved", "rejected", "cancelled"),
        default="all",
        help="Filter --task-list-json results",
    )
    parser.add_argument(
        "--task-review-note",
        default="",
        help="Optional local review note, not an executable instruction",
    )
    commands.add_argument(
        "--status",
        action="store_true",
        help="Show local SQLite monitor status without network access",
    )
    commands.add_argument(
        "--safety-status",
        action="store_true",
        help="Show the persistent stop switch and action approval policy",
    )
    commands.add_argument(
        "--engage-stop",
        action="store_true",
        help="Persistently block GitHub monitor network access",
    )
    commands.add_argument(
        "--release-stop",
        action="store_true",
        help="Release the local stop switch; does not start the monitor",
    )
    commands.add_argument(
        "--audit",
        action="store_true",
        help="Audit local SQLite integrity without modifying data or using network",
    )
    commands.add_argument(
        "--diagnose",
        action="store_true",
        help="Detect local monitoring anomalies without network or state changes",
    )
    commands.add_argument(
        "--diagnose-json",
        action="store_true",
        help="Emit a structured severity and recommendation report without network or writes",
    )
    commands.add_argument(
        "--forensics",
        type=int,
        metavar="RUN_ID",
        help="Read job and failed-step metadata for a locally recorded failed run",
    )
    commands.add_argument(
        "--configure-private-key",
        action="store_true",
        help="Import a manually downloaded PEM into Windows Credential Manager",
    )
    commands.add_argument(
        "--install-schedule",
        action="store_true",
        help="Create the per-user 15-minute Windows Task Scheduler task",
    )
    commands.add_argument(
        "--pause-schedule",
        action="store_true",
        help="Disable future scheduled runs without terminating a running monitor",
    )
    commands.add_argument(
        "--resume-schedule",
        action="store_true",
        help="Re-enable the Windows Task Scheduler monitor",
    )
    parser.add_argument(
        "--app-client-id",
        help="Public GitHub App Client ID (used by the scheduled task action)",
    )
    parser.add_argument(
        "--repository-id",
        help="Fixed GitHub repository ID (must match the compiled-in target)",
    )
    try:
        args = parser.parse_args(argv)
    except ValueError:
        print("Invalid command line; argument values omitted.", file=err)
        return 2
    if args.forensics is not None and args.forensics <= 0:
        print("Invalid run ID.", file=err)
        return 2
    if args.task_review_note and not (args.task_approve or args.task_reject):
        print("Task review note requires --task-approve or --task-reject.", file=err)
        return 2
    env = os.environ if environ is None else environ
    if args.app_client_id is not None or args.repository_id is not None:
        configured_env = dict(env)
        if args.app_client_id is not None:
            configured_env[APP_CLIENT_ID_ENV] = args.app_client_id
        if args.repository_id is not None:
            configured_env[REPOSITORY_ID_ENV] = args.repository_id
        env = configured_env
    kaggle_status = NotConfiguredKaggleAdapter().status
    stop_path = (
        Path(safety_stop_path)
        if safety_stop_path is not None
        else (
            Path(database_path).parent / SAFETY_STOP_FILENAME
            if database_path is not None
            else default_data_directory(env) / SAFETY_STOP_FILENAME
        )
    )

    data_directory = default_data_directory(env)
    monitor_db = database_path or data_directory / "monitor.sqlite3"
    history_db = health_history_path or data_directory / "health-history.sqlite3"
    inbox_db = task_inbox_path or data_directory / "task-inbox.sqlite3"
    execution_db = task_execution_path or data_directory / "task-execution.sqlite3"
    protected = {
        Path(monitor_db).resolve(),
        Path(history_db).resolve(),
        Path(stop_path).resolve(),
    }
    task_path_conflict = (
        Path(inbox_db).resolve() in protected
        or Path(execution_db).resolve() in protected
        or Path(inbox_db).resolve() == Path(execution_db).resolve()
    )

    if args.task_worker is not None:
        if task_path_conflict:
            worker_result = {"worker_status": "failed", "error_code": "task_state_unavailable"}
        else:
            source_stream = sys.stdin if stdin is None else stdin
            token = source_stream.read(129)
            if len(token) > 128:
                worker_result = {"worker_status": "failed", "error_code": "worker_token_invalid"}
            else:
                try:
                    worker_result = consume_and_run_worker(
                        args.task_worker,
                        token,
                        inbox=TaskInboxStore(inbox_db),
                        execution_store=TaskExecutionStore(execution_db),
                        stop_path=Path(stop_path),
                        dispatcher=lambda action, arguments: _run_fixed_task_action(
                            action,
                            arguments,
                            database_path=Path(monitor_db),
                            stop_path=Path(stop_path),
                            now=utc_clock(),
                        ),
                        now=utc_clock(),
                    )
                except TaskExecutionError as exc:
                    worker_result = {"worker_status": "failed", "error_code": exc.code}
        print(json.dumps(worker_result, ensure_ascii=False, separators=(",", ":"), sort_keys=True), file=out)
        return 0 if worker_result.get("worker_status") in {"completed", "blocked"} else 2

    task_command_requested = any((
        args.task_enqueue_stdin,
        args.task_list_json,
        args.task_approve is not None,
        args.task_reject is not None,
        args.task_cancel is not None,
        args.task_events_json is not None,
        args.task_execute is not None,
        args.task_execution_status_json is not None,
        args.task_execution_events_json is not None,
    ))
    if task_command_requested:
        if task_path_conflict:
            print(json.dumps({
                "schema_version": 1,
                "status": "task_inbox_unavailable",
                "reason": "path_conflict",
                "execution_supported": False,
                "network_accessed": False,
            }, ensure_ascii=False, indent=2), file=out)
            return 2
        store = TaskInboxStore(inbox_db)
        execution_store = TaskExecutionStore(execution_db)
        try:
            if args.task_enqueue_stdin:
                source_stream = sys.stdin if stdin is None else stdin
                raw_text = source_stream.read(MAX_TASK_PAYLOAD_BYTES + 1)
                if len(raw_text.encode("utf-8")) > MAX_TASK_PAYLOAD_BYTES:
                    raise TaskInboxError("payload_too_large")
                try:
                    proposal = json.loads(raw_text)
                except (TypeError, ValueError):
                    raise TaskInboxError("invalid_json") from None
                result = store.enqueue(proposal, now=utc_clock())
                payload = {
                    "schema_version": 1,
                    "operation": "enqueue",
                    "task": result,
                    "execution_supported": False,
                    "network_accessed": False,
                }
            elif args.task_list_json:
                tasks = store.list_tasks(status=args.task_status_filter)
                payload = {
                    "schema_version": 1,
                    "operation": "list",
                    "count": len(tasks),
                    "tasks": tasks,
                    "execution_supported": False,
                    "network_accessed": False,
                }
            elif args.task_approve is not None or args.task_reject is not None:
                task_id = args.task_approve or args.task_reject
                decision = "approved" if args.task_approve is not None else "rejected"
                result = store.review(
                    task_id,
                    decision=decision,
                    note=args.task_review_note,
                    now=utc_clock(),
                )
                payload = {
                    "schema_version": 1,
                    "operation": "review",
                    "task": result,
                    "execution_supported": False,
                    "network_accessed": False,
                }
            elif args.task_cancel is not None:
                result = store.cancel(args.task_cancel, now=utc_clock())
                payload = {
                    "schema_version": 1,
                    "operation": "cancel",
                    "task": result,
                    "execution_supported": False,
                    "network_accessed": False,
                }
            elif args.task_events_json is not None:
                events = store.list_events(args.task_events_json)
                payload = {
                    "schema_version": 1,
                    "operation": "events",
                    "task_id": args.task_events_json,
                    "events": events,
                    "execution_supported": False,
                    "network_accessed": False,
                }
            elif args.task_execute is not None:
                try:
                    result = execute_approved_task(
                        args.task_execute,
                        inbox=store,
                        execution_store=execution_store,
                        stop_path=Path(stop_path),
                        script_path=Path(__file__).resolve(),
                        now=utc_clock(),
                        monotonic_clock=monotonic_clock,
                        worker_environment=dict(env),
                    )
                except TaskExecutionError as exc:
                    if exc.code == "blocked_by_safety_stop":
                        payload = {
                            "schema_version": 1,
                            "operation": "execute",
                            "status": "blocked",
                            "task_id": args.task_execute,
                            "reason": exc.code,
                            "network_accessed": False,
                            "automatic_actions_allowed": False,
                            "actions_taken": [],
                        }
                    else:
                        raise
                else:
                    payload = {
                        "schema_version": 1,
                        "operation": "execute",
                        "task": result,
                        "network_accessed": False,
                        "automatic_actions_allowed": False,
                        "actions_taken": [],
                    }
            elif args.task_execution_status_json is not None:
                record = execution_store.get_record(args.task_execution_status_json)
                payload = {
                    "schema_version": 1,
                    "operation": "execution_status",
                    "task_id": args.task_execution_status_json,
                    "status": "not_found" if record is None else record["status"],
                    "execution": record,
                    "network_accessed": False,
                    "automatic_actions_allowed": False,
                }
            elif args.task_execution_events_json is not None:
                events = execution_store.list_events(args.task_execution_events_json)
                payload = {
                    "schema_version": 1,
                    "operation": "execution_events",
                    "task_id": args.task_execution_events_json,
                    "events": events,
                    "network_accessed": False,
                    "automatic_actions_allowed": False,
                }
            else:
                raise TaskInboxError("invalid_payload")
        except TaskInboxError as exc:
            print(json.dumps({
                "schema_version": 1,
                "status": "task_inbox_unavailable",
                "reason": exc.code,
                "execution_supported": False,
                "network_accessed": False,
            }, ensure_ascii=False, indent=2), file=out)
            return 2
        except TaskExecutionError as exc:
            print(json.dumps({
                "schema_version": 1,
                "status": "task_execution_unavailable",
                "reason": exc.code,
                "network_accessed": False,
                "automatic_actions_allowed": False,
            }, ensure_ascii=False, indent=2), file=out)
            return 2
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), file=out)
        return 0

    if args.health_json:
        db_path = database_path or default_data_directory(env) / "monitor.sqlite3"
        return print_operational_health_report(
            db_path,
            stop_path=stop_path,
            stdout=out,
            now=utc_clock(),
        )

    if args.health_history_json:
        data_directory = default_data_directory(env)
        db_path = database_path or data_directory / "monitor.sqlite3"
        history_path = health_history_path or data_directory / "health-history.sqlite3"
        return print_operational_health_history_report(
            db_path,
            history_path,
            stop_path=stop_path,
            stdout=out,
            now=utc_clock(),
        )

    if args.safety_status:
        return print_safety_status(stop_path, stdout=out)

    if args.engage_stop:
        try:
            created = engage_safety_stop(stop_path)
        except OSError:
            print("Safety stop: error (local_storage).", file=err)
            return 2
        print(
            "Safety stop: engaged." if created else "Safety stop: already_engaged.",
            file=out,
        )
        return 0

    if args.release_stop:
        try:
            removed = release_safety_stop(stop_path)
        except OSError:
            print("Safety stop: error (local_storage).", file=err)
            return 2
        print(
            "Safety stop: released." if removed else "Safety stop: already_released.",
            file=out,
        )
        return 0

    if args.status:
        db_path = database_path or default_data_directory(env) / "monitor.sqlite3"
        return print_local_status(db_path, stdout=out)

    if args.audit:
        db_path = database_path or default_data_directory(env) / "monitor.sqlite3"
        return audit_local_database(db_path, stdout=out)

    if args.diagnose or args.diagnose_json:
        db_path = database_path or default_data_directory(env) / "monitor.sqlite3"
        return diagnose_local_database(
            db_path,
            stdout=out,
            now=utc_clock(),
            output_format="json" if args.diagnose_json else "text",
        )

    if args.install_schedule or args.pause_schedule or args.resume_schedule:
        controller = (
            TaskSchedulerController()
            if scheduler_controller is None
            else scheduler_controller
        )
        try:
            if args.install_schedule:
                app_config = GitHubAppConfig.from_environment(env)
                if app_config is None:
                    raise MonitorError("not_configured")
                controller.install(client_id=app_config.client_id)
                status = f"installed (every {SCHEDULE_INTERVAL_MINUTES} minutes)"
            elif args.pause_schedule:
                controller.pause()
                status = "paused; any active one-shot run will finish safely"
            else:
                controller.resume()
                status = "resumed"
        except MonitorError as exc:
            print(f"Windows Task Scheduler: error ({exc.code}).", file=err)
            return 2
        except KeyboardInterrupt:
            print("Stopped safely.", file=out)
            return 130
        print(f"Windows Task Scheduler: {status}.", file=out)
        return 0

    if args.configure_private_key:
        try:
            store = (
                WindowsCredentialManagerStore()
                if credential_store is None
                else credential_store
            )
            key_path = private_key_file_picker()
            if key_path is None:
                print("Private key import cancelled.", file=out)
                return 0
            store_private_key_from_file(
                store, key_path, signer_factory=signer_factory  # type: ignore[arg-type]
            )
        except MonitorError as exc:
            print(f"GitHub App credential: {exc.code}.", file=err)
            return 2
        except KeyboardInterrupt:
            print("Stopped safely.", file=out)
            return 130
        print("GitHub App private key stored in Windows Credential Manager.", file=out)
        return 0

    if safety_stop_is_engaged(stop_path):
        print(
            "GitHub Actions: blocked_by_safety_stop; no request was sent.",
            file=out,
        )
        return 0

    try:
        app_config = GitHubAppConfig.from_environment(env)
    except MonitorError as exc:
        print(f"GitHub Actions: error ({exc.code}); no request was sent.", file=err)
        return 2
    if app_config is None:
        print(f"GitHub Actions: not_configured. Kaggle: {kaggle_status}.", file=out)
        return 0

    db_path = database_path or default_data_directory(env) / "monitor.sqlite3"
    lock_path = db_path.with_name("monitor.lock")
    try:
        with SingleInstanceLock(lock_path):
            key_store = (
                WindowsCredentialManagerStore()
                if credential_store is None
                else credential_store
            )
            token_provider = GitHubAppTokenProvider(
                app_config,
                key_store,
                opener=opener,
                signer_factory=signer_factory,
                utc_clock=utc_clock,
                monotonic_clock=monotonic_clock,
            )
            client = GitHubAppActionsClient(
                token_provider,
                opener=opener,
                client_factory=client_factory,
                utc_clock=utc_clock,
                clock=monotonic_clock,
            )
            deadline = monotonic_clock() + MonitorConfig().max_runtime_seconds
            if args.forensics is not None:
                try:
                    run_record = load_failed_run_record(db_path, args.forensics)
                    total_count, jobs = client.get_run_jobs(
                        args.forensics,
                        deadline=deadline,
                    )
                    report = build_failure_forensics_report(
                        run_record,
                        total_count=total_count,
                        jobs=jobs,
                        inspected_at=utc_clock(),
                    )
                except MonitorError as exc:
                    print(
                        f"GitHub Actions forensics: error ({exc.code}).",
                        file=err,
                    )
                    return 2
                print(
                    json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
                    file=out,
                )
                return 0
            runs = client.list_recent_runs(deadline=deadline)
            store = SQLiteRunStore(db_path)
            summary = store.record_runs(runs)
            pending_notifications = store.pending_notifications(
                limit=MAX_MUSE_NOTIFICATION_BATCH
            )
            notifier = (
                NotConfiguredMuseNotifier() if muse_notifier is None else muse_notifier
            )
            notifications = dispatch_muse_notifications(
                pending_notifications,
                notifier,
                on_sent=lambda transition: (
                    store.mark_notification_sent(transition.event_id)
                    if transition.event_id is not None
                    else None
                ),
                on_failed=lambda transition: (
                    store.mark_notification_failed(transition.event_id)
                    if transition.event_id is not None
                    else None
                ),
            )
            pending_notification_count = store.pending_notification_count()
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
        f"{summary.state_changes} state changes). Muse: {notifications.status} "
        f"({notifications.sent} sent; {notifications.not_configured} not configured; "
        f"{notifications.failed} failed; {pending_notification_count} pending). "
        f"Kaggle: {kaggle_status}.",
        file=out,
    )
    return 4 if notifications.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
