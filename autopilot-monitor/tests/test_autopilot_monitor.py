import base64
import io
import datetime as dt
import http.client
import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from task_inbox import TaskInboxError, TaskInboxStore, validate_task_payload

from autopilot_monitor import (
    AlreadyRunning,
    APP_CLIENT_ID_ENV,
    APP_INSTALLATION_TOKEN_URL,
    APP_INSTALLATION_URL,
    API_URL,
    Credential,
    CREDENTIAL_SOURCE_ENV,
    EXPECTED_REPOSITORY_ID,
    GitHubAppActionsClient,
    GitHubAppConfig,
    GitHubAppTokenProvider,
    GitHubActionsClient,
    HealthHistoryStore,
    InstallationToken,
    MAX_CREDENTIAL_BLOB_SIZE,
    MonitorConfig,
    MonitorError,
    NotConfiguredKaggleAdapter,
    NotConfiguredMuseNotifier,
    REPOSITORY_ID_ENV,
    RunTransition,
    SCHEDULE_INTERVAL_MINUTES,
    SQLiteRunStore,
    ACTION_POLICIES,
    APPROVAL_REQUIRED_ACTIONS,
    READ_ONLY_ACTIONS,
    OUTBOX_BACKLOG_WARNING_LIMIT,
    authorize_action,
    safety_stop_is_engaged,
    SingleInstanceLock,
    TASK_SCHEDULER_NAME,
    TaskSchedulerController,
    WindowsCredentialManagerStore,
    WorkflowRun,
    _CryptographyRS256Signer,
    _NoRedirectHandler,
    classify_workflow_run,
    dispatch_muse_notifications,
    engage_safety_stop,
    release_safety_stop,
    generate_app_jwt,
    diagnose_local_database,
    main,
    resolve_credential,
    store_private_key_from_file,
    validate_api_url,
    validate_github_api_request,
)


def api_payload(runs):
    return json.dumps({"total_count": len(runs), "workflow_runs": runs}).encode("utf-8")


def api_run(run_id, status, conclusion=None):
    return {
        "id": run_id,
        "name": "Tests",
        "run_number": run_id,
        "status": status,
        "conclusion": conclusion,
        "html_url": f"https://github.com/Rihiii/Origin-Project/actions/runs/{run_id}",
        "updated_at": "2026-12-19T00:00:00Z",
    }


class FakeResponse:
    def __init__(self, payload, status=200, headers=None):
        self.payload = payload
        self.status = status
        self.headers = headers or Message()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def getcode(self):
        return self.status

    def read(self, limit=-1):
        return self.payload[:limit]


class FakeSigner:
    def __init__(self, _key_material=b"test-only-not-a-private-key"):
        self.messages = []

    def sign_rs256(self, message):
        self.messages.append(message)
        return b"test-only-signature"


class MemoryPrivateKeyStore:
    def __init__(self, key=b"test-only-not-a-private-key"):
        self.key = key
        self.writes = []
        self.read_error = None

    def read_private_key(self):
        if self.read_error is not None:
            raise self.read_error
        return self.key

    def write_private_key(self, private_key):
        self.writes.append(bytes(private_key))


class FakeCredentialApi:
    def __init__(self, read_value=None):
        self.read_value = read_value
        self.read_targets = []
        self.writes = []

    def read_generic(self, target):
        self.read_targets.append(target)
        return self.read_value

    def write_generic(self, target, value):
        self.writes.append((target, bytes(value)))


def installation_payload(
    *, installation_id=23, account="Rihiii", repository_selection="selected", permissions=None
):
    return {
        "id": installation_id,
        "account": {"login": account},
        "repository_selection": repository_selection,
        "permissions": (
            {"actions": "read", "metadata": "read"}
            if permissions is None
            else permissions
        ),
    }


def installation_token_payload(
    *, token="app-token-without-fixed-format", expires_at="2030-01-01T01:00:00Z",
    repository_id=EXPECTED_REPOSITORY_ID, full_name="Rihiii/Origin-Project", permissions=None
):
    return {
        "token": token,
        "expires_at": expires_at,
        "repositories": [{"id": repository_id, "full_name": full_name}],
        "permissions": (
            {"actions": "read", "metadata": "read"}
            if permissions is None
            else permissions
        ),
    }


class MonitorTests(unittest.TestCase):
    def _provider(self, opener, *, now=None, store=None, signer_factory=FakeSigner):
        fixed_now = now or dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc)
        return GitHubAppTokenProvider(
            GitHubAppConfig(
                client_id="client.id.test", repository_id=EXPECTED_REPOSITORY_ID
            ),
            store or MemoryPrivateKeyStore(),
            opener=opener,
            signer_factory=signer_factory,
            utc_clock=lambda: fixed_now if not isinstance(fixed_now, list) else fixed_now[0],
        )

    def test_workflow_outcomes_distinguish_success_failure_cancel_and_timeout(self):
        def run(status, conclusion=None):
            return WorkflowRun(1, "Tests", 1, status, conclusion, None, None)

        self.assertEqual(classify_workflow_run(run("queued")), "queued")
        self.assertEqual(classify_workflow_run(run("in_progress")), "in_progress")
        self.assertEqual(classify_workflow_run(run("completed", "success")), "success")
        self.assertEqual(classify_workflow_run(run("completed", "failure")), "failure")
        self.assertEqual(classify_workflow_run(run("completed", "cancelled")), "cancelled")
        self.assertEqual(classify_workflow_run(run("completed", "timed_out")), "timed_out")
        self.assertEqual(classify_workflow_run(run("completed", None)), "unknown")

    def test_run_state_transitions_are_classified_and_duplicate_suppressed(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SQLiteRunStore(Path(directory) / "monitor.sqlite3")
            queued = WorkflowRun(1001, "Tests", 1, "queued", None, None, None)
            first = store.record_runs([queued], observed_at="2026-12-20T00:00:00+00:00")
            duplicate = store.record_runs(
                [queued], observed_at="2026-12-20T00:01:00+00:00"
            )
            in_progress = WorkflowRun(
                1001, "Tests", 1, "in_progress", None, None, None
            )
            progressed = store.record_runs(
                [in_progress], observed_at="2026-12-20T00:02:00+00:00"
            )
            completed = WorkflowRun(
                1001, "Tests", 1, "completed", "success", None, None
            )
            finished = store.record_runs(
                [completed], observed_at="2026-12-20T00:03:00+00:00"
            )
            failed = WorkflowRun(1002, "Tests", 2, "completed", "failure", None, None)

            self.assertEqual(first.new_runs, 1)
            self.assertEqual((duplicate.duplicate_runs, duplicate.state_changes), (1, 0))
            self.assertEqual(duplicate.transitions, ())
            self.assertEqual(progressed.transitions[0].previous_status, "queued")
            self.assertEqual(progressed.transitions[0].status, "in_progress")
            self.assertEqual(progressed.transitions[0].outcome, "in_progress")
            self.assertEqual(finished.transitions[0].previous_status, "in_progress")
            self.assertEqual(finished.transitions[0].status, "completed")
            self.assertEqual(finished.transitions[0].outcome, "success")
            self.assertEqual(classify_workflow_run(failed), "failure")

    def test_notification_outbox_is_atomic_and_survives_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            store = SQLiteRunStore(database)
            queued = WorkflowRun(501, "Tests", 1, "queued", None, None, None)
            store.record_runs([queued], observed_at="2026-12-20T00:00:00+00:00")
            running = WorkflowRun(501, "Tests", 1, "in_progress", None, None, None)
            changed = store.record_runs(
                [running], observed_at="2026-12-20T00:15:00+00:00"
            )

            self.assertEqual(changed.state_changes, 1)
            self.assertEqual(len(changed.transitions), 1)
            self.assertIsNotNone(changed.transitions[0].event_id)

            restarted_store = SQLiteRunStore(database)
            pending = restarted_store.pending_notifications(
                now=dt.datetime.fromisoformat("2026-12-20T00:15:00+00:00")
            )
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0].event_id, changed.transitions[0].event_id)
            self.assertEqual(pending[0].previous_status, "queued")
            self.assertEqual(pending[0].status, "in_progress")
            self.assertEqual(restarted_store.pending_notification_count(), 1)

            # If outbox insertion fails, the run-state update and history row
            # must roll back in the same SQLite transaction.
            connection = sqlite3.connect(database)
            try:
                connection.execute(
                    """CREATE TRIGGER reject_outbox_insert
                       BEFORE INSERT ON muse_notification_outbox
                       BEGIN SELECT RAISE(ABORT, 'test rejection'); END"""
                )
                connection.commit()
            finally:
                connection.close()
            completed = WorkflowRun(501, "Tests", 1, "completed", "success", None, None)
            with self.assertRaises(sqlite3.IntegrityError):
                restarted_store.record_runs(
                    [completed], observed_at="2026-12-20T00:16:00+00:00"
                )
            connection = sqlite3.connect(database)
            try:
                current = connection.execute(
                    "SELECT status FROM runs WHERE run_id = 501"
                ).fetchone()
                history = connection.execute(
                    "SELECT status FROM run_state_history WHERE run_id = 501 ORDER BY id"
                ).fetchall()
            finally:
                connection.close()
            self.assertEqual(current, ("in_progress",))
            self.assertEqual(history, [("queued",), ("in_progress",)])

    def test_notification_outbox_adds_to_existing_legacy_database_without_losing_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            connection = sqlite3.connect(database)
            try:
                connection.executescript(
                    """CREATE TABLE runs (
                           run_id INTEGER PRIMARY KEY,
                           workflow_name TEXT NOT NULL,
                           run_number INTEGER,
                           status TEXT NOT NULL,
                           conclusion TEXT,
                           html_url TEXT,
                           updated_at TEXT,
                           first_seen_at TEXT NOT NULL,
                           last_seen_at TEXT NOT NULL
                       );
                       CREATE TABLE run_state_history (
                           id INTEGER PRIMARY KEY AUTOINCREMENT,
                           run_id INTEGER NOT NULL,
                           status TEXT NOT NULL,
                           conclusion TEXT,
                           observed_at TEXT NOT NULL,
                           FOREIGN KEY(run_id) REFERENCES runs(run_id)
                       );
                       INSERT INTO runs VALUES
                           (505, 'Tests', 5, 'queued', NULL, NULL, NULL,
                            '2026-12-20T00:00:00+00:00', '2026-12-20T00:00:00+00:00');
                       INSERT INTO run_state_history
                           (run_id, status, conclusion, observed_at)
                           VALUES (505, 'queued', NULL, '2026-12-20T00:00:00+00:00');"""
                )
                connection.commit()
            finally:
                connection.close()

            store = SQLiteRunStore(database)
            changed = store.record_runs(
                [WorkflowRun(505, "Tests", 5, "in_progress", None, None, None)],
                observed_at="2026-12-20T00:15:00+00:00",
            )
            pending = store.pending_notifications(
                now=dt.datetime.fromisoformat("2026-12-20T00:15:00+00:00")
            )
            self.assertEqual(changed.state_changes, 1)
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0].previous_status, "queued")

            connection = sqlite3.connect(database)
            try:
                run = connection.execute(
                    "SELECT workflow_name, status, first_seen_at FROM runs WHERE run_id = 505"
                ).fetchone()
                history = connection.execute(
                    "SELECT status FROM run_state_history WHERE run_id = 505 ORDER BY id"
                ).fetchall()
                outbox_count = connection.execute(
                    "SELECT COUNT(*) FROM muse_notification_outbox"
                ).fetchone()[0]
            finally:
                connection.close()
            self.assertEqual(
                run, ("Tests", "in_progress", "2026-12-20T00:00:00+00:00")
            )
            self.assertEqual(history, [("queued",), ("in_progress",)])
            self.assertEqual(outbox_count, 1)

    def test_notification_outbox_marks_sent_and_removes_event_from_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SQLiteRunStore(Path(directory) / "monitor.sqlite3")
            store.record_runs(
                [WorkflowRun(502, "Tests", 1, "queued", None, None, None)],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            store.record_runs(
                [WorkflowRun(502, "Tests", 1, "in_progress", None, None, None)],
                observed_at="2026-12-20T00:01:00+00:00",
            )
            pending = store.pending_notifications(
                now=dt.datetime.fromisoformat("2026-12-20T00:01:00+00:00")
            )

            class SuccessfulNotifier:
                status = "configured"

                def notify(self, transition):
                    self.event_id = transition.event_id
                    return "sent"

            notifier = SuccessfulNotifier()
            summary = dispatch_muse_notifications(
                pending,
                notifier,
                on_sent=lambda item: store.mark_notification_sent(item.event_id),
            )
            self.assertEqual(summary.sent, 1)
            self.assertEqual(notifier.event_id, pending[0].event_id)
            self.assertEqual(store.pending_notification_count(), 0)
            self.assertEqual(
                store.pending_notifications(
                    now=dt.datetime.fromisoformat("2026-12-20T00:02:00+00:00")
                ),
                (),
            )

    def test_notification_outbox_failed_delivery_is_retained_with_backoff(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SQLiteRunStore(Path(directory) / "monitor.sqlite3")
            store.record_runs(
                [WorkflowRun(503, "Tests", 1, "queued", None, None, None)],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            store.record_runs(
                [WorkflowRun(503, "Tests", 1, "in_progress", None, None, None)],
                observed_at="2026-12-20T00:01:00+00:00",
            )
            first_attempt = dt.datetime.fromisoformat("2026-12-20T00:02:00+00:00")
            pending = store.pending_notifications(now=first_attempt)

            class FailedNotifier:
                status = "configured"

                def notify(self, transition):
                    return "failed"

            result = dispatch_muse_notifications(
                pending,
                FailedNotifier(),
                on_failed=lambda item: store.mark_notification_failed(
                    item.event_id, attempted_at=first_attempt
                ),
            )
            self.assertEqual(result.failed, 1)
            self.assertEqual(store.pending_notification_count(), 1)
            self.assertEqual(
                store.pending_notifications(
                    now=first_attempt + dt.timedelta(seconds=59)
                ),
                (),
            )
            retried = store.pending_notifications(
                now=first_attempt + dt.timedelta(seconds=60)
            )
            self.assertEqual(len(retried), 1)
            self.assertEqual(retried[0].event_id, pending[0].event_id)

    def test_notification_outbox_not_configured_keeps_event_without_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SQLiteRunStore(Path(directory) / "monitor.sqlite3")
            store.record_runs(
                [WorkflowRun(504, "Tests", 1, "queued", None, None, None)],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            store.record_runs(
                [WorkflowRun(504, "Tests", 1, "in_progress", None, None, None)],
                observed_at="2026-12-20T00:01:00+00:00",
            )
            pending = store.pending_notifications(
                now=dt.datetime.fromisoformat("2026-12-20T00:01:00+00:00")
            )
            summary = dispatch_muse_notifications(
                pending, NotConfiguredMuseNotifier()
            )
            self.assertEqual(summary.not_configured, 1)
            self.assertEqual(store.pending_notification_count(), 1)
            connection = sqlite3.connect(store.database_path)
            try:
                row = connection.execute(
                    "SELECT attempt_count, delivery_status FROM muse_notification_outbox"
                ).fetchone()
            finally:
                connection.close()
            self.assertEqual(row, (0, "pending"))

    def test_sqlite_state_is_recovered_by_a_new_store_after_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [WorkflowRun(77, "Tests", 7, "queued", None, None, None)],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            restarted_store = SQLiteRunStore(database)
            resumed = restarted_store.record_runs(
                [WorkflowRun(77, "Tests", 7, "in_progress", None, None, None)],
                observed_at="2026-12-20T00:15:00+00:00",
            )

            self.assertEqual(resumed.state_changes, 1)
            self.assertEqual(resumed.transitions[0].previous_status, "queued")
            connection = sqlite3.connect(database)
            try:
                history = connection.execute(
                    "SELECT status FROM run_state_history WHERE run_id = 77 ORDER BY id"
                ).fetchall()
            finally:
                connection.close()
            self.assertEqual(history, [("queued",), ("in_progress",)])

    def test_task_scheduler_creates_15_minute_task_and_pause_resume_are_safe(self):
        commands = []

        def runner(command, **kwargs):
            commands.append((command, kwargs))
            return subprocess.CompletedProcess(command, 0, "", "")

        scheduler = TaskSchedulerController(
            runner=runner,
            is_windows=True,
            python_executable=r"C:\Program Files\Python\python.exe",
            script_path=r"C:\ORIGIN Project\autopilot_monitor.py",
        )
        scheduler.install(client_id="client.id.test")
        scheduler.pause()
        scheduler.resume()

        create = commands[0][0]
        self.assertEqual(create[0:4], ["schtasks.exe", "/Create", "/TN", TASK_SCHEDULER_NAME])
        self.assertEqual(create[create.index("/SC") + 1], "MINUTE")
        self.assertEqual(
            create[create.index("/MO") + 1], str(SCHEDULE_INTERVAL_MINUTES)
        )
        self.assertIn("/IT", create)
        self.assertNotIn("/F", create)
        action = create[create.index("/TR") + 1]
        self.assertIn("--app-client-id", action)
        self.assertIn("client.id.test", action)
        self.assertIn("--repository-id", action)
        self.assertIn(str(EXPECTED_REPOSITORY_ID), action)
        self.assertNotIn("private-key", action.lower())
        self.assertNotIn("token", action.lower())
        self.assertEqual(commands[1][0][-1], "/DISABLE")
        self.assertEqual(commands[2][0][-1], "/ENABLE")
        self.assertTrue(all("/End" not in command[0] for command in commands))

    def test_task_scheduler_failures_are_redacted_and_non_windows_is_closed(self):
        commands = []

        def unavailable_runner(command, **kwargs):
            commands.append(command)
            return subprocess.CompletedProcess(command, 1, "private path", "test-secret")

        scheduler = TaskSchedulerController(
            runner=unavailable_runner,
            is_windows=True,
            python_executable="python.exe",
            script_path="autopilot_monitor.py",
        )
        with self.assertRaises(MonitorError) as caught:
            scheduler.install(client_id="client.id.test")
        self.assertEqual(caught.exception.code, "scheduler_failed")
        self.assertNotIn("test-secret", str(caught.exception))

        blocked = TaskSchedulerController(runner=unavailable_runner, is_windows=False)
        with self.assertRaises(MonitorError) as caught:
            blocked.pause()
        self.assertEqual(caught.exception.code, "scheduler_unavailable")
        self.assertEqual(len(commands), 1)

    def test_muse_notification_defaults_to_not_configured_without_network(self):
        transition = RunTransition(
            50,
            "Tests",
            "in_progress",
            None,
            "completed",
            "failure",
            "failure",
        )
        notifier = NotConfiguredMuseNotifier()
        summary = dispatch_muse_notifications([transition], notifier)
        self.assertEqual(notifier.status, "not_configured")
        self.assertEqual(summary.status, "not_configured")
        self.assertEqual(summary.not_configured, 1)
        self.assertEqual(summary.sent, 0)
        self.assertEqual(summary.failed, 0)

    def test_main_dispatches_only_recorded_state_changes_to_muse_interface(self):
        class RecordingMuseNotifier:
            status = "configured"

            def __init__(self):
                self.transitions = []

            def notify(self, transition):
                self.transitions.append(transition)
                return "sent"

        class SnapshotClient:
            def __init__(self, run):
                self.run = run

            def list_recent_runs(self, *, deadline):
                return [self.run]

        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            notifier = RecordingMuseNotifier()
            environment = {
                APP_CLIENT_ID_ENV: "client.id.test",
                REPOSITORY_ID_ENV: str(EXPECTED_REPOSITORY_ID),
            }
            for run in (
                WorkflowRun(88, "Tests", 8, "queued", None, None, None),
                WorkflowRun(88, "Tests", 8, "in_progress", None, None, None),
            ):
                code = main(
                    argv=[],
                    environ=environment,
                    stdout=io.StringIO(),
                    stderr=io.StringIO(),
                    database_path=database,
                    credential_store=MemoryPrivateKeyStore(),
                    signer_factory=FakeSigner,
                    opener=self._mock_app_auth_responses(),
                    client_factory=lambda _token, snapshot=run: SnapshotClient(snapshot),
                    muse_notifier=notifier,
                )
                self.assertEqual(code, 0)

            self.assertEqual(len(notifier.transitions), 1)
            self.assertEqual(notifier.transitions[0].previous_status, "queued")
            self.assertEqual(notifier.transitions[0].status, "in_progress")

    def test_main_retries_persisted_notification_when_run_state_is_already_saved(self):
        class SnapshotClient:
            def list_recent_runs(self, *, deadline):
                return [
                    WorkflowRun(89, "Tests", 9, "in_progress", None, None, None)
                ]

        class FailedNotifier:
            status = "configured"

            def notify(self, transition):
                self.event_id = transition.event_id
                return "failed"

        class SuccessfulNotifier:
            status = "configured"

            def notify(self, transition):
                self.event_id = transition.event_id
                return "sent"

        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [WorkflowRun(89, "Tests", 9, "queued", None, None, None)],
                observed_at="2026-12-20T00:59:00+00:00",
            )
            environment = {
                APP_CLIENT_ID_ENV: "client.id.test",
                REPOSITORY_ID_ENV: str(EXPECTED_REPOSITORY_ID),
            }
            failed_notifier = FailedNotifier()
            first_time = dt.datetime.fromisoformat("2026-12-20T01:00:00+00:00")
            with patch("autopilot_monitor._utc_now", return_value=first_time):
                first_code = main(
                    argv=[],
                    environ=environment,
                    stdout=io.StringIO(),
                    stderr=io.StringIO(),
                    database_path=database,
                    credential_store=MemoryPrivateKeyStore(),
                    signer_factory=FakeSigner,
                    opener=self._mock_app_auth_responses(),
                    client_factory=lambda _token: SnapshotClient(),
                    muse_notifier=failed_notifier,
                )
            self.assertEqual(first_code, 4)
            self.assertIsNotNone(failed_notifier.event_id)
            self.assertEqual(SQLiteRunStore(database).pending_notification_count(), 1)

            successful_notifier = SuccessfulNotifier()
            retry_time = first_time + dt.timedelta(seconds=61)
            with patch("autopilot_monitor._utc_now", return_value=retry_time):
                second_code = main(
                    argv=[],
                    environ=environment,
                    stdout=io.StringIO(),
                    stderr=io.StringIO(),
                    database_path=database,
                    credential_store=MemoryPrivateKeyStore(),
                    signer_factory=FakeSigner,
                    opener=self._mock_app_auth_responses(),
                    client_factory=lambda _token: SnapshotClient(),
                    muse_notifier=successful_notifier,
                )
            self.assertEqual(second_code, 0)
            self.assertEqual(successful_notifier.event_id, failed_notifier.event_id)
            self.assertEqual(SQLiteRunStore(database).pending_notification_count(), 0)

    def test_main_installs_schedule_from_public_configuration_without_network(self):
        class RecordingScheduler:
            def __init__(self):
                self.client_id = None

            def install(self, *, client_id):
                self.client_id = client_id

        scheduler = RecordingScheduler()
        requests = []
        output = io.StringIO()
        errors = io.StringIO()
        code = main(
            argv=["--install-schedule"],
            environ={
                APP_CLIENT_ID_ENV: "client.id.test",
                REPOSITORY_ID_ENV: str(EXPECTED_REPOSITORY_ID),
            },
            stdout=output,
            stderr=errors,
            scheduler_controller=scheduler,
            opener=lambda request, timeout: requests.append(request),
        )
        self.assertEqual(code, 0)
        self.assertEqual(scheduler.client_id, "client.id.test")
        self.assertIn("15 minutes", output.getvalue())
        self.assertEqual(errors.getvalue(), "")
        self.assertEqual(requests, [])

    def test_api_failure_exits_nonzero_without_recording_a_successful_sync(self):
        class FailingClient:
            def list_recent_runs(self, *, deadline):
                raise MonitorError("timeout")

        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            output = io.StringIO()
            errors = io.StringIO()
            code = main(
                argv=[],
                environ={
                    APP_CLIENT_ID_ENV: "client.id.test",
                    REPOSITORY_ID_ENV: str(EXPECTED_REPOSITORY_ID),
                },
                stdout=output,
                stderr=errors,
                database_path=database,
                credential_store=MemoryPrivateKeyStore(),
                signer_factory=FakeSigner,
                opener=self._mock_app_auth_responses(),
                client_factory=lambda _token: FailingClient(),
            )
            self.assertEqual(code, 2)
            self.assertIn("timeout", errors.getvalue())
            self.assertNotIn("GitHub Actions: ok", output.getvalue())
            self.assertFalse(database.exists())

    def test_app_jwt_uses_rs256_client_id_and_short_claim_window(self):
        signer = FakeSigner()
        now = 2_000_000_000
        jwt = generate_app_jwt("client.id.test", signer, now=now)
        header_part, payload_part, signature_part = jwt.split(".")

        def decode(part):
            return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))

        header = json.loads(decode(header_part))
        claims = json.loads(decode(payload_part))
        self.assertEqual(header, {"alg": "RS256", "typ": "JWT"})
        self.assertEqual(claims["iss"], "client.id.test")
        self.assertEqual(claims["iat"], now - 60)
        self.assertEqual(claims["exp"], now + 540)
        self.assertLessEqual(claims["exp"] - now, 600)
        self.assertEqual(decode(signature_part), b"test-only-signature")
        self.assertEqual(signer.messages, [f"{header_part}.{payload_part}".encode("ascii")])

    def test_production_signer_creates_verifiable_rs256_jwt(self):
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import padding, rsa

        test_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        private_pem = test_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        signer = _CryptographyRS256Signer(private_pem)
        now = 2_000_000_000
        jwt = generate_app_jwt("client.id.test", signer, now=now)
        header_part, payload_part, signature_part = jwt.split(".")

        def decode(part):
            return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))

        header = json.loads(decode(header_part))
        claims = json.loads(decode(payload_part))
        self.assertEqual(header, {"alg": "RS256", "typ": "JWT"})
        self.assertEqual(claims["iss"], "client.id.test")
        self.assertEqual(claims["iat"], now - 60)
        self.assertEqual(claims["exp"], now + 540)
        self.assertLessEqual(claims["exp"] - claims["iat"], 600)
        test_key.public_key().verify(
            decode(signature_part),
            f"{header_part}.{payload_part}".encode("ascii"),
            padding.PKCS1v15(),
            hashes.SHA256(),
        )

    def test_production_signer_rejects_non_rsa_and_invalid_keys_without_echo(self):
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        test_key = ec.generate_private_key(ec.SECP256R1())
        non_rsa_pem = test_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        for key_material in (non_rsa_pem, b"TEST-ONLY-INVALID-KEY-MARKER"):
            with self.subTest(key_kind="non-rsa" if key_material is non_rsa_pem else "invalid"):
                with self.assertRaises(MonitorError) as caught:
                    _CryptographyRS256Signer(key_material)
                self.assertEqual(caught.exception.code, "credential_invalid")
                self.assertNotIn("TEST-ONLY-INVALID-KEY-MARKER", str(caught.exception))

    def test_github_app_api_destination_allowlist_is_exact(self):
        validate_github_api_request("GET", APP_INSTALLATION_URL)
        validate_github_api_request(
            "POST", APP_INSTALLATION_TOKEN_URL.format(installation_id=23)
        )
        validate_github_api_request("GET", API_URL)
        rejected = [
            ("GET", "https://evil.example/repos/Rihiii/Origin-Project/installation"),
            ("GET", "https://api.github.com/repos/Rihiii/Other/installation"),
            ("POST", API_URL),
            ("GET", APP_INSTALLATION_TOKEN_URL.format(installation_id=23)),
            ("POST", "https://api.github.com/app/installations/0/access_tokens"),
            ("POST", "https://api.github.com/app/installations/23/access_tokens?x=1"),
        ]
        for method, url in rejected:
            with self.subTest(method=method, url=url):
                with self.assertRaises(MonitorError) as caught:
                    validate_github_api_request(method, url)
                self.assertEqual(caught.exception.code, "disallowed_endpoint")

    def test_app_token_request_is_repository_and_permission_limited_and_cached(self):
        now = [dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc)]
        payloads = [
            installation_token_payload(
                token="first-token-with-variable-length",
                expires_at="2030-01-01T01:00:00Z",
            ),
            installation_token_payload(
                token="replacement-token-has-a-different-shape",
                expires_at="2030-01-01T02:00:00Z",
            ),
        ]
        requests = []
        queue = []
        for token_payload in payloads:
            queue.extend(
                [
                    FakeResponse(json.dumps(installation_payload()).encode()),
                    FakeResponse(json.dumps(token_payload).encode(), status=201),
                ]
            )

        def opener(request, timeout):
            requests.append(request)
            if not queue:
                self.fail("unexpected HTTP request")
            return queue.pop(0)

        provider = GitHubAppTokenProvider(
            GitHubAppConfig(
                client_id="client.id.test", repository_id=EXPECTED_REPOSITORY_ID
            ),
            MemoryPrivateKeyStore(),
            opener=opener,
            signer_factory=FakeSigner,
            utc_clock=lambda: now[0],
        )
        first = provider.get_token()
        cached = provider.get_token()
        self.assertIs(first, cached)
        self.assertEqual(
            first.expires_at,
            dt.datetime(2030, 1, 1, 1, 0, tzinfo=dt.timezone.utc),
        )
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0].get_method(), "GET")
        self.assertEqual(requests[0].full_url, APP_INSTALLATION_URL)
        self.assertEqual(requests[1].get_method(), "POST")
        self.assertEqual(
            requests[1].full_url,
            APP_INSTALLATION_TOKEN_URL.format(installation_id=23),
        )
        sent = json.loads(requests[1].data.decode("utf-8"))
        self.assertEqual(sent["repository_ids"], [EXPECTED_REPOSITORY_ID])
        self.assertEqual(sent["permissions"], {"actions": "read"})

        now[0] += dt.timedelta(minutes=56)
        replacement = provider.get_token()
        self.assertEqual(replacement.value, "replacement-token-has-a-different-shape")
        self.assertEqual(len(requests), 4)
        self.assertNotIn("first-token-with-variable-length", repr(first))
        self.assertNotIn("replacement-token-has-a-different-shape", repr(replacement))

    def test_app_token_rejects_repository_outside_target(self):
        other_repository_claims = (
            {"repository_id": EXPECTED_REPOSITORY_ID + 1},
            {"full_name": "Other/Origin-Project"},
            {"full_name": "Rihiii/Other-Project"},
        )
        for repository_claims in other_repository_claims:
            with self.subTest(repository_claims=repository_claims):
                responses = [
                    FakeResponse(json.dumps(installation_payload()).encode()),
                    FakeResponse(
                        json.dumps(installation_token_payload(**repository_claims)).encode(),
                        status=201,
                    ),
                ]
                provider = self._provider(lambda request, timeout: responses.pop(0))
                with self.assertRaises(MonitorError) as caught:
                    provider.get_token()
                self.assertEqual(caught.exception.code, "auth_scope_unverified")

    def test_installation_token_uses_opaque_value_without_fixed_format_assumptions(self):
        responses = [
            FakeResponse(json.dumps(installation_payload()).encode()),
            FakeResponse(
                json.dumps(
                    installation_token_payload(
                        token="opaque token / new-shape+=",
                        expires_at="2030-01-01T01:00:00Z",
                    )
                ).encode(),
                status=201,
            ),
        ]
        token = self._provider(lambda request, timeout: responses.pop(0)).get_token()
        self.assertEqual(token.value, "opaque token / new-shape+=")

    def test_app_token_rejects_extra_or_write_permissions(self):
        for permissions in (
            {"actions": "read", "contents": "read"},
            {"actions": "write", "metadata": "read"},
        ):
            with self.subTest(permissions=permissions):
                responses = [
                    FakeResponse(json.dumps(installation_payload()).encode()),
                    FakeResponse(
                        json.dumps(installation_token_payload(permissions=permissions)).encode(),
                        status=201,
                    ),
                ]
                provider = self._provider(lambda request, timeout: responses.pop(0))
                with self.assertRaises(MonitorError) as caught:
                    provider.get_token()
                self.assertEqual(caught.exception.code, "auth_scope_unverified")

    def test_app_token_rejects_expired_or_malformed_expiry(self):
        now = dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc)
        for expiry in (
            "2029-12-31T23:59:59Z",
            "not-an-expiry",
            "2030-01-01T01:00:00",
            "2030-01-01T00:04:59Z",
            "2030-01-01T01:06:00Z",
            "2099-01-01T00:00:00Z",
        ):
            with self.subTest(expiry=expiry):
                responses = [
                    FakeResponse(json.dumps(installation_payload()).encode()),
                    FakeResponse(
                        json.dumps(installation_token_payload(expires_at=expiry)).encode(),
                        status=201,
                    ),
                ]
                provider = self._provider(
                    lambda request, timeout: responses.pop(0), now=now
                )
                with self.assertRaises(MonitorError) as caught:
                    provider.get_token()
                self.assertEqual(caught.exception.code, "auth_scope_unverified")

    def test_repository_id_mismatch_unset_or_invalid_stops_before_any_http(self):
        invalid_values = (
            "9001",
            "",
            "01489789064",
            " 1489789064 ",
            "not-a-repository-id",
        )
        for repository_id in invalid_values:
            with self.subTest(repository_id=repository_id or "unset"):
                requests = []
                with tempfile.TemporaryDirectory() as directory:
                    errors = io.StringIO()
                    environment = {APP_CLIENT_ID_ENV: "client.id.test"}
                    if repository_id:
                        environment[REPOSITORY_ID_ENV] = repository_id
                    code = main(
                        argv=[],
                        environ=environment,
                        stdout=io.StringIO(),
                        stderr=errors,
                        database_path=Path(directory) / "monitor.sqlite3",
                        credential_store=MemoryPrivateKeyStore(),
                        opener=lambda request, timeout: requests.append(request),
                    )
                self.assertEqual(code, 2)
                self.assertIn("invalid_app_config", errors.getvalue())
                self.assertEqual(requests, [])
                self.assertFalse(any(request.get_method() == "POST" for request in requests))

        with self.assertRaises(MonitorError) as caught:
            GitHubAppConfig(client_id="client.id.test", repository_id=9001)
        self.assertEqual(caught.exception.code, "invalid_app_config")

    def test_app_installation_must_be_selected_for_the_expected_owner(self):
        for bad_installation in (
            installation_payload(account="someone-else"),
            installation_payload(repository_selection="all"),
            installation_payload(permissions={"actions": "write"}),
        ):
            with self.subTest(installation=bad_installation):
                requests = []

                def opener(request, timeout):
                    requests.append(request)
                    return FakeResponse(json.dumps(bad_installation).encode())

                provider = self._provider(opener)
                with self.assertRaises(MonitorError) as caught:
                    provider.get_token()
                self.assertEqual(caught.exception.code, "auth_scope_unverified")
                self.assertEqual(len(requests), 1)

    def test_credential_manager_access_failure_fails_before_http(self):
        store = MemoryPrivateKeyStore()
        store.read_error = RuntimeError("private key contents must not escape")
        requests = []
        provider = self._provider(lambda request, timeout: requests.append(request), store=store)
        with self.assertRaises(MonitorError) as caught:
            provider.get_token()
        self.assertEqual(caught.exception.code, "credential_unavailable")
        self.assertNotIn("private key contents", str(caught.exception))
        self.assertEqual(requests, [])

    def test_unexpected_http_exception_details_are_redacted(self):
        marker = "private-response-and-exception-detail"

        def opener(request, timeout):
            raise RuntimeError(marker)

        with self.assertRaises(MonitorError) as caught:
            self._provider(opener).get_token()
        self.assertEqual(caught.exception.code, "request_failed")
        self.assertNotIn(marker, str(caught.exception))

    def test_credential_manager_uses_generic_target_and_enforces_blob_limit(self):
        self.assertEqual(WindowsCredentialManagerStore.CRED_TYPE_GENERIC, 1)
        api = FakeCredentialApi(read_value=b"test-only-key-material")
        store = WindowsCredentialManagerStore(api=api)
        self.assertEqual(store.read_private_key(), b"test-only-key-material")
        self.assertEqual(api.read_targets, ["OriginAutoPilot/GitHubApp/PrivateKey"])
        store.write_private_key(b"test-only-key-material")
        self.assertEqual(len(api.writes), 1)
        self.assertEqual(api.writes[0][1], b"test-only-key-material")

        api.writes.clear()
        with self.assertRaises(MonitorError) as caught:
            store.write_private_key(b"x" * (MAX_CREDENTIAL_BLOB_SIZE + 1))
        self.assertEqual(caught.exception.code, "credential_too_large")
        self.assertEqual(api.writes, [])

        oversized_api = FakeCredentialApi(read_value=b"x" * (MAX_CREDENTIAL_BLOB_SIZE + 1))
        with self.assertRaises(MonitorError) as caught:
            WindowsCredentialManagerStore(api=oversized_api).read_private_key()
        self.assertEqual(caught.exception.code, "credential_too_large")

    def test_private_key_import_stores_through_injected_credential_store(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test-only.pem"
            marker = b"TEST-ONLY-PEM-NOT-A-REAL-PRIVATE-KEY"
            path.write_bytes(marker)
            store = MemoryPrivateKeyStore(key=None)
            store_private_key_from_file(store, path, signer_factory=FakeSigner)
            self.assertEqual(store.writes, [marker])

    def test_private_key_import_stops_when_blob_is_too_large(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "oversized-test-fixture.pem"
            path.write_bytes(b"x" * (MAX_CREDENTIAL_BLOB_SIZE + 1))
            store = MemoryPrivateKeyStore(key=None)
            with self.assertRaises(MonitorError) as caught:
                store_private_key_from_file(store, path, signer_factory=FakeSigner)
            self.assertEqual(caught.exception.code, "credential_too_large")
            self.assertEqual(store.writes, [])

    def test_token_provider_does_not_retain_near_expiry_token_if_refresh_fails(self):
        now = [dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc)]
        queue = [
            FakeResponse(json.dumps(installation_payload()).encode()),
            FakeResponse(
                json.dumps(
                    installation_token_payload(expires_at="2030-01-01T00:10:00Z")
                ).encode(),
                status=201,
            ),
            FakeResponse(json.dumps(installation_payload()).encode()),
            FakeResponse(b"private response body", status=500),
        ]
        provider = GitHubAppTokenProvider(
            GitHubAppConfig(
                client_id="client.id.test", repository_id=EXPECTED_REPOSITORY_ID
            ),
            MemoryPrivateKeyStore(),
            opener=lambda request, timeout: queue.pop(0),
            signer_factory=FakeSigner,
            utc_clock=lambda: now[0],
        )
        original = provider.get_token()
        now[0] += dt.timedelta(minutes=6)
        with self.assertRaises(MonitorError) as caught:
            provider.get_token()
        self.assertEqual(caught.exception.code, "server_error")
        self.assertIsNone(provider._cached)
        self.assertNotIn(original.value, str(caught.exception))

    def test_app_actions_401_refreshes_once_then_retries_read(self):
        now = dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc)
        auth_responses = []
        for token in ("old-token", "new-token-with-different-format"):
            auth_responses.extend(
                [
                    FakeResponse(json.dumps(installation_payload()).encode()),
                    FakeResponse(
                        json.dumps(
                            installation_token_payload(
                                token=token, expires_at="2030-01-01T01:00:00Z"
                            )
                        ).encode(),
                        status=201,
                    ),
                ]
            )
        auth_calls = []

        def auth_opener(request, timeout):
            auth_calls.append(request)
            return auth_responses.pop(0)

        token_provider = self._provider(auth_opener, now=now)
        actions_requests = []

        def actions_opener(request, timeout):
            actions_requests.append(request)
            if len(actions_requests) == 1:
                return FakeResponse(b"", status=401)
            return FakeResponse(api_payload([api_run(61, "queued")]))

        client = GitHubAppActionsClient(
            token_provider,
            opener=actions_opener,
            utc_clock=lambda: now,
        )
        runs = client.list_recent_runs()
        self.assertEqual([run.run_id for run in runs], [61])
        self.assertEqual(len(actions_requests), 2)
        self.assertEqual(
            [request.get_header("Authorization") for request in actions_requests],
            ["Bearer old-token", "Bearer new-token-with-different-format"],
        )
        self.assertEqual(len(auth_calls), 4)

    def test_app_actions_second_401_stops_after_single_refresh(self):
        now = dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc)
        auth_responses = []
        for token in ("old-token", "new-token"):
            auth_responses.extend(
                [
                    FakeResponse(json.dumps(installation_payload()).encode()),
                    FakeResponse(
                        json.dumps(
                            installation_token_payload(
                                token=token, expires_at="2030-01-01T01:00:00Z"
                            )
                        ).encode(),
                        status=201,
                    ),
                ]
            )
        auth_calls = []
        token_provider = self._provider(
            lambda request, timeout: (auth_calls.append(request), auth_responses.pop(0))[1],
            now=now,
        )
        actions_requests = []

        def always_unauthorized(request, timeout):
            actions_requests.append(request)
            return FakeResponse(b"private API body", status=401)

        client = GitHubAppActionsClient(token_provider, opener=always_unauthorized)
        with self.assertRaises(MonitorError) as caught:
            client.list_recent_runs()
        self.assertEqual(caught.exception.code, "unauthorized")
        self.assertEqual(len(actions_requests), 2)
        self.assertEqual(len(auth_calls), 4)

    def test_app_actions_403_stops_without_token_refresh(self):
        now = dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc)
        auth_responses = [
            FakeResponse(json.dumps(installation_payload()).encode()),
            FakeResponse(
                json.dumps(
                    installation_token_payload(expires_at="2030-01-01T01:00:00Z")
                ).encode(),
                status=201,
            ),
        ]
        auth_calls = []
        provider = self._provider(
            lambda request, timeout: (auth_calls.append(request), auth_responses.pop(0))[1],
            now=now,
        )
        actions_calls = []

        def forbidden(request, timeout):
            actions_calls.append(request)
            headers = Message()
            headers["Retry-After"] = "0"
            headers["X-RateLimit-Remaining"] = "0"
            return FakeResponse(b"secret body", status=403, headers=headers)

        client = GitHubAppActionsClient(provider, opener=forbidden)
        with self.assertRaises(MonitorError) as caught:
            client.list_recent_runs()
        self.assertEqual(caught.exception.code, "forbidden")
        self.assertEqual(len(actions_calls), 1)
        self.assertEqual(len(auth_calls), 2)

    def test_success_in_progress_and_failure_runs_are_parsed_from_get(self):
        seen = {}

        def opener(request, timeout):
            seen["method"] = request.get_method()
            seen["url"] = request.full_url
            seen["authorization"] = request.get_header("Authorization")
            seen["timeout"] = timeout
            return FakeResponse(
                api_payload(
                    [
                        api_run(1, "completed", "success"),
                        api_run(2, "in_progress"),
                        api_run(3, "completed", "failure"),
                    ]
                )
            )

        client = GitHubActionsClient("unit-test-token", opener=opener)
        runs = client.list_recent_runs()

        self.assertEqual(seen["method"], "GET")
        self.assertIn("/actions/runs?per_page=100", seen["url"])
        self.assertEqual(seen["authorization"], "Bearer unit-test-token")
        self.assertEqual([run.status for run in runs], ["completed", "in_progress", "completed"])
        self.assertEqual([run.conclusion for run in runs], ["success", None, "failure"])

    def test_redirects_are_rejected_so_credentials_stay_on_api_host(self):
        request = urllib.request.Request("https://api.github.com/example", method="GET")
        redirect = _NoRedirectHandler().redirect_request(
            request,
            None,
            302,
            "Found",
            Message(),
            "https://unexpected.example/collect",
        )
        self.assertIsNone(redirect)

        provider = self._provider(
            lambda request, timeout: FakeResponse(b"redirect body must stay private", status=302)
        )
        with self.assertRaises(MonitorError) as caught:
            provider.get_token()
        self.assertEqual(caught.exception.code, "redirect_rejected")
        self.assertNotIn("redirect body", str(caught.exception))

    def test_api_url_must_match_the_exact_actions_run_list_endpoint(self):
        validate_api_url("https://api.github.com/repos/Rihiii/Origin-Project/actions/runs?per_page=100")
        invalid_urls = [
            "http://api.github.com/repos/Rihiii/Origin-Project/actions/runs?per_page=100",
            "https://evil.example/repos/Rihiii/Origin-Project/actions/runs?per_page=100",
            "https://api.github.com:444/repos/Rihiii/Origin-Project/actions/runs?per_page=100",
            "https://api.github.com/repos/other/repo/actions/runs?per_page=100",
            "https://api.github.com/repos/Rihiii/Origin-Project/actions/runs?per_page=100&token=x",
            "https://user@api.github.com/repos/Rihiii/Origin-Project/actions/runs?per_page=100",
        ]
        for url in invalid_urls:
            with self.subTest(url=url):
                opener_calls = []
                client = GitHubActionsClient(
                    "unit-test-token",
                    config=MonitorConfig(api_url=url),
                    opener=lambda *args, **kwargs: opener_calls.append((args, kwargs)),
                )
                with self.assertRaises(MonitorError) as caught:
                    client.list_recent_runs()
                self.assertEqual(caught.exception.code, "disallowed_endpoint")
                self.assertEqual(opener_calls, [])

    def test_401_is_an_error_and_never_a_success(self):
        def opener(request, timeout):
            headers = Message()
            raise urllib.error.HTTPError(
                request.full_url, 401, "unauthorized", headers, io.BytesIO(b"ignored")
            )

        client = GitHubActionsClient(
            "unit-test-token", config=MonitorConfig(max_retries=0), opener=opener
        )
        with self.assertRaises(MonitorError) as caught:
            client.list_recent_runs()
        self.assertEqual(caught.exception.code, "unauthorized")

    def test_timeout_is_reported(self):
        def opener(request, timeout):
            raise TimeoutError("private exception text is not surfaced")

        client = GitHubActionsClient(
            "unit-test-token", config=MonitorConfig(max_retries=0), opener=opener
        )
        with self.assertRaises(MonitorError) as caught:
            client.list_recent_runs()
        self.assertEqual(caught.exception.code, "timeout")

    def test_expired_deadline_does_not_start_http_request(self):
        calls = []
        client = GitHubActionsClient(
            "unit-test-token",
            opener=lambda *args, **kwargs: calls.append((args, kwargs)),
            clock=lambda: 5.0,
        )
        with self.assertRaises(MonitorError) as caught:
            client.list_recent_runs(deadline=5.0)
        self.assertEqual(caught.exception.code, "timeout")
        self.assertEqual(calls, [])

    def test_response_returning_after_deadline_is_not_accepted(self):
        now = [0.0]

        class SlowResponse(FakeResponse):
            def read(self, limit=-1):
                now[0] = 6.0
                return self.payload[:limit]

        client = GitHubActionsClient(
            "unit-test-token",
            opener=lambda request, timeout: SlowResponse(api_payload([api_run(8, "queued")])),
            clock=lambda: now[0],
        )
        with self.assertRaises(MonitorError) as caught:
            client.list_recent_runs(deadline=5.0)
        self.assertEqual(caught.exception.code, "timeout")

    def test_dns_failure_is_classified_without_exposing_exception_text(self):
        def opener(request, timeout):
            raise urllib.error.URLError(socket.gaierror("private DNS detail"))

        client = GitHubActionsClient(
            "unit-test-token", config=MonitorConfig(max_retries=0), opener=opener
        )
        with self.assertRaises(MonitorError) as caught:
            client.list_recent_runs()
        self.assertEqual(caught.exception.code, "network_error")
        self.assertNotIn("private DNS detail", str(caught.exception))

    def test_http_protocol_error_is_classified_without_traceback_data(self):
        class TruncatedResponse(FakeResponse):
            def read(self, limit=-1):
                raise http.client.IncompleteRead(b"partial private body", 12)

        client = GitHubActionsClient(
            "unit-test-token",
            config=MonitorConfig(max_retries=0),
            opener=lambda request, timeout: TruncatedResponse(b""),
        )
        with self.assertRaises(MonitorError) as caught:
            client.list_recent_runs()
        self.assertEqual(caught.exception.code, "protocol_error")
        self.assertNotIn("partial private body", str(caught.exception))

    def test_404_is_not_success_and_is_not_retried(self):
        attempts = []

        def opener(request, timeout):
            attempts.append(1)
            raise urllib.error.HTTPError(
                request.full_url, 404, "not found", Message(), io.BytesIO(b"private body")
            )

        client = GitHubActionsClient("unit-test-token", opener=opener)
        with self.assertRaises(MonitorError) as caught:
            client.list_recent_runs()
        self.assertEqual(caught.exception.code, "not_found")
        self.assertEqual(len(attempts), 1)

    def test_5xx_retries_are_bounded_and_retry_after_is_not_shortened(self):
        attempts = []
        delays = []

        def always_server_error(request, timeout):
            attempts.append(1)
            raise urllib.error.HTTPError(
                request.full_url, 503, "server error", Message(), io.BytesIO(b"private body")
            )

        client = GitHubActionsClient(
            "unit-test-token",
            config=MonitorConfig(max_retries=2),
            opener=always_server_error,
            sleeper=delays.append,
        )
        with self.assertRaises(MonitorError) as caught:
            client.list_recent_runs()
        self.assertEqual(caught.exception.code, "server_error")
        self.assertEqual(len(attempts), 3)
        self.assertEqual(delays, [0.5, 1.0])

        attempts.clear()

        def long_retry_after(request, timeout):
            attempts.append(1)
            headers = Message()
            headers["Retry-After"] = "30"
            raise urllib.error.HTTPError(
                request.full_url, 503, "server error", headers, io.BytesIO(b"private body")
            )

        client = GitHubActionsClient(
            "unit-test-token",
            config=MonitorConfig(max_retries=2, max_retry_delay_seconds=2),
            opener=long_retry_after,
            sleeper=lambda _delay: self.fail("Retry-After must not be shortened"),
        )
        with self.assertRaises(MonitorError) as caught:
            client.list_recent_runs()
        self.assertEqual(caught.exception.code, "server_error")
        self.assertEqual(len(attempts), 1)

    def test_rate_limit_honors_retry_after_then_returns_runs(self):
        attempts = []

        def opener(request, timeout):
            attempts.append(request.get_method())
            if len(attempts) == 1:
                headers = Message()
                headers["Retry-After"] = "0"
                raise urllib.error.HTTPError(
                    request.full_url, 429, "rate limited", headers, io.BytesIO(b"ignored")
                )
            return FakeResponse(api_payload([api_run(4, "queued")]))

        sleeps = []
        client = GitHubActionsClient(
            "unit-test-token",
            config=MonitorConfig(max_retries=1),
            opener=opener,
            sleeper=sleeps.append,
        )
        runs = client.list_recent_runs()
        self.assertEqual(len(runs), 1)
        self.assertEqual(attempts, ["GET", "GET"])
        self.assertEqual(sleeps, [0.0])

    def test_exhausted_rate_limit_is_not_success(self):
        def opener(request, timeout):
            headers = Message()
            headers["Retry-After"] = "0"
            raise urllib.error.HTTPError(
                request.full_url, 429, "rate limited", headers, io.BytesIO(b"ignored")
            )

        client = GitHubActionsClient(
            "unit-test-token",
            config=MonitorConfig(max_retries=0),
            opener=opener,
        )
        with self.assertRaises(MonitorError) as caught:
            client.list_recent_runs()
        self.assertEqual(caught.exception.code, "rate_limited")

    def test_github_403_is_forbidden_and_is_never_retried(self):
        attempts = []

        def opener(request, timeout):
            attempts.append(1)
            headers = Message()
            headers["X-RateLimit-Remaining"] = "0"
            headers["Retry-After"] = "0"
            raise urllib.error.HTTPError(
                request.full_url, 403, "rate limited", headers, io.BytesIO(b"ignored")
            )

        client = GitHubActionsClient(
            "unit-test-token",
            config=MonitorConfig(max_retries=1),
            opener=opener,
            sleeper=lambda _delay: None,
        )
        with self.assertRaises(MonitorError) as caught:
            client.list_recent_runs()
        self.assertEqual(caught.exception.code, "forbidden")
        self.assertEqual(len(attempts), 1)
        self.assertNotIn("ignored", str(caught.exception))

    def test_duplicate_run_is_deduplicated_and_state_change_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            store = SQLiteRunStore(database)
            queued = WorkflowRun(10, "Tests", 10, "in_progress", None, None, None)
            completed = WorkflowRun(10, "Tests", 10, "completed", "failure", None, None)

            first = store.record_runs([queued], observed_at="2026-12-19T00:00:00+00:00")
            duplicate = store.record_runs([queued], observed_at="2026-12-19T00:01:00+00:00")
            changed = store.record_runs([completed], observed_at="2026-12-19T00:02:00+00:00")

            self.assertEqual((first.new_runs, first.duplicate_runs), (1, 0))
            self.assertEqual((duplicate.new_runs, duplicate.duplicate_runs), (0, 1))
            self.assertEqual((changed.duplicate_runs, changed.state_changes), (1, 1))
            connection = sqlite3.connect(database)
            try:
                history = connection.execute(
                    "SELECT status, conclusion FROM run_state_history ORDER BY id"
                ).fetchall()
            finally:
                connection.close()
            self.assertEqual(
                history,
                [("in_progress", None), ("completed", "failure")],
            )

    def test_sqlite_corruption_fails_without_overwriting_database(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            corrupt_bytes = b"not a sqlite database"
            database.write_bytes(corrupt_bytes)
            with self.assertRaises(sqlite3.DatabaseError):
                SQLiteRunStore(database).record_runs([])
            self.assertEqual(database.read_bytes(), corrupt_bytes)

    def test_sqlite_busy_lock_times_out_and_can_be_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            store = SQLiteRunStore(database, timeout_seconds=0.05)
            store.record_runs([])
            blocker = sqlite3.connect(database, timeout=0.05, isolation_level=None)
            try:
                blocker.execute("BEGIN EXCLUSIVE")
                with self.assertRaises(sqlite3.OperationalError):
                    store.record_runs(
                        [WorkflowRun(23, "Tests", 23, "queued", None, None, None)]
                    )
            finally:
                blocker.rollback()
                blocker.close()
            summary = store.record_runs(
                [WorkflowRun(23, "Tests", 23, "queued", None, None, None)]
            )
            self.assertEqual(summary.new_runs, 1)

    def test_sqlite_transaction_rolls_back_partial_run_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            store = SQLiteRunStore(database)

            def broken_batch():
                yield WorkflowRun(24, "Tests", 24, "queued", None, None, None)
                raise RuntimeError("test-only batch failure")

            with self.assertRaisesRegex(RuntimeError, "test-only batch failure"):
                store.record_runs(broken_batch())
            connection = sqlite3.connect(database)
            try:
                count = connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            finally:
                connection.close()
            self.assertEqual(count, 0)

    def test_absent_credentials_exit_not_configured_without_creating_database(self):
        with tempfile.TemporaryDirectory() as directory:
            output = io.StringIO()
            errors = io.StringIO()
            database = Path(directory) / "monitor.sqlite3"
            with patch(
                "autopilot_monitor.resolve_credential",
                return_value=Credential("not_configured"),
            ):
                code = main(
                    argv=[],
                    environ={},
                    stdout=output,
                    stderr=errors,
                    database_path=database,
                    client_factory=lambda _token: self.fail("client must not be created"),
                )
            self.assertEqual(code, 0)
            self.assertIn("not_configured", output.getvalue())
            self.assertIn("not_configured", output.getvalue())
            self.assertEqual(errors.getvalue(), "")
            self.assertFalse(database.exists())

    def test_environment_token_requires_explicit_source_and_still_fails_closed(self):
        no_source = resolve_credential(
            {"GH_TOKEN": "environment-token"},
            which=lambda _name: None,
        )
        selected = resolve_credential(
            {
                CREDENTIAL_SOURCE_ENV: "GH_TOKEN",
                "GH_TOKEN": "environment-token",
                "ORIGIN_AUTOPILOT_GITHUB_TOKEN_SCOPE": "actions:read",
            },
            which=lambda _name: None,
        )
        self.assertEqual(no_source.status, "credential_source_unselected")
        self.assertEqual(selected.status, "auth_scope_unverified")
        self.assertEqual(selected.source, "GH_TOKEN")
        self.assertIsNone(selected.token)
        self.assertNotIn("environment-token", repr(selected))

    def test_cli_source_cannot_silently_consume_environment_token(self):
        captured = {}

        def run_process(*args, **kwargs):
            captured["env"] = kwargs["env"]
            return subprocess.CompletedProcess(args[0], 0, stdout="cli-token\n", stderr="")

        credential = resolve_credential(
            {
                CREDENTIAL_SOURCE_ENV: "github_cli",
                "GH_TOKEN": "environment-token",
                "GITHUB_TOKEN": "another-environment-token",
            },
            which=lambda _name: "gh.exe",
            run_process=run_process,
        )
        self.assertEqual(credential.status, "auth_scope_unverified")
        self.assertEqual(credential.source, "github_cli")
        self.assertIsNone(credential.token)
        self.assertNotIn("GH_TOKEN", captured["env"])
        self.assertNotIn("GITHUB_TOKEN", captured["env"])
        self.assertNotIn("environment-token", repr(credential))

        unavailable_cli = resolve_credential(
            {
                CREDENTIAL_SOURCE_ENV: "github_cli",
                "GH_TOKEN": "fallback-must-not-be-selected",
            },
            which=lambda _name: None,
        )
        self.assertEqual(unavailable_cli.status, "not_configured")
        self.assertEqual(unavailable_cli.source, "github_cli")
        self.assertIsNone(unavailable_cli.token)

    def test_selected_environment_source_is_not_replaced_by_cli_token(self):
        run_calls = []
        credential = resolve_credential(
            {
                CREDENTIAL_SOURCE_ENV: "ORIGIN_AUTOPILOT_GITHUB_TOKEN",
                "ORIGIN_AUTOPILOT_GITHUB_TOKEN": "selected-token",
                "GH_TOKEN": "other-token",
            },
            which=lambda _name: "gh.exe",
            run_process=lambda *args, **kwargs: run_calls.append(args),
        )
        self.assertEqual(credential.status, "auth_scope_unverified")
        self.assertEqual(credential.source, "ORIGIN_AUTOPILOT_GITHUB_TOKEN")
        self.assertIsNone(credential.token)
        self.assertEqual(run_calls, [])

    def test_credential_repr_redacts_token(self):
        credential = Credential("configured", "unit-test-secret", "test")
        self.assertNotIn("unit-test-secret", repr(credential))

    def test_invalid_command_line_does_not_echo_argument_values(self):
        output = io.StringIO()
        errors = io.StringIO()
        with patch("autopilot_monitor.resolve_credential") as resolver:
            code = main(
                argv=["--token", "unit-test-secret"],
                environ={},
                stdout=output,
                stderr=errors,
            )
        self.assertEqual(code, 2)
        self.assertNotIn("unit-test-secret", output.getvalue() + errors.getvalue())
        self.assertIn("values omitted", errors.getvalue())
        resolver.assert_not_called()

    @staticmethod
    def _mock_app_auth_responses(*, expiry=None):
        if expiry is None:
            expiry = (
                dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)
            ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        queue = [
            FakeResponse(json.dumps(installation_payload()).encode()),
            FakeResponse(
                json.dumps(installation_token_payload(expires_at=expiry)).encode(),
                status=201,
            ),
        ]

        def opener(request, timeout):
            if not queue:
                raise AssertionError("unexpected HTTP request")
            return queue.pop(0)

        return opener

    @staticmethod
    def _app_environment():
        return {
            APP_CLIENT_ID_ENV: "client.id.test",
            REPOSITORY_ID_ENV: str(EXPECTED_REPOSITORY_ID),
        }

    def test_scope_unverified_main_does_not_construct_client(self):
        with tempfile.TemporaryDirectory() as directory:
            output = io.StringIO()
            errors = io.StringIO()
            requests = []
            database = Path(directory) / "monitor.sqlite3"
            code = main(
                argv=[],
                environ=self._app_environment(),
                stdout=output,
                stderr=errors,
                database_path=database,
                credential_store=MemoryPrivateKeyStore(key=None),
                signer_factory=FakeSigner,
                opener=lambda request, timeout: requests.append(request),
                client_factory=lambda _token: self.fail("client must not be created"),
            )
            self.assertEqual(code, 2)
            self.assertIn("not_configured", errors.getvalue())
            self.assertEqual(requests, [])
            self.assertFalse(database.exists())

    def test_scope_marker_alone_cannot_enable_network_from_real_resolver(self):
        with tempfile.TemporaryDirectory() as directory:
            output = io.StringIO()
            errors = io.StringIO()
            code = main(
                argv=[],
                environ={
                    CREDENTIAL_SOURCE_ENV: "GH_TOKEN",
                    "GH_TOKEN": "unit-test-token",
                    "ORIGIN_AUTOPILOT_GITHUB_TOKEN_SCOPE": "actions:read",
                },
                stdout=output,
                stderr=errors,
                database_path=Path(directory) / "monitor.sqlite3",
                client_factory=lambda _token: self.fail("scope marker must not enable network"),
            )
            self.assertEqual(code, 0)
            self.assertIn("not_configured", output.getvalue())
            self.assertEqual(errors.getvalue(), "")
            self.assertNotIn("unit-test-token", output.getvalue() + errors.getvalue())
            self.assertFalse((Path(directory) / "monitor.sqlite3").exists())

    def test_untrusted_error_code_is_redacted_by_main(self):
        with tempfile.TemporaryDirectory() as directory:
            output = io.StringIO()
            errors = io.StringIO()

            class FailingClient:
                def list_recent_runs(self, *, deadline):
                    raise MonitorError("unit-test-secret")

            code = main(
                argv=[],
                environ=self._app_environment(),
                stdout=output,
                stderr=errors,
                database_path=Path(directory) / "monitor.sqlite3",
                credential_store=MemoryPrivateKeyStore(),
                signer_factory=FakeSigner,
                opener=self._mock_app_auth_responses(),
                client_factory=lambda _token: FailingClient(),
            )
            self.assertEqual(code, 2)
            self.assertNotIn("unit-test-secret", output.getvalue() + errors.getvalue())
            self.assertIn("request_failed", errors.getvalue())

    def test_stop_interrupt_releases_lock_and_reports_stopped(self):
        with tempfile.TemporaryDirectory() as directory:
            output = io.StringIO()
            errors = io.StringIO()
            database = Path(directory) / "monitor.sqlite3"
            code = main(
                argv=[],
                environ=self._app_environment(),
                stdout=output,
                stderr=errors,
                database_path=database,
                credential_store=MemoryPrivateKeyStore(),
                signer_factory=FakeSigner,
                opener=self._mock_app_auth_responses(),
                client_factory=lambda _token: _InterruptingClient(),
            )
            self.assertEqual(code, 130)
            self.assertIn("Stopped safely", output.getvalue())
            self.assertEqual(errors.getvalue(), "")
            with SingleInstanceLock(database.with_name("monitor.lock")):
                pass

    def test_single_instance_lock_refuses_second_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            lock_path = Path(directory) / "monitor.lock"
            with SingleInstanceLock(lock_path):
                with self.assertRaises(AlreadyRunning):
                    with SingleInstanceLock(lock_path):
                        self.fail("second lock must not be acquired")

    def test_lock_is_reacquired_after_process_exits_without_unlocking(self):
        with tempfile.TemporaryDirectory() as directory:
            lock_path = Path(directory) / "monitor.lock"
            module_directory = Path(__file__).resolve().parents[1]
            child_environment = {
                name: os.environ[name]
                for name in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP")
                if name in os.environ
            }
            child_environment["PYTHONPATH"] = str(module_directory)
            child_code = (
                "import os, sys; from pathlib import Path; "
                "from autopilot_monitor import SingleInstanceLock; "
                "lock = SingleInstanceLock(Path(sys.argv[1])); "
                "lock.__enter__(); os._exit(37)"
            )
            completed = subprocess.run(
                [sys.executable, "-B", "-c", child_code, str(lock_path)],
                cwd=module_directory,
                env=child_environment,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(completed.returncode, 37, completed.stderr)
            self.assertEqual(completed.stdout, "")
            with SingleInstanceLock(lock_path):
                pass

    def test_kaggle_adapter_remains_not_configured(self):
        self.assertEqual(NotConfiguredKaggleAdapter().status, "not_configured")


class _InterruptingClient:
    def list_recent_runs(self, *, deadline):
        raise KeyboardInterrupt



class SafetyControlTests(unittest.TestCase):
    def test_engage_stop_is_persistent_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            stop_path = Path(directory) / "OriginAutoPilot" / "STOP"
            output = io.StringIO()
            code = main(
                argv=["--engage-stop"],
                environ={"LOCALAPPDATA": directory},
                stdout=output,
                stderr=io.StringIO(),
            )
            self.assertEqual(code, 0)
            self.assertIn("Safety stop: engaged.", output.getvalue())
            self.assertTrue(safety_stop_is_engaged(stop_path))
            marker_before = stop_path.read_bytes()
            self.assertEqual(marker_before, b"ORIGIN_AUTOPILOT_SAFETY_STOP_V1\n")

            second_output = io.StringIO()
            second_code = main(
                argv=["--engage-stop"],
                environ={"LOCALAPPDATA": directory},
                stdout=second_output,
                stderr=io.StringIO(),
            )
            self.assertEqual(second_code, 0)
            self.assertIn("already_engaged", second_output.getvalue())
            self.assertEqual(stop_path.read_bytes(), marker_before)

    def test_stop_detection_fails_closed_when_path_cannot_be_inspected(self):
        with patch("autopilot_monitor.Path.lstat", side_effect=PermissionError):
            self.assertTrue(safety_stop_is_engaged(Path("unreadable-stop-marker")))

    def test_release_stop_only_removes_marker_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            stop_path = Path(directory) / "OriginAutoPilot" / "STOP"
            self.assertTrue(engage_safety_stop(stop_path))
            output = io.StringIO()
            code = main(
                argv=["--release-stop"],
                environ={"LOCALAPPDATA": directory},
                stdout=output,
                stderr=io.StringIO(),
            )
            self.assertEqual(code, 0)
            self.assertIn("Safety stop: released.", output.getvalue())
            self.assertFalse(safety_stop_is_engaged(stop_path))

            second_output = io.StringIO()
            second_code = main(
                argv=["--release-stop"],
                environ={"LOCALAPPDATA": directory},
                stdout=second_output,
                stderr=io.StringIO(),
            )
            self.assertEqual(second_code, 0)
            self.assertIn("already_released", second_output.getvalue())

    def test_engaged_stop_blocks_monitor_before_credentials_or_network(self):
        with tempfile.TemporaryDirectory() as directory:
            stop_path = Path(directory) / "OriginAutoPilot" / "STOP"
            engage_safety_stop(stop_path)
            output = io.StringIO()
            errors = io.StringIO()

            class ForbiddenCredentialStore:
                def read_private_key(self):
                    raise AssertionError("credential access must not occur while stopped")

            code = main(
                argv=[],
                environ={
                    APP_CLIENT_ID_ENV: "public-test-client-id",
                    REPOSITORY_ID_ENV: str(EXPECTED_REPOSITORY_ID),
                },
                stdout=output,
                stderr=errors,
                database_path=Path(directory) / "monitor.sqlite3",
                safety_stop_path=stop_path,
                credential_store=ForbiddenCredentialStore(),
                opener=lambda *_args, **_kwargs: self.fail(
                    "network must not be used while stop switch is engaged"
                ),
            )
            self.assertEqual(code, 0)
            self.assertIn("blocked_by_safety_stop", output.getvalue())
            self.assertEqual(errors.getvalue(), "")
            self.assertFalse((Path(directory) / "monitor.sqlite3").exists())

    def test_read_only_status_and_audit_remain_available_when_stopped(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [WorkflowRun(9301, "Stopped audit", 1, "queued", None, None, None)],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            stop_path = Path(directory) / "OriginAutoPilot" / "STOP"
            engage_safety_stop(stop_path)

            status_output = io.StringIO()
            status_code = main(
                argv=["--status"],
                environ={},
                stdout=status_output,
                stderr=io.StringIO(),
                database_path=database,
                safety_stop_path=stop_path,
            )
            self.assertEqual(status_code, 0)
            self.assertIn("local_database_readable", status_output.getvalue())

            audit_output = io.StringIO()
            audit_code = main(
                argv=["--audit"],
                environ={},
                stdout=audit_output,
                stderr=io.StringIO(),
                database_path=database,
                safety_stop_path=stop_path,
            )
            self.assertEqual(audit_code, 0)
            self.assertIn("AutoPilot audit: passed", audit_output.getvalue())
            self.assertTrue(safety_stop_is_engaged(stop_path))

    def test_safety_status_reports_fail_closed_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            stop_path = Path(directory) / "OriginAutoPilot" / "STOP"
            engage_safety_stop(stop_path)
            output = io.StringIO()
            code = main(
                argv=["--safety-status"],
                environ={"LOCALAPPDATA": directory},
                stdout=output,
                stderr=io.StringIO(),
            )
            self.assertEqual(code, 0)
            self.assertIn("Safety stop switch: engaged", output.getvalue())
            self.assertIn("Unknown actions: denied", output.getvalue())
            self.assertIn("Default approval provider: deny", output.getvalue())
            self.assertIn("checkpoint_overwrite", output.getvalue())

    def test_action_policy_allows_read_only_and_fails_closed_for_mutations(self):
        self.assertEqual(authorize_action("github_actions_read"), "allowed")
        self.assertEqual(authorize_action("local_status"), "allowed")
        self.assertEqual(authorize_action("local_diagnose"), "allowed")
        self.assertEqual(authorize_action("local_health_report"), "allowed")
        self.assertEqual(authorize_action("local_task_inbox_read"), "allowed")
        self.assertEqual(authorize_action("local_task_inbox_write"), "approval_required")
        self.assertEqual(
            authorize_action("local_health_history_append"),
            "approval_required",
        )
        self.assertEqual(authorize_action("github_failure_forensics"), "allowed")
        self.assertEqual(authorize_action("unknown_future_action"), "denied")
        self.assertEqual(authorize_action("checkpoint_overwrite"), "approval_required")
        self.assertEqual(authorize_action("production_deploy"), "approval_required")
        with self.assertRaises(TypeError):
            ACTION_POLICIES["unknown_future_action"] = "allowed"

        class DenyApproval:
            def approve(self, _action):
                return False

        class ApproveApproval:
            def approve(self, action):
                return action == "training_start"

        self.assertEqual(
            authorize_action("training_start", approval_provider=DenyApproval()),
            "approval_denied",
        )
        self.assertEqual(
            authorize_action("training_start", approval_provider=ApproveApproval()),
            "approved",
        )
        self.assertEqual(
            authorize_action("artifact_delete", approval_provider=ApproveApproval()),
            "approval_denied",
        )


class LocalDatabaseAuditTests(unittest.TestCase):
    def test_audit_passes_for_healthy_database_without_network_or_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            store = SQLiteRunStore(database)
            store.record_runs(
                [WorkflowRun(9201, "Audit test", 1, "queued", None, None, None)],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            before = database.read_bytes()
            output = io.StringIO()
            code = main(
                argv=["--audit"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
                opener=lambda *_args, **_kwargs: self.fail("audit must not use network"),
            )
            self.assertEqual(code, 0)
            self.assertIn("AutoPilot audit: passed", output.getvalue())
            self.assertIn("SQLite quick_check: ok", output.getvalue())
            self.assertIn("Core schema issues: 0", output.getvalue())
            self.assertIn("Muse outbox schema: valid", output.getvalue())
            self.assertIn("Foreign key violations: 0", output.getvalue())
            self.assertIn("Outbox invariant violations: 0", output.getvalue())
            self.assertIn("Repair: not performed", output.getvalue())
            self.assertEqual(database.read_bytes(), before)

    def test_audit_finds_foreign_key_violation_without_repair(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [WorkflowRun(9202, "Audit FK test", 1, "queued", None, None, None)],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            connection = sqlite3.connect(database)
            try:
                connection.execute(
                    """INSERT INTO run_state_history
                       (run_id, status, conclusion, observed_at)
                       VALUES (999999, 'queued', NULL, '2026-12-20T00:01:00+00:00')"""
                )
                connection.commit()
            finally:
                connection.close()
            before = database.read_bytes()
            output = io.StringIO()
            code = main(
                argv=["--audit"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
            )
            self.assertEqual(code, 2)
            self.assertIn("AutoPilot audit: failed", output.getvalue())
            self.assertIn("Foreign key violations: 1", output.getvalue())
            self.assertIn("Repair: not performed", output.getvalue())
            self.assertEqual(database.read_bytes(), before)

    def test_audit_finds_invalid_outbox_retry_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            store = SQLiteRunStore(database)
            store.record_runs(
                [WorkflowRun(9203, "Audit retry test", 1, "queued", None, None, None)],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            changed = store.record_runs(
                [WorkflowRun(9203, "Audit retry test", 1, "in_progress", None, None, None)],
                observed_at="2026-12-20T00:01:00+00:00",
            )
            connection = sqlite3.connect(database)
            try:
                connection.execute(
                    """UPDATE muse_notification_outbox
                       SET attempt_count = 1, last_attempt_at = NULL
                       WHERE event_id = ?""",
                    (changed.transitions[0].event_id,),
                )
                connection.commit()
            finally:
                connection.close()
            before = database.read_bytes()
            output = io.StringIO()
            code = main(
                argv=["--audit"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
            )
            self.assertEqual(code, 2)
            self.assertIn("Outbox invariant violations: 1", output.getvalue())
            self.assertEqual(database.read_bytes(), before)

    def test_audit_accepts_legacy_database_without_optional_outbox(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "legacy.sqlite3"
            SQLiteRunStore(database).record_runs(
                [WorkflowRun(9204, "Legacy audit test", 1, "queued", None, None, None)],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            connection = sqlite3.connect(database)
            try:
                connection.execute("DROP TABLE muse_notification_outbox")
                connection.commit()
            finally:
                connection.close()
            before = database.read_bytes()
            output = io.StringIO()
            code = main(
                argv=["--audit"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
            )
            self.assertEqual(code, 0)
            self.assertIn("AutoPilot audit: passed", output.getvalue())
            self.assertIn("Muse outbox schema: missing_optional", output.getvalue())
            self.assertEqual(database.read_bytes(), before)

    def test_audit_with_missing_database_does_not_create_it(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "not-created.sqlite3"
            output = io.StringIO()
            code = main(
                argv=["--audit"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
            )
            self.assertEqual(code, 2)
            self.assertIn("Reason: no_local_database", output.getvalue())
            self.assertFalse(database.exists())


class LocalAnomalyDiagnosisTests(unittest.TestCase):
    def test_diagnose_reports_healthy_recent_database_without_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [WorkflowRun(9401, "Healthy", 1, "completed", "success", None,
                             "2026-12-20T00:05:00+00:00")],
                observed_at="2026-12-20T00:05:00+00:00",
            )
            before = database.read_bytes()
            output = io.StringIO()
            code = main(
                argv=["--diagnose"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
                utc_clock=lambda: dt.datetime.fromisoformat("2026-12-20T00:10:00+00:00"),
                opener=lambda *_args, **_kwargs: self.fail("diagnosis must not use network"),
            )
            self.assertEqual(code, 0)
            self.assertIn("AutoPilot diagnosis: healthy", output.getvalue())
            self.assertIn("Findings: none", output.getvalue())
            self.assertIn("Actions taken: none", output.getvalue())
            self.assertEqual(database.read_bytes(), before)

    def test_diagnose_flags_stale_monitor_observation(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [WorkflowRun(9402, "Stale monitor", 1, "queued", None, None, None)],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            output = io.StringIO()
            code = diagnose_local_database(
                database,
                stdout=output,
                now=dt.datetime.fromisoformat("2026-12-20T00:46:00+00:00"),
            )
            self.assertEqual(code, 1)
            self.assertIn("monitor_observation_stale", output.getvalue())

    def test_diagnose_flags_long_running_in_progress_run(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [WorkflowRun(9403, "Long running", 1, "in_progress", None, None,
                             "2026-12-19T21:00:00+00:00")],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            output = io.StringIO()
            code = diagnose_local_database(
                database,
                stdout=output,
                now=dt.datetime.fromisoformat("2026-12-20T00:00:00+00:00"),
            )
            self.assertEqual(code, 1)
            self.assertIn("long_running_execution", output.getvalue())

    def test_diagnose_flags_three_consecutive_completed_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            runs = [
                WorkflowRun(9410 + run_number, "Failing workflow", run_number,
                           "completed", "failure", None,
                           "2026-12-20T00:05:00+00:00")
                for run_number in (1, 2, 3)
            ]
            SQLiteRunStore(database).record_runs(
                runs, observed_at="2026-12-20T00:05:00+00:00"
            )
            output = io.StringIO()
            code = diagnose_local_database(
                database,
                stdout=output,
                now=dt.datetime.fromisoformat("2026-12-20T00:10:00+00:00"),
            )
            self.assertEqual(code, 1)
            self.assertIn("consecutive_workflow_failures", output.getvalue())
            self.assertIn("Failing workflow", output.getvalue())

    def test_diagnose_flags_outbox_backlog_and_repeated_delivery_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            store = SQLiteRunStore(database)
            store.record_runs(
                [WorkflowRun(9420, "Outbox pressure", 1, "queued", None, None, None)],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            store.record_runs(
                [WorkflowRun(9420, "Outbox pressure", 1, "in_progress", None, None, None)],
                observed_at="2026-12-20T00:01:00+00:00",
            )
            connection = sqlite3.connect(database)
            try:
                for event_id in range(2, OUTBOX_BACKLOG_WARNING_LIMIT + 1):
                    connection.execute(
                        """INSERT INTO muse_notification_outbox (
                               run_id, workflow_name, previous_status,
                               previous_conclusion, status, conclusion, outcome,
                               observed_at, delivery_status, attempt_count,
                               next_attempt_at, last_attempt_at, last_error_code
                           ) VALUES (?, ?, 'queued', NULL, 'in_progress', NULL,
                                     'in_progress', ?, 'pending', 5, ?, ?, 'delivery_failed')""",
                        (
                            9420,
                            "Outbox pressure",
                            "2026-12-20T00:01:00+00:00",
                            "2026-12-20T00:10:00+00:00",
                            "2026-12-20T00:09:00+00:00",
                        ),
                    )
                connection.commit()
            finally:
                connection.close()

            output = io.StringIO()
            code = diagnose_local_database(
                database,
                stdout=output,
                now=dt.datetime.fromisoformat("2026-12-20T00:10:00+00:00"),
            )
            self.assertEqual(code, 1)
            self.assertIn("outbox_backlog_high", output.getvalue())
            self.assertIn("outbox_retries_exhausting", output.getvalue())
            self.assertIn(f"pending={OUTBOX_BACKLOG_WARNING_LIMIT}", output.getvalue())

    def test_diagnose_remains_available_while_safety_stop_is_engaged(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [WorkflowRun(9430, "Stopped diagnosis", 1, "completed", "success",
                             None, "2026-12-20T00:05:00+00:00")],
                observed_at="2026-12-20T00:05:00+00:00",
            )
            stop_path = Path(directory) / "OriginAutoPilot" / "STOP"
            engage_safety_stop(stop_path)
            output = io.StringIO()
            code = main(
                argv=["--diagnose"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
                safety_stop_path=stop_path,
                utc_clock=lambda: dt.datetime.fromisoformat("2026-12-20T00:10:00+00:00"),
            )
            self.assertEqual(code, 0)
            self.assertIn("AutoPilot diagnosis: healthy", output.getvalue())
            self.assertTrue(safety_stop_is_engaged(stop_path))

    def test_diagnose_with_missing_database_returns_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "not-created.sqlite3"
            output = io.StringIO()
            code = diagnose_local_database(
                database,
                stdout=output,
                now=dt.datetime.fromisoformat("2026-12-20T00:10:00+00:00"),
            )
            self.assertEqual(code, 2)
            self.assertIn("no_local_database", output.getvalue())
            self.assertFalse(database.exists())


    def test_diagnose_json_includes_severity_recommendations_and_run_links(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            runs = [
                WorkflowRun(
                    9410 + run_number,
                    "Failing workflow",
                    run_number,
                    "completed",
                    "failure",
                    None,
                    "2026-12-20T00:05:00+00:00",
                )
                for run_number in (1, 2, 3)
            ]
            SQLiteRunStore(database).record_runs(
                runs, observed_at="2026-12-20T00:05:00+00:00"
            )
            before = database.read_bytes()
            output = io.StringIO()
            code = main(
                argv=["--diagnose-json"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
                utc_clock=lambda: dt.datetime.fromisoformat(
                    "2026-12-20T00:10:00+00:00"
                ),
                opener=lambda *_args, **_kwargs: self.fail(
                    "JSON diagnosis must not use network"
                ),
            )

            self.assertEqual(code, 1)
            report = json.loads(output.getvalue())
            self.assertEqual(report["schema_version"], 1)
            self.assertEqual(report["status"], "attention_required")
            self.assertEqual(report["decision"], "manual_review_required")
            self.assertEqual(report["overall_severity"], "high")
            self.assertTrue(report["read_only"])
            self.assertFalse(report["network_accessed"])
            self.assertFalse(report["automatic_actions_allowed"])
            self.assertEqual(report["actions_taken"], [])
            self.assertEqual(report["finding_count"], 1)
            finding = report["findings"][0]
            self.assertEqual(finding["severity"], "high")
            self.assertEqual(finding["code"], "consecutive_workflow_failures")
            self.assertEqual(finding["automatic_action"], "none")
            self.assertIn("earliest failing job step", finding["recommended_action"])
            runs_in_evidence = finding["evidence"]["workflows"][0]["runs"]
            self.assertEqual(
                [item["run_id"] for item in runs_in_evidence],
                [9413, 9412, 9411],
            )
            self.assertEqual(
                runs_in_evidence[0]["url"],
                "https://github.com/Rihiii/Origin-Project/actions/runs/9413",
            )
            self.assertEqual(database.read_bytes(), before)

    def test_diagnose_json_reports_medium_severity_and_stale_age(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [WorkflowRun(9441, "Stale monitor", 1, "queued", None, None, None)],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            output = io.StringIO()
            code = diagnose_local_database(
                database,
                stdout=output,
                now=dt.datetime.fromisoformat("2026-12-20T00:46:00+00:00"),
                output_format="json",
            )

            self.assertEqual(code, 1)
            report = json.loads(output.getvalue())
            self.assertEqual(report["overall_severity"], "medium")
            finding = report["findings"][0]
            self.assertEqual(finding["code"], "monitor_observation_stale")
            self.assertEqual(finding["evidence"]["age_minutes"], 46.0)
            self.assertEqual(finding["evidence"]["threshold_minutes"], 45)
            self.assertTrue(finding["recommended_action"])

    def test_diagnose_json_missing_database_returns_structured_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "not-created.sqlite3"
            output = io.StringIO()
            code = diagnose_local_database(
                database,
                stdout=output,
                now=dt.datetime.fromisoformat("2026-12-20T00:10:00+00:00"),
                output_format="json",
            )

            self.assertEqual(code, 2)
            report = json.loads(output.getvalue())
            self.assertEqual(report["status"], "unavailable")
            self.assertEqual(report["reason"], "no_local_database")
            self.assertFalse(report["automatic_actions_allowed"])
            self.assertEqual(report["actions_taken"], [])
            self.assertFalse(database.exists())


class GitHubFailureForensicsTests(unittest.TestCase):
    def test_jobs_endpoint_is_exactly_allowlisted(self):
        allowed = (
            "https://api.github.com/repos/Rihiii/Origin-Project/"
            "actions/runs/12345/jobs?per_page=100"
        )
        validate_github_api_request("GET", allowed)
        rejected = [
            "https://api.github.com/repos/other/repo/actions/runs/12345/jobs?per_page=100",
            "https://api.github.com/repos/Rihiii/Origin-Project/actions/runs/12345/jobs?per_page=50",
            "https://api.github.com/repos/Rihiii/Origin-Project/actions/runs/12345/jobs?per_page=100&foo=bar",
            "https://api.github.com/repos/Rihiii/Origin-Project/actions/runs/0/jobs?per_page=100",
            "http://api.github.com/repos/Rihiii/Origin-Project/actions/runs/12345/jobs?per_page=100",
        ]
        for url in rejected:
            with self.subTest(url=url), self.assertRaises(MonitorError):
                validate_github_api_request("GET", url)

    def test_get_run_jobs_parses_only_safe_job_and_step_metadata(self):
        payload = {
            "total_count": 1,
            "jobs": [
                {
                    "id": 8123,
                    "name": "Unit tests",
                    "status": "completed",
                    "conclusion": "failure",
                    "started_at": "2026-12-20T00:00:00Z",
                    "completed_at": "2026-12-20T00:01:00Z",
                    "steps": [
                        {
                            "name": "Install dependencies",
                            "number": 1,
                            "status": "completed",
                            "conclusion": "success",
                        },
                        {
                            "name": "Run unit tests\nshould be one line",
                            "number": 2,
                            "status": "completed",
                            "conclusion": "failure",
                        },
                    ],
                }
            ],
        }
        request_urls = []

        def opener(request, timeout):
            request_urls.append(request.full_url)
            return FakeResponse(json.dumps(payload).encode("utf-8"))

        client = GitHubActionsClient(
            "test-token",
            opener=opener,
            clock=lambda: 100.0,
        )
        total_count, jobs = client.get_run_jobs(12345, deadline=110.0)

        self.assertEqual(total_count, 1)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].job_id, 8123)
        self.assertEqual(jobs[0].conclusion, "failure")
        self.assertEqual(jobs[0].steps[1].conclusion, "failure")
        self.assertNotIn("\n", jobs[0].steps[1].name)
        self.assertEqual(
            request_urls,
            [
                "https://api.github.com/repos/Rihiii/Origin-Project/"
                "actions/runs/12345/jobs?per_page=100"
            ],
        )

    def test_forensics_command_reports_failed_steps_without_mutating_database(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [
                    WorkflowRun(
                        9501,
                        "ORIGIN tests",
                        1483,
                        "completed",
                        "failure",
                        "https://github.com/Rihiii/Origin-Project/actions/runs/9501",
                        "2026-12-19T08:13:00Z",
                    )
                ],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            before = database.read_bytes()
            requests = []
            payloads = [
                installation_payload(),
                installation_token_payload(),
                {
                    "total_count": 2,
                    "jobs": [
                        {
                            "id": 8123,
                            "name": "test",
                            "status": "completed",
                            "conclusion": "failure",
                            "started_at": "2026-12-19T08:12:51Z",
                            "completed_at": "2026-12-19T08:12:59Z",
                            "steps": [
                                {
                                    "name": "Run unit tests",
                                    "number": 3,
                                    "status": "completed",
                                    "conclusion": "failure",
                                }
                            ],
                        },
                        {
                            "id": 8124,
                            "name": "torch-backend",
                            "status": "completed",
                            "conclusion": "failure",
                            "started_at": "2026-12-19T08:12:51Z",
                            "completed_at": "2026-12-19T08:12:59Z",
                            "steps": [],
                        },
                    ],
                },
            ]

            def opener(request, timeout):
                requests.append((request.get_method(), request.full_url))
                return FakeResponse(
                    json.dumps(payloads.pop(0)).encode("utf-8"),
                    status=201 if request.get_method() == "POST" else 200,
                )

            output = io.StringIO()
            errors = io.StringIO()
            code = main(
                argv=["--forensics", "9501"],
                environ={
                    APP_CLIENT_ID_ENV: "client.id.test",
                    REPOSITORY_ID_ENV: str(EXPECTED_REPOSITORY_ID),
                },
                stdout=output,
                stderr=errors,
                database_path=database,
                safety_stop_path=Path(directory) / "STOP",
                credential_store=MemoryPrivateKeyStore(),
                signer_factory=FakeSigner,
                opener=opener,
                utc_clock=lambda: dt.datetime.fromisoformat(
                    "2030-01-01T00:00:00+00:00"
                ),
                monotonic_clock=lambda: 100.0,
            )

            self.assertEqual(code, 0)
            self.assertEqual(errors.getvalue(), "")
            report = json.loads(output.getvalue())
            self.assertEqual(report["status"], "ok")
            self.assertEqual(report["run"]["run_id"], 9501)
            self.assertEqual(report["summary"]["total_job_count"], 2)
            self.assertEqual(report["summary"]["failed_job_count"], 2)
            self.assertEqual(report["summary"]["failed_step_count"], 1)
            self.assertFalse(report["summary"]["jobs_truncated"])
            self.assertFalse(report["raw_logs_requested"])
            self.assertFalse(report["raw_logs_stored"])
            self.assertFalse(report["automatic_actions_allowed"])
            self.assertEqual(report["actions_taken"], [])
            self.assertEqual(
                report["jobs"][0]["url"],
                "https://github.com/Rihiii/Origin-Project/actions/runs/9501/job/8123",
            )
            self.assertTrue(report["jobs"][0]["steps"][0]["failed"])
            self.assertEqual(
                requests,
                [
                    (
                        "GET",
                        "https://api.github.com/repos/Rihiii/Origin-Project/installation",
                    ),
                    (
                        "POST",
                        "https://api.github.com/app/installations/23/access_tokens",
                    ),
                    (
                        "GET",
                        "https://api.github.com/repos/Rihiii/Origin-Project/"
                        "actions/runs/9501/jobs?per_page=100",
                    ),
                ],
            )
            self.assertEqual(database.read_bytes(), before)
            self.assertEqual(payloads, [])


    def test_forensics_client_refreshes_token_once_after_401(self):
        first = InstallationToken(
            "first-token", dt.datetime.fromisoformat("2030-01-01T01:00:00+00:00")
        )
        second = InstallationToken(
            "second-token", dt.datetime.fromisoformat("2030-01-01T01:00:00+00:00")
        )

        class TokenProvider:
            def __init__(self):
                self.tokens = [first, second]
                self.invalidated = []

            def get_token(self, *, deadline=None):
                return self.tokens.pop(0)

            def invalidate(self, token):
                self.invalidated.append(token)

        class JobsClient:
            def __init__(self, token):
                self.token = token

            def get_run_jobs(self, _run_id, *, deadline=None):
                if self.token == "first-token":
                    raise MonitorError("unauthorized")
                return 1, ()

        provider = TokenProvider()
        calls = []
        client = GitHubAppActionsClient(
            provider,
            client_factory=lambda token: (calls.append(token) or JobsClient(token)),
            clock=lambda: 100.0,
        )
        total_count, jobs = client.get_run_jobs(9504, deadline=110.0)

        self.assertEqual(total_count, 1)
        self.assertEqual(jobs, ())
        self.assertEqual(calls, ["first-token", "second-token"])
        self.assertEqual(provider.invalidated, [first])

    def test_forensics_rejects_non_failure_run_before_network(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [
                    WorkflowRun(
                        9505, "ORIGIN tests", 1486, "completed", "success", None, None
                    )
                ],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            output = io.StringIO()
            errors = io.StringIO()
            code = main(
                argv=["--forensics", "9505"],
                environ={
                    APP_CLIENT_ID_ENV: "client.id.test",
                    REPOSITORY_ID_ENV: str(EXPECTED_REPOSITORY_ID),
                },
                stdout=output,
                stderr=errors,
                database_path=database,
                safety_stop_path=Path(directory) / "STOP",
                credential_store=MemoryPrivateKeyStore(),
                signer_factory=FakeSigner,
                opener=lambda *_args, **_kwargs: self.fail(
                    "successful run must not trigger forensics network access"
                ),
                utc_clock=lambda: dt.datetime.fromisoformat(
                    "2030-01-01T00:00:00+00:00"
                ),
                monotonic_clock=lambda: 100.0,
            )
            self.assertEqual(code, 2)
            self.assertIn("run_not_failed", errors.getvalue())
            self.assertEqual(output.getvalue(), "")

    def test_forensics_requires_a_locally_recorded_failed_run_before_network(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [
                    WorkflowRun(
                        9502, "ORIGIN tests", 1484, "completed", "success", None, None
                    )
                ],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            output = io.StringIO()
            errors = io.StringIO()
            code = main(
                argv=["--forensics", "999999"],
                environ={
                    APP_CLIENT_ID_ENV: "client.id.test",
                    REPOSITORY_ID_ENV: str(EXPECTED_REPOSITORY_ID),
                },
                stdout=output,
                stderr=errors,
                database_path=database,
                safety_stop_path=Path(directory) / "STOP",
                credential_store=MemoryPrivateKeyStore(),
                signer_factory=FakeSigner,
                opener=lambda *_args, **_kwargs: self.fail(
                    "unknown local run must not access the network"
                ),
                utc_clock=lambda: dt.datetime.fromisoformat(
                    "2030-01-01T00:00:00+00:00"
                ),
                monotonic_clock=lambda: 100.0,
            )
            self.assertEqual(code, 2)
            self.assertIn("run_not_found", errors.getvalue())
            self.assertEqual(output.getvalue(), "")

    def test_forensics_is_blocked_by_safety_stop_before_network(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [
                    WorkflowRun(
                        9503, "ORIGIN tests", 1485, "completed", "failure", None, None
                    )
                ],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            stop_path = Path(directory) / "STOP"
            engage_safety_stop(stop_path)
            output = io.StringIO()
            code = main(
                argv=["--forensics", "9503"],
                environ={
                    APP_CLIENT_ID_ENV: "client.id.test",
                    REPOSITORY_ID_ENV: str(EXPECTED_REPOSITORY_ID),
                },
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
                safety_stop_path=stop_path,
                opener=lambda *_args, **_kwargs: self.fail(
                    "safety stop must block forensics network access"
                ),
            )
            self.assertEqual(code, 0)
            self.assertIn("blocked_by_safety_stop", output.getvalue())
            self.assertTrue(safety_stop_is_engaged(stop_path))



class OperationalHealthReportTests(unittest.TestCase):
    def test_health_json_reports_healthy_state_without_network_or_database_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [WorkflowRun(9801, "Health test", 1, "queued", None, None, None)],
                observed_at="2030-01-01T00:00:00+00:00",
            )
            before = database.read_bytes()
            output = io.StringIO()
            errors = io.StringIO()
            code = main(
                argv=["--health-json"],
                environ={},
                stdout=output,
                stderr=errors,
                database_path=database,
                safety_stop_path=Path(directory) / "STOP",
                opener=lambda *_args, **_kwargs: self.fail(
                    "health report must not use network"
                ),
                utc_clock=lambda: dt.datetime.fromisoformat(
                    "2030-01-01T00:01:00+00:00"
                ),
            )
            report = json.loads(output.getvalue())
            self.assertEqual(code, 0)
            self.assertEqual(errors.getvalue(), "")
            self.assertEqual(report["status"], "healthy")
            self.assertEqual(report["decision"], "no_action_required")
            self.assertTrue(report["database"]["present"])
            self.assertEqual(report["database"]["audit"]["status"], "passed")
            self.assertEqual(report["database"]["audit"]["core_schema_issues"], 0)
            self.assertIsInstance(report["database"]["audit"]["foreign_key_violations"], int)
            self.assertEqual(report["monitor"]["diagnosis_status"], "healthy")
            self.assertEqual(report["integrations"]["github_authentication"], "not_checked_offline")
            self.assertTrue(report["read_only"])
            self.assertFalse(report["network_accessed"])
            self.assertFalse(report["automatic_actions_allowed"])
            self.assertEqual(report["actions_taken"], [])
            self.assertNotIn(str(database), output.getvalue())
            self.assertEqual(database.read_bytes(), before)

    def test_health_json_surfaces_consecutive_failures_for_manual_review(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [
                    WorkflowRun(9811, "Failing workflow", 1, "completed", "failure", None, None),
                    WorkflowRun(9812, "Failing workflow", 2, "completed", "failure", None, None),
                    WorkflowRun(9813, "Failing workflow", 3, "completed", "failure", None, None),
                ],
                observed_at="2030-01-01T00:00:00+00:00",
            )
            output = io.StringIO()
            code = main(
                argv=["--health-json"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
                safety_stop_path=Path(directory) / "STOP",
                utc_clock=lambda: dt.datetime.fromisoformat(
                    "2030-01-01T00:01:00+00:00"
                ),
                opener=lambda *_args, **_kwargs: self.fail("must remain offline"),
            )
            report = json.loads(output.getvalue())
            self.assertEqual(code, 1)
            self.assertEqual(report["status"], "attention_required")
            self.assertEqual(report["decision"], "manual_review_required")
            self.assertIn(
                "consecutive_workflow_failures",
                [item["code"] for item in report["monitor"]["findings"]],
            )
            self.assertEqual(report["actions_taken"], [])

    def test_health_json_reports_safe_stopped_state_but_keeps_local_checks_available(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [WorkflowRun(9821, "Stopped health test", 1, "queued", None, None, None)],
                observed_at="2030-01-01T00:00:00+00:00",
            )
            stop_path = Path(directory) / "STOP"
            engage_safety_stop(stop_path)
            output = io.StringIO()
            code = main(
                argv=["--health-json"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
                safety_stop_path=stop_path,
                utc_clock=lambda: dt.datetime.fromisoformat(
                    "2030-01-01T00:01:00+00:00"
                ),
                opener=lambda *_args, **_kwargs: self.fail("health check must not use network"),
            )
            report = json.loads(output.getvalue())
            self.assertEqual(code, 0)
            self.assertEqual(report["status"], "safe_stopped")
            self.assertEqual(report["safety"]["stop_switch"], "engaged")
            self.assertFalse(report["safety"]["github_network_permitted_by_stop_switch"])
            self.assertTrue(safety_stop_is_engaged(stop_path))

    def test_health_json_reports_missing_database_without_creating_it(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "missing.sqlite3"
            output = io.StringIO()
            code = main(
                argv=["--health-json"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
                safety_stop_path=Path(directory) / "STOP",
                opener=lambda *_args, **_kwargs: self.fail("health check must not use network"),
            )
            report = json.loads(output.getvalue())
            self.assertEqual(code, 2)
            self.assertEqual(report["status"], "unavailable")
            self.assertFalse(report["database"]["present"])
            self.assertFalse(database.exists())
            self.assertFalse(report["network_accessed"])

    def test_health_json_reports_corrupt_database_as_attention_without_exposing_path(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "corrupt.sqlite3"
            database.write_bytes(b"not a sqlite database")
            output = io.StringIO()
            code = main(
                argv=["--health-json"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
                safety_stop_path=Path(directory) / "STOP",
                opener=lambda *_args, **_kwargs: self.fail("health check must not use network"),
            )
            report = json.loads(output.getvalue())
            self.assertEqual(code, 1)
            self.assertEqual(report["status"], "attention_required")
            self.assertEqual(report["database"]["audit"]["status"], "failed")
            self.assertNotIn(str(database), output.getvalue())
            self.assertEqual(report["actions_taken"], [])



class HealthHistoryTests(unittest.TestCase):
    @staticmethod
    def make_payload(evaluated_at, *, status="healthy", findings=None, severity="none"):
        return {
            "schema_version": 1,
            "evaluated_at": evaluated_at,
            "status": status,
            "decision": "manual_review_required" if status == "attention_required" else "no_action_required",
            "database": {"audit": {"status": "passed"}},
            "monitor": {
                "diagnosis_status": status,
                "overall_severity": severity,
                "findings": list(findings or []),
            },
            "safety": {"stop_switch": "released"},
            "integrations": {
                "github_authentication": "not_checked_offline",
                "muse_notification_sender": "not_configured",
                "kaggle": "not_configured",
            },
        }

    def test_history_json_records_baseline_without_mutating_monitor_database(self):
        with tempfile.TemporaryDirectory() as directory:
            monitor_database = Path(directory) / "monitor.sqlite3"
            history_database = Path(directory) / "health-history.sqlite3"
            SQLiteRunStore(monitor_database).record_runs(
                [WorkflowRun(9901, "History test", 1, "queued", None, None, None)],
                observed_at="2030-01-01T00:00:00+00:00",
            )
            before = monitor_database.read_bytes()
            output = io.StringIO()
            errors = io.StringIO()
            code = main(
                argv=["--health-history-json"],
                environ={},
                stdout=output,
                stderr=errors,
                database_path=monitor_database,
                health_history_path=history_database,
                safety_stop_path=Path(directory) / "STOP",
                utc_clock=lambda: dt.datetime.fromisoformat(
                    "2030-01-01T00:01:00+00:00"
                ),
                opener=lambda *_args, **_kwargs: self.fail(
                    "health history must not use network"
                ),
            )
            report = json.loads(output.getvalue())
            self.assertEqual(code, 0)
            self.assertEqual(errors.getvalue(), "")
            self.assertEqual(report["health"]["status"], "healthy")
            self.assertTrue(report["history"]["recorded"])
            self.assertTrue(report["history"]["baseline"])
            self.assertEqual(report["history"]["snapshot_count"], 1)
            self.assertFalse(report["network_accessed"])
            self.assertFalse(report["automatic_actions_allowed"])
            self.assertEqual(report["actions_taken"], [])
            self.assertTrue(report["read_only_monitor_database"])
            self.assertEqual(monitor_database.read_bytes(), before)
            connection = sqlite3.connect(history_database)
            try:
                count = connection.execute(
                    "SELECT COUNT(*) FROM health_snapshots"
                ).fetchone()[0]
            finally:
                connection.close()
            self.assertEqual(count, 1)

    def test_history_store_classifies_new_continuing_and_resolved_findings(self):
        with tempfile.TemporaryDirectory() as directory:
            store = HealthHistoryStore(Path(directory) / "health-history.sqlite3")
            baseline = self.make_payload("2030-01-01T00:00:00+00:00")
            first = store.record_snapshot(baseline)
            self.assertTrue(first["baseline"])
            self.assertEqual(first["finding_changes"]["new"], [])

            finding = {
                "code": "consecutive_workflow_failures",
                "severity": "high",
                "message": "Workflow has consecutive failures.",
                "evidence": {
                    "workflows": [{"workflow_name": "ORIGIN tests"}],
                },
            }
            warning = self.make_payload(
                "2030-01-01T00:01:00+00:00",
                status="attention_required",
                findings=[finding],
                severity="high",
            )
            second = store.record_snapshot(warning)
            self.assertTrue(second["changed"])
            self.assertTrue(second["status_transition"]["changed"])
            self.assertEqual(
                [item["code"] for item in second["finding_changes"]["new"]],
                ["consecutive_workflow_failures"],
            )

            updated_message = dict(finding)
            updated_message["message"] = "The same workflow is still failing."
            third = store.record_snapshot(
                self.make_payload(
                    "2030-01-01T00:02:00+00:00",
                    status="attention_required",
                    findings=[updated_message],
                    severity="high",
                )
            )
            self.assertFalse(third["changed"])
            self.assertEqual(
                [item["code"] for item in third["finding_changes"]["continuing"]],
                ["consecutive_workflow_failures"],
            )
            self.assertEqual(third["finding_changes"]["new"], [])

            fourth = store.record_snapshot(
                self.make_payload("2030-01-01T00:03:00+00:00")
            )
            self.assertTrue(fourth["changed"])
            self.assertEqual(
                [item["code"] for item in fourth["finding_changes"]["resolved"]],
                ["consecutive_workflow_failures"],
            )
            self.assertEqual(fourth["snapshot_count"], 4)

    def test_history_store_reports_severity_changes_for_same_finding(self):
        with tempfile.TemporaryDirectory() as directory:
            store = HealthHistoryStore(Path(directory) / "health-history.sqlite3")
            medium = {
                "code": "monitor_observation_stale",
                "severity": "medium",
                "message": "Monitor observation is stale.",
                "evidence": {},
            }
            store.record_snapshot(
                self.make_payload(
                    "2030-01-01T00:00:00+00:00",
                    status="attention_required",
                    findings=[medium],
                    severity="medium",
                )
            )
            high = dict(medium)
            high["severity"] = "high"
            result = store.record_snapshot(
                self.make_payload(
                    "2030-01-01T00:01:00+00:00",
                    status="attention_required",
                    findings=[high],
                    severity="high",
                )
            )
            self.assertTrue(result["changed"])
            self.assertEqual(
                result["finding_changes"]["severity_changed"],
                [{
                    "code": "monitor_observation_stale",
                    "from": "medium",
                    "to": "high",
                }],
            )

    def test_history_store_rejects_unrecognized_existing_database_without_modifying_it(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "health-history.sqlite3"
            connection = sqlite3.connect(database)
            try:
                connection.execute("CREATE TABLE unrelated (value TEXT)")
                connection.commit()
            finally:
                connection.close()
            before = database.read_bytes()
            store = HealthHistoryStore(database)
            with self.assertRaises(sqlite3.DatabaseError):
                store.record_snapshot(self.make_payload("2030-01-01T00:00:00+00:00"))
            self.assertEqual(database.read_bytes(), before)

    def test_history_command_rejects_monitor_database_as_history_target(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [WorkflowRun(9902, "History path test", 1, "queued", None, None, None)],
                observed_at="2030-01-01T00:00:00+00:00",
            )
            before = database.read_bytes()
            output = io.StringIO()
            code = main(
                argv=["--health-history-json"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
                health_history_path=database,
                safety_stop_path=Path(directory) / "STOP",
            )
            report = json.loads(output.getvalue())
            self.assertEqual(code, 2)
            self.assertEqual(report["status"], "history_unavailable")
            self.assertEqual(
                report["reason"],
                "history_path_conflicts_with_protected_state",
            )
            self.assertFalse(report["history_recorded"])
            self.assertEqual(database.read_bytes(), before)

    def test_history_command_reports_corrupt_history_database_without_overwriting_it(self):
        with tempfile.TemporaryDirectory() as directory:
            monitor_database = Path(directory) / "monitor.sqlite3"
            history_database = Path(directory) / "health-history.sqlite3"
            SQLiteRunStore(monitor_database).record_runs(
                [WorkflowRun(9903, "Corrupt history test", 1, "queued", None, None, None)],
                observed_at="2030-01-01T00:00:00+00:00",
            )
            history_database.write_bytes(b"not a sqlite database")
            before = history_database.read_bytes()
            output = io.StringIO()
            code = main(
                argv=["--health-history-json"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=monitor_database,
                health_history_path=history_database,
                safety_stop_path=Path(directory) / "STOP",
                utc_clock=lambda: dt.datetime.fromisoformat(
                    "2030-01-01T00:01:00+00:00"
                ),
            )
            report = json.loads(output.getvalue())
            self.assertEqual(code, 2)
            self.assertEqual(report["status"], "history_unavailable")
            self.assertFalse(report["history_recorded"])
            self.assertEqual(history_database.read_bytes(), before)



class TaskInboxStoreTests(unittest.TestCase):
    @staticmethod
    def payload(key="task-key-0001", *, action="local_health_report", arguments=None, note=""):
        return {
            "schema_version": 1,
            "idempotency_key": key,
            "source": "manual",
            "action": action,
            "arguments": arguments or {},
            "request_note": note,
        }

    def test_enqueue_is_idempotent_and_records_one_append_only_event(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "task-inbox.sqlite3"
            store = TaskInboxStore(database)
            now = dt.datetime.fromisoformat("2030-01-01T00:00:00+00:00")
            first = store.enqueue(self.payload(), now=now)
            second = store.enqueue(self.payload(), now=now)
            self.assertFalse(first["duplicate"])
            self.assertTrue(second["duplicate"])
            self.assertEqual(first["task_id"], second["task_id"])
            tasks = store.list_tasks()
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0]["status"], "pending_approval")
            self.assertEqual(store.list_events(first["task_id"])[0]["event_type"], "submitted")

    def test_reused_idempotency_key_with_different_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            store = TaskInboxStore(Path(directory) / "task-inbox.sqlite3")
            store.enqueue(self.payload(note="first"))
            with self.assertRaises(TaskInboxError) as caught:
                store.enqueue(self.payload(note="different"))
            self.assertEqual(caught.exception.code, "idempotency_conflict")
            self.assertEqual(len(store.list_tasks()), 1)

    def test_payload_validation_rejects_unknown_source_action_and_arguments(self):
        cases = [
            ({**self.payload(), "schema_version": True}, "unsupported_schema"),
            ({**self.payload(), "schema_version": 1.0}, "unsupported_schema"),
            ({**self.payload(), "source": "muse"}, "unsupported_source"),
            ({**self.payload(), "action": "run_shell"}, "unsupported_action"),
            ({**self.payload(), "unexpected": "value"}, "invalid_payload"),
            (self.payload(action="github_failure_forensics", arguments={"run_id": True}),
             "invalid_arguments"),
            (self.payload(action="github_failure_forensics", arguments={"run_id": 0}),
             "invalid_arguments"),
        ]
        for payload, expected in cases:
            with self.subTest(expected=expected, payload=payload):
                with self.assertRaises(TaskInboxError) as caught:
                    validate_task_payload(payload)
                self.assertEqual(caught.exception.code, expected)

        # Any positive signed 64-bit integer is a syntactically valid Run ID.
        accepted = validate_task_payload(
            self.payload(action="github_failure_forensics", arguments={"run_id": 123})
        )
        self.assertEqual(accepted["arguments"], {"run_id": 123})

    def test_review_requires_pending_state_and_never_starts_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            store = TaskInboxStore(Path(directory) / "task-inbox.sqlite3")
            created = store.enqueue(self.payload())
            reviewed = store.review(
                created["task_id"],
                decision="approved",
                note="Approved for a later executor review.",
            )
            self.assertEqual(reviewed["status"], "approved")
            self.assertFalse(reviewed["execution_started"])
            self.assertFalse(reviewed["execution_supported"])
            events = store.list_events(created["task_id"])
            self.assertEqual([event["event_type"] for event in events],
                             ["submitted", "approved"])
            with self.assertRaises(TaskInboxError) as caught:
                store.review(created["task_id"], decision="approved")
            self.assertEqual(caught.exception.code, "invalid_transition")

    def test_review_rejection_is_recorded_without_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            store = TaskInboxStore(Path(directory) / "task-inbox.sqlite3")
            created = store.enqueue(self.payload())
            reviewed = store.review(created["task_id"], decision="rejected")
            self.assertEqual(reviewed["status"], "rejected")
            self.assertFalse(reviewed["execution_started"])
            self.assertEqual(store.list_tasks(status="rejected")[0]["task_id"],
                             created["task_id"])

    def test_cancel_allows_pending_or_approved_but_not_rejected_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            store = TaskInboxStore(Path(directory) / "task-inbox.sqlite3")
            pending = store.enqueue(self.payload(key="task-key-0002"))
            cancelled = store.cancel(pending["task_id"])
            self.assertEqual(cancelled["status"], "cancelled")
            approved = store.enqueue(self.payload(key="task-key-0003"))
            store.review(approved["task_id"], decision="approved")
            self.assertEqual(store.cancel(approved["task_id"])["status"], "cancelled")
            rejected = store.enqueue(self.payload(key="task-key-0004"))
            store.review(rejected["task_id"], decision="rejected")
            with self.assertRaises(TaskInboxError) as caught:
                store.cancel(rejected["task_id"])
            self.assertEqual(caught.exception.code, "invalid_transition")

    def test_task_event_rows_cannot_be_updated_or_deleted(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "task-inbox.sqlite3"
            store = TaskInboxStore(database)
            created = store.enqueue(self.payload())
            connection = sqlite3.connect(database)
            try:
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute(
                        "UPDATE task_events SET note='tampered' WHERE task_id=?",
                        (created["task_id"],),
                    )
                connection.rollback()
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute(
                        "DELETE FROM task_events WHERE task_id=?",
                        (created["task_id"],),
                    )
                connection.rollback()
            finally:
                connection.close()
            self.assertEqual(store.list_events(created["task_id"])[0]["note"],
                             "Task proposal recorded; no execution was started.")

    def test_read_only_task_listing_does_not_create_missing_database(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "not-created.sqlite3"
            self.assertEqual(TaskInboxStore(database).list_tasks(), [])
            self.assertFalse(database.exists())

    def test_unrecognized_task_database_is_not_modified(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "task-inbox.sqlite3"
            connection = sqlite3.connect(database)
            try:
                connection.execute("CREATE TABLE unrelated (value TEXT)")
                connection.commit()
            finally:
                connection.close()
            before = database.read_bytes()
            with self.assertRaises(TaskInboxError) as caught:
                TaskInboxStore(database).enqueue(self.payload())
            self.assertEqual(caught.exception.code, "database_schema_unrecognized")
            self.assertEqual(database.read_bytes(), before)


    def test_read_rejects_missing_append_only_triggers_without_repairing_database(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "task-inbox.sqlite3"
            store = TaskInboxStore(database)
            created = store.enqueue(self.payload())
            connection = sqlite3.connect(database)
            try:
                connection.execute("DROP TRIGGER task_events_no_update")
                connection.execute("DROP TRIGGER task_events_no_delete")
                connection.commit()
            finally:
                connection.close()
            before = database.read_bytes()
            with self.assertRaises(TaskInboxError) as caught:
                store.list_events(created["task_id"])
            self.assertEqual(caught.exception.code, "database_schema_incomplete")
            self.assertEqual(database.read_bytes(), before)

    def test_cli_enqueues_from_stdin_and_lists_typed_proposals(self):
        with tempfile.TemporaryDirectory() as directory:
            task_db = Path(directory) / "task-inbox.sqlite3"
            monitor_db = Path(directory) / "monitor.sqlite3"
            payload = json.dumps(self.payload(action="github_failure_forensics",
                                               arguments={"run_id": 123456}))
            output = io.StringIO()
            code = main(
                argv=["--task-enqueue-stdin"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                stdin=io.StringIO(payload),
                task_inbox_path=task_db,
                database_path=monitor_db,
                safety_stop_path=Path(directory) / "STOP",
            )
            created = json.loads(output.getvalue())
            task_id = created["task"]["task_id"]
            self.assertEqual(code, 0)
            self.assertFalse(created["task"]["execution_supported"])
            self.assertFalse(created["network_accessed"])
            self.assertFalse(monitor_db.exists())
            output = io.StringIO()
            code = main(
                argv=["--task-list-json", "--task-status-filter", "pending_approval"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                task_inbox_path=task_db,
                database_path=monitor_db,
                safety_stop_path=Path(directory) / "STOP",
            )
            listing = json.loads(output.getvalue())
            self.assertEqual(code, 0)
            self.assertEqual(listing["count"], 1)
            self.assertEqual(listing["tasks"][0]["task_id"], task_id)

    def test_cli_review_and_events_are_explicit_and_do_not_execute(self):
        with tempfile.TemporaryDirectory() as directory:
            task_db = Path(directory) / "task-inbox.sqlite3"
            monitor_db = Path(directory) / "monitor.sqlite3"
            created = TaskInboxStore(task_db).enqueue(self.payload())
            output = io.StringIO()
            code = main(
                argv=["--task-approve", created["task_id"], "--task-review-note", "Reviewed"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                task_inbox_path=task_db,
                database_path=monitor_db,
                safety_stop_path=Path(directory) / "STOP",
            )
            approved = json.loads(output.getvalue())
            self.assertEqual(code, 0)
            self.assertEqual(approved["task"]["status"], "approved")
            self.assertFalse(approved["task"]["execution_started"])
            output = io.StringIO()
            code = main(
                argv=["--task-events-json", created["task_id"]],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                task_inbox_path=task_db,
                database_path=monitor_db,
                safety_stop_path=Path(directory) / "STOP",
            )
            events = json.loads(output.getvalue())
            self.assertEqual(code, 0)
            self.assertEqual([event["event_type"] for event in events["events"]],
                             ["submitted", "approved"])

    def test_cli_rejects_inbox_path_collision_with_operational_database(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            SQLiteRunStore(database).record_runs(
                [WorkflowRun(9911, "Protected", 1, "queued", None, None, None)]
            )
            before = database.read_bytes()
            output = io.StringIO()
            code = main(
                argv=["--task-list-json"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                task_inbox_path=database,
                database_path=database,
                safety_stop_path=Path(directory) / "STOP",
            )
            report = json.loads(output.getvalue())
            self.assertEqual(code, 2)
            self.assertEqual(report["reason"], "path_conflict")
            self.assertEqual(database.read_bytes(), before)

    def test_cli_rejects_invalid_and_oversized_json_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            task_db = Path(directory) / "task-inbox.sqlite3"
            for raw, expected in [("{broken", "invalid_json"),
                                  (" " * (64 * 1024 + 1), "payload_too_large")]:
                output = io.StringIO()
                code = main(
                    argv=["--task-enqueue-stdin"],
                    environ={},
                    stdout=output,
                    stderr=io.StringIO(),
                    stdin=io.StringIO(raw),
                    task_inbox_path=task_db,
                    database_path=Path(directory) / "monitor.sqlite3",
                    safety_stop_path=Path(directory) / "STOP",
                )
                report = json.loads(output.getvalue())
                self.assertEqual(code, 2)
                self.assertEqual(report["reason"], expected)
            self.assertFalse(task_db.exists())


class LocalStatusCommandTests(unittest.TestCase):
    def test_status_reads_existing_database_without_network_or_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            store = SQLiteRunStore(database)
            store.record_runs(
                [WorkflowRun(9101, "Status test", 1, "queued", None, None, None)],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            before = database.read_bytes()
            output = io.StringIO()
            errors = io.StringIO()
            code = main(
                argv=["--status"],
                environ={},
                stdout=output,
                stderr=errors,
                database_path=database,
                opener=lambda *_args, **_kwargs: self.fail("status must not use network"),
            )
            self.assertEqual(code, 0)
            self.assertIn("local_database_readable", output.getvalue())
            self.assertIn("GitHub runs recorded: 1", output.getvalue())
            self.assertIn("queued=1", output.getvalue())
            self.assertIn("pending=0; sent=0", output.getvalue())
            self.assertEqual(errors.getvalue(), "")
            self.assertEqual(database.read_bytes(), before)

    def test_status_reports_outbox_retry_health_without_network_or_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "monitor.sqlite3"
            store = SQLiteRunStore(database)
            store.record_runs(
                [WorkflowRun(9102, "Retry test", 1, "queued", None, None, None)],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            pending_change = store.record_runs(
                [WorkflowRun(9102, "Retry test", 1, "in_progress", None, None, None)],
                observed_at="2026-12-20T00:01:00+00:00",
            )
            first_event = pending_change.transitions[0]
            first_attempt = dt.datetime.fromisoformat("2026-12-20T00:02:00+00:00")
            self.assertTrue(
                store.mark_notification_failed(
                    first_event.event_id, attempted_at=first_attempt
                )
            )

            store.record_runs(
                [WorkflowRun(9103, "Sent test", 1, "queued", None, None, None)],
                observed_at="2026-12-20T00:00:00+00:00",
            )
            sent_change = store.record_runs(
                [WorkflowRun(9103, "Sent test", 1, "in_progress", None, None, None)],
                observed_at="2026-12-20T00:01:30+00:00",
            )
            sent_event = sent_change.transitions[0]
            self.assertTrue(
                store.mark_notification_sent(
                    sent_event.event_id,
                    sent_at=dt.datetime.fromisoformat("2026-12-20T00:02:30+00:00"),
                )
            )

            before = database.read_bytes()
            output = io.StringIO()
            code = main(
                argv=["--status"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
                opener=lambda *_args, **_kwargs: self.fail("status must not use network"),
            )

            self.assertEqual(code, 0)
            self.assertIn("table=present; pending=1; sent=1; retrying=1", output.getvalue())
            self.assertIn("max_retry_failures=1", output.getvalue())
            self.assertIn("oldest_pending=2026-12-20T00:01:00+00:00", output.getvalue())
            self.assertIn("next_retry=2026-12-20T00:03:00+00:00", output.getvalue())
            self.assertIn("latest_attempt=2026-12-20T00:02:30+00:00", output.getvalue())
            self.assertIn("sender=not_configured", output.getvalue())
            self.assertEqual(database.read_bytes(), before)

    def test_status_handles_legacy_database_without_outbox_table(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "legacy.sqlite3"
            connection = sqlite3.connect(database)
            try:
                connection.execute(
                    """CREATE TABLE runs (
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
                    """INSERT INTO runs (
                           run_id, workflow_name, run_number, status, conclusion,
                           html_url, updated_at, first_seen_at, last_seen_at
                       ) VALUES (9104, 'Legacy test', 1, 'queued', NULL, NULL, NULL,
                                 '2026-12-20T00:00:00+00:00', '2026-12-20T00:00:00+00:00')"""
                )
                connection.commit()
            finally:
                connection.close()

            before = database.read_bytes()
            output = io.StringIO()
            code = main(
                argv=["--status"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
            )
            self.assertEqual(code, 0)
            self.assertIn("table=missing; pending=0; sent=0", output.getvalue())
            self.assertIn("sender=not_configured", output.getvalue())
            self.assertEqual(database.read_bytes(), before)

    def test_status_with_missing_database_does_not_create_it(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "not-created.sqlite3"
            output = io.StringIO()
            code = main(
                argv=["--status"],
                environ={},
                stdout=output,
                stderr=io.StringIO(),
                database_path=database,
            )
            self.assertEqual(code, 0)
            self.assertIn("no_local_database", output.getvalue())
            self.assertFalse(database.exists())

    def test_status_is_in_help(self):
        output = io.StringIO()
        errors = io.StringIO()
        with self.assertRaises(SystemExit) as caught:
            with patch("sys.stdout", output), patch("sys.stderr", errors):
                main(argv=["--help"], environ={})
        self.assertEqual(caught.exception.code, 0)
        self.assertIn("--status", output.getvalue())
        self.assertIn("--safety-status", output.getvalue())
        self.assertIn("--engage-stop", output.getvalue())
        self.assertIn("--release-stop", output.getvalue())
        self.assertIn("--audit", output.getvalue())
        self.assertIn("--diagnose", output.getvalue())
        self.assertIn("--diagnose-json", output.getvalue())
        self.assertIn("--forensics", output.getvalue())
        self.assertIn("--health-json", output.getvalue())
        self.assertIn("--health-history-json", output.getvalue())
        self.assertIn("--task-enqueue-stdin", output.getvalue())
        self.assertIn("--task-list-json", output.getvalue())
        self.assertIn("--task-approve", output.getvalue())
        self.assertIn("--task-reject", output.getvalue())
        self.assertIn("--task-cancel", output.getvalue())
        self.assertIn("--task-events-json", output.getvalue())


if __name__ == "__main__":
    unittest.main()
