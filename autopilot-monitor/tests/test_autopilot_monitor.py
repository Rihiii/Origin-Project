import io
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

from autopilot_monitor import (
    AlreadyRunning,
    Credential,
    CREDENTIAL_SOURCE_ENV,
    GitHubActionsClient,
    MonitorConfig,
    MonitorError,
    NotConfiguredKaggleAdapter,
    SQLiteRunStore,
    SingleInstanceLock,
    WorkflowRun,
    _NoRedirectHandler,
    main,
    resolve_credential,
    validate_api_url,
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


class MonitorTests(unittest.TestCase):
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

    def test_github_403_rate_limit_header_is_retried_as_rate_limit(self):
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
        self.assertEqual(caught.exception.code, "rate_limited")
        self.assertEqual(len(attempts), 2)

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

    def test_scope_unverified_main_does_not_construct_client(self):
        with tempfile.TemporaryDirectory() as directory:
            output = io.StringIO()
            errors = io.StringIO()
            with patch(
                "autopilot_monitor.resolve_credential",
                return_value=Credential("auth_scope_unverified", source="github_cli"),
            ):
                code = main(
                    argv=[],
                    environ={},
                    stdout=output,
                    stderr=errors,
                    database_path=Path(directory) / "monitor.sqlite3",
                    client_factory=lambda _token: self.fail("unverified token must not be used"),
                )
            self.assertEqual(code, 2)
            self.assertIn("auth_scope_unverified", errors.getvalue())
            self.assertIn("no request was sent", errors.getvalue())
            self.assertFalse((Path(directory) / "monitor.sqlite3").exists())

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
            self.assertEqual(code, 2)
            self.assertIn("auth_scope_unverified", errors.getvalue())
            self.assertNotIn("unit-test-token", output.getvalue() + errors.getvalue())
            self.assertFalse((Path(directory) / "monitor.sqlite3").exists())

    def test_untrusted_error_code_is_redacted_by_main(self):
        with tempfile.TemporaryDirectory() as directory:
            output = io.StringIO()
            errors = io.StringIO()

            class FailingClient:
                def list_recent_runs(self, *, deadline):
                    raise MonitorError("unit-test-secret")

            with patch(
                "autopilot_monitor.resolve_credential",
                return_value=Credential("configured", "unit-test-secret", "test"),
            ):
                code = main(
                    argv=[],
                    environ={},
                    stdout=output,
                    stderr=errors,
                    database_path=Path(directory) / "monitor.sqlite3",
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
            with patch(
                "autopilot_monitor.resolve_credential",
                return_value=Credential("configured", "unit-test-token", "test"),
            ):
                code = main(
                    argv=[],
                    environ={},
                    stdout=output,
                    stderr=errors,
                    database_path=database,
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


if __name__ == "__main__":
    unittest.main()
