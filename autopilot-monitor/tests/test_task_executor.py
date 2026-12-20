import datetime as dt
import io
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autopilot_monitor import SQLiteRunStore, WorkflowRun, main
from task_inbox import TaskInboxStore
from task_executor import (
    TaskExecutionError,
    TaskExecutionStore,
    SUPPORTED_EXECUTOR_ACTIONS,
    consume_and_run_worker,
    execute_approved_task,
    launch_task_worker,
)


class TaskExecutionStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.inbox_path = root / "task-inbox.sqlite3"
        self.execution_path = root / "task-execution.sqlite3"
        self.stop_path = root / "STOP"
        self.inbox = TaskInboxStore(self.inbox_path)
        self.execution = TaskExecutionStore(self.execution_path)
        created = self.inbox.enqueue({
            "schema_version": 1,
            "idempotency_key": "executor-test-0001",
            "source": "manual",
            "action": "local_health_report",
            "arguments": {},
            "request_note": "test",
        })
        self.task_id = created["task_id"]

    def approve(self):
        self.inbox.review(self.task_id, decision="approved")
        return self.task_id

    def test_inbox_get_task_reads_one_record_without_changing_database(self):
        before = self.inbox_path.read_bytes()
        task = self.inbox.get_task(self.task_id)
        self.assertEqual(task["task_id"], self.task_id)
        self.assertEqual(task["status"], "pending_approval")
        self.assertEqual(self.inbox_path.read_bytes(), before)

    def test_inbox_get_task_missing_id_returns_none(self):
        self.assertIsNone(self.inbox.get_task("0" * 32))

    def test_execution_begin_claims_task_once_and_stores_running_state(self):
        self.approve()
        token = self.execution.begin(self.task_id, "local_health_report")
        self.assertGreaterEqual(len(token), 32)
        record = self.execution.get_record(self.task_id)
        self.assertEqual(record["status"], "running")
        self.assertIsNone(record["worker_started_at"])
        self.assertFalse(record["automatic_retry"])
        self.assertEqual(self.execution.list_events(self.task_id)[0]["event_type"],
                         "execution_claimed")

    def test_second_claim_is_rejected_even_after_first_claim_is_terminal(self):
        self.approve()
        self.execution.begin(self.task_id, "local_health_report")
        self.execution.finish(self.task_id, "failed", elapsed_ms=1,
                              error_code="worker_failed")
        with self.assertRaises(TaskExecutionError) as caught:
            self.execution.begin(self.task_id, "local_health_report")
        self.assertEqual(caught.exception.code, "already_executed")

    def test_worker_token_is_one_use_and_returns_fixed_action(self):
        self.approve()
        token = self.execution.begin(self.task_id, "local_health_report")
        action = self.execution.consume_worker_token(self.task_id, token)
        self.assertEqual(action, "local_health_report")
        with self.assertRaises(TaskExecutionError) as caught:
            self.execution.consume_worker_token(self.task_id, token)
        self.assertEqual(caught.exception.code, "worker_token_consumed")

    def test_wrong_worker_token_is_rejected(self):
        self.approve()
        self.execution.begin(self.task_id, "local_health_report")
        with self.assertRaises(TaskExecutionError) as caught:
            self.execution.consume_worker_token(self.task_id, "x" * 40)
        self.assertEqual(caught.exception.code, "worker_token_invalid")

    def test_worker_token_rejects_non_ascii_suffix(self):
        self.approve()
        token = self.execution.begin(self.task_id, "local_health_report")
        with self.assertRaises(TaskExecutionError) as caught:
            self.execution.consume_worker_token(self.task_id, token + "東京")
        self.assertEqual(caught.exception.code, "worker_token_invalid")

    def test_finish_records_result_and_append_only_event(self):
        self.approve()
        self.execution.begin(self.task_id, "local_health_report")
        result = self.execution.finish(
            self.task_id, "succeeded", elapsed_ms=12,
            result={"command_exit_code": 0, "report": {"status": "healthy"}},
        )
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["result"]["report"]["status"], "healthy")
        self.assertEqual(self.execution.list_events(self.task_id)[-1]["event_type"],
                         "execution_succeeded")

    def test_execution_event_rows_cannot_be_updated_or_deleted(self):
        self.approve()
        self.execution.begin(self.task_id, "local_health_report")
        connection = sqlite3.connect(self.execution_path)
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "UPDATE task_execution_events SET note='tampered' WHERE task_id=?",
                    (self.task_id,),
                )
            connection.rollback()
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "DELETE FROM task_execution_events WHERE task_id=?",
                    (self.task_id,),
                )
            connection.rollback()
        finally:
            connection.close()

    def test_execution_records_cannot_be_deleted(self):
        self.approve()
        self.execution.begin(self.task_id, "local_health_report")
        connection = sqlite3.connect(self.execution_path)
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute("DELETE FROM task_executions WHERE task_id=?",
                                   (self.task_id,))
            connection.rollback()
        finally:
            connection.close()

    def test_missing_execution_database_status_read_does_not_create_it(self):
        path = Path(self.directory.name) / "missing.sqlite3"
        store = TaskExecutionStore(path)
        self.assertIsNone(store.get_record(self.task_id))
        self.assertFalse(path.exists())
        self.assertEqual(store.list_events(self.task_id), [])

    def test_unrecognized_execution_database_is_not_overwritten(self):
        connection = sqlite3.connect(self.execution_path)
        try:
            connection.execute("CREATE TABLE unrelated(value TEXT)")
            connection.commit()
        finally:
            connection.close()
        before = self.execution_path.read_bytes()
        with self.assertRaises(TaskExecutionError) as caught:
            self.execution.begin(self.task_id, "local_health_report")
        self.assertEqual(caught.exception.code,
                         "execution_database_schema_unrecognized")
        self.assertEqual(self.execution_path.read_bytes(), before)

    def test_corrupt_execution_database_fails_closed(self):
        path = Path(self.directory.name) / "corrupt.sqlite3"
        path.write_bytes(b"not a sqlite database")
        with self.assertRaises(TaskExecutionError) as caught:
            TaskExecutionStore(path).begin(self.task_id, "local_health_report")
        self.assertEqual(caught.exception.code, "execution_database_corrupt")
        self.assertEqual(path.read_bytes(), b"not a sqlite database")

    def test_approved_task_is_required_before_claim(self):
        with self.assertRaises(TaskExecutionError) as caught:
            execute_approved_task(
                self.task_id, inbox=self.inbox, execution_store=self.execution,
                stop_path=self.stop_path, script_path=Path(__file__),
            )
        self.assertEqual(caught.exception.code, "task_not_approved")
        self.assertFalse(self.execution_path.exists())

    def test_unsupported_action_is_rejected_without_execution_record(self):
        created = self.inbox.enqueue({
            "schema_version": 1,
            "idempotency_key": "executor-history-0001",
            "source": "manual",
            "action": "local_health_history_report",
            "arguments": {},
            "request_note": "",
        })
        self.inbox.review(created["task_id"], decision="approved")
        with self.assertRaises(TaskExecutionError) as caught:
            execute_approved_task(
                created["task_id"], inbox=self.inbox, execution_store=self.execution,
                stop_path=self.stop_path, script_path=Path(__file__),
            )
        self.assertEqual(caught.exception.code, "action_not_supported")
        self.assertFalse(self.execution_path.exists())

    def test_successful_execution_is_recorded_and_cannot_be_repeated(self):
        self.approve()

        def runner(task_id, token, **kwargs):
            action = self.execution.consume_worker_token(task_id, token)
            return {
                "worker_status": "completed",
                "task_id": task_id,
                "action": action,
                "result": {"status": "healthy"},
            }

        record = execute_approved_task(
            self.task_id, inbox=self.inbox, execution_store=self.execution,
            stop_path=self.stop_path, script_path=Path(__file__),
            worker_runner=runner,
        )
        self.assertEqual(record["status"], "succeeded")
        self.assertEqual(record["result"]["status"], "healthy")
        with self.assertRaises(TaskExecutionError) as caught:
            execute_approved_task(
                self.task_id, inbox=self.inbox, execution_store=self.execution,
                stop_path=self.stop_path, script_path=Path(__file__),
                worker_runner=runner,
            )
        self.assertEqual(caught.exception.code, "already_executed")

    def test_failed_execution_is_terminal_and_not_retried(self):
        self.approve()
        record = execute_approved_task(
            self.task_id, inbox=self.inbox, execution_store=self.execution,
            stop_path=self.stop_path, script_path=Path(__file__),
            worker_runner=lambda *_args, **_kwargs: {
                "worker_status": "failed", "error_code": "worker_failed"
            },
        )
        self.assertEqual(record["status"], "failed")
        self.assertFalse(record["automatic_retry"])

    def test_timeout_is_recorded_as_terminal(self):
        self.approve()
        record = execute_approved_task(
            self.task_id, inbox=self.inbox, execution_store=self.execution,
            stop_path=self.stop_path, script_path=Path(__file__),
            worker_runner=lambda *_args, **_kwargs: {
                "worker_status": "timed_out", "error_code": "worker_timeout"
            },
        )
        self.assertEqual(record["status"], "timed_out")

    def test_cancelled_worker_is_recorded_as_terminal(self):
        self.approve()
        record = execute_approved_task(
            self.task_id, inbox=self.inbox, execution_store=self.execution,
            stop_path=self.stop_path, script_path=Path(__file__),
            worker_runner=lambda *_args, **_kwargs: {
                "worker_status": "cancelled", "error_code": "task_cancelled"
            },
        )
        self.assertEqual(record["status"], "cancelled")

    def test_safety_stop_blocks_before_claim_and_preserves_inbox(self):
        self.approve()
        self.stop_path.write_text("STOP", encoding="utf-8")
        with self.assertRaises(TaskExecutionError) as caught:
            execute_approved_task(
                self.task_id, inbox=self.inbox, execution_store=self.execution,
                stop_path=self.stop_path, script_path=Path(__file__),
            )
        self.assertEqual(caught.exception.code, "blocked_by_safety_stop")
        self.assertFalse(self.execution_path.exists())
        self.assertEqual(self.inbox.get_task(self.task_id)["status"], "approved")

    def test_worker_entrypoint_consumes_capability_and_dispatches_only_fixed_action(self):
        self.approve()
        token = self.execution.begin(self.task_id, "local_health_report")
        calls = []
        result = consume_and_run_worker(
            self.task_id, token, inbox=self.inbox, execution_store=self.execution,
            stop_path=self.stop_path,
            dispatcher=lambda action, arguments: (
                calls.append((action, arguments)) or {"status": "healthy"}
            ),
        )
        self.assertEqual(result["worker_status"], "completed")
        self.assertEqual(calls, [("local_health_report", {})])

    def test_worker_entrypoint_blocks_when_stop_switch_is_engaged(self):
        self.approve()
        token = self.execution.begin(self.task_id, "local_health_report")
        self.stop_path.write_text("STOP", encoding="utf-8")
        calls = []
        result = consume_and_run_worker(
            self.task_id, token, inbox=self.inbox, execution_store=self.execution,
            stop_path=self.stop_path,
            dispatcher=lambda *_args: calls.append("unexpected"),
        )
        self.assertEqual(result["worker_status"], "blocked")
        self.assertEqual(calls, [])

    def test_worker_dispatcher_result_size_is_bounded(self):
        self.approve()
        token = self.execution.begin(self.task_id, "local_health_report")
        with self.assertRaises(TaskExecutionError) as caught:
            consume_and_run_worker(
                self.task_id, token, inbox=self.inbox, execution_store=self.execution,
                stop_path=self.stop_path,
                dispatcher=lambda *_args: {"data": "x" * (25 * 1024)},
            )
        self.assertEqual(caught.exception.code, "execution_result_too_large")

    def test_fixed_executor_allowlist_contains_only_local_read_only_actions(self):
        self.assertEqual(
            SUPPORTED_EXECUTOR_ACTIONS,
            frozenset({
                "local_health_report",
                "local_database_audit",
                "local_monitor_diagnosis",
            }),
        )


    def test_cli_executes_approved_audit_in_a_separate_worker_and_records_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "OriginAutoPilot"
            data.mkdir()
            env = {"LOCALAPPDATA": str(root)}
            monitor_db = data / "monitor.sqlite3"
            SQLiteRunStore(monitor_db).record_runs(
                [WorkflowRun(120001, "Executor integration", 1, "queued", None, None, None)],
                observed_at="2030-01-01T00:00:00+00:00",
            )
            inbox = TaskInboxStore(data / "task-inbox.sqlite3")
            created = inbox.enqueue({
                "schema_version": 1,
                "idempotency_key": "executor-cli-0001",
                "source": "manual",
                "action": "local_database_audit",
                "arguments": {},
                "request_note": "worker integration test",
            })
            inbox.review(created["task_id"], decision="approved")
            output = io.StringIO()
            errors = io.StringIO()
            exit_code = main(
                argv=["--task-execute", created["task_id"]],
                environ=env,
                stdout=output,
                stderr=errors,
                utc_clock=lambda: dt.datetime.now(dt.timezone.utc),
            )
            self.assertEqual(exit_code, 0, errors.getvalue())
            response = json.loads(output.getvalue())
            self.assertEqual(response["operation"], "execute")
            self.assertEqual(response["task"]["status"], "succeeded")
            self.assertFalse(response["network_accessed"])
            self.assertFalse(response["automatic_actions_allowed"])
            self.assertEqual(response["actions_taken"], [])
            self.assertTrue((data / "task-execution.sqlite3").is_file())

            status_output = io.StringIO()
            status_code = main(
                argv=["--task-execution-status-json", created["task_id"]],
                environ=env,
                stdout=status_output,
                stderr=io.StringIO(),
            )
            status_response = json.loads(status_output.getvalue())
            self.assertEqual(status_code, 0)
            self.assertEqual(status_response["status"], "succeeded")
            self.assertEqual(status_response["execution"]["action"], "local_database_audit")


class TaskWorkerLauncherTests(unittest.TestCase):
    class FakeProcess:
        def __init__(self):
            self.returncode = None
            self.terminated = False
            self.killed = False

        def communicate(self, input=None, timeout=None):
            if not self.terminated and not self.killed:
                raise subprocess.TimeoutExpired("worker", timeout)
            self.returncode = -15 if self.terminated else -9
            return b"", b""

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

    def test_launcher_uses_fixed_worker_without_shell_and_enforces_deadline(self):
        process = self.FakeProcess()
        captured = {}
        def factory(command, **kwargs):
            captured["command"] = command
            captured["kwargs"] = kwargs
            return process

        ticks = iter([0.0, 0.4, 0.8, 1.2])
        result = launch_task_worker(
            "a" * 32, "t" * 40, stop_path=Path(tempfile.gettempdir()) / "no-stop",
            timeout_seconds=1, script_path=Path(__file__),
            monotonic_clock=lambda: next(ticks, 1.2),
            popen_factory=factory,
            environment={
                "PATH": "C:\\Windows\\System32",
                "LOCALAPPDATA": "C:\\Temp\\test-profile",
                "GITHUB_TOKEN": "must-not-be-forwarded",
            },
        )
        self.assertEqual(result["worker_status"], "timed_out")
        self.assertFalse(captured["kwargs"]["shell"])
        self.assertIs(captured["kwargs"]["stderr"], subprocess.DEVNULL)
        self.assertEqual(captured["kwargs"]["stdin"], subprocess.PIPE)
        self.assertIn("--_task-worker", captured["command"])
        self.assertEqual(
            captured["kwargs"]["env"],
            {
                "PATH": "C:\\Windows\\System32",
                "LOCALAPPDATA": "C:\\Temp\\test-profile",
            },
        )

    def test_launcher_rejects_timeout_above_hard_limit(self):
        result = launch_task_worker(
            "a" * 32, "t" * 40, stop_path=Path(tempfile.gettempdir()) / "no-stop",
            timeout_seconds=31, script_path=Path(__file__),
        )
        self.assertEqual(result["worker_status"], "failed")

    def test_launcher_rechecks_safety_stop_before_process_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            stop = Path(directory) / "STOP"
            stop.write_text("STOP", encoding="utf-8")
            def no_process(*_args, **_kwargs):
                raise AssertionError("worker must not be created")
            result = launch_task_worker(
                "a" * 32, "t" * 40, stop_path=stop,
                timeout_seconds=2, script_path=Path(__file__),
                popen_factory=no_process,
            )
            self.assertEqual(result["worker_status"], "blocked")


if __name__ == "__main__":
    unittest.main()
