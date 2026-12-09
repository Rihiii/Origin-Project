"""Docker-backed, resource-limited execution for untrusted Python candidates.

This is defense in depth, not a formal security boundary: Docker's daemon,
kernel, and image remain trusted computing-base components. For hostile
multi-tenant workloads, use a dedicated VM/microVM service.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

SANDBOX_IMAGE = "python:3.11-alpine"
MAX_SOURCE_BYTES = 128_000
MAX_TIMEOUT_SECONDS = 30.0
MAX_OUTPUT_BYTES = 12_000


def _tail(path: Path, limit: int = MAX_OUTPUT_BYTES) -> str:
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - limit))
        return handle.read(limit).decode("utf-8", errors="replace")


def evaluate_python_solution_sandboxed(
    code: str,
    tests: str,
    *,
    timeout_seconds: float = 5.0,
    docker_executable: str = "docker",
) -> dict[str, Any]:
    """Execute candidate and tests in a no-network, read-only Docker container."""
    if not isinstance(code, str) or not isinstance(tests, str):
        raise TypeError("code and tests must be strings")
    if not code.strip() or not tests.strip():
        raise ValueError("code and tests must not be empty")
    if len(code.encode("utf-8")) > MAX_SOURCE_BYTES or len(tests.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError(f"code and tests must each be at most {MAX_SOURCE_BYTES} bytes")
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise TypeError("timeout_seconds must be numeric")
    if not 0 < timeout_seconds <= MAX_TIMEOUT_SECONDS:
        raise ValueError(f"timeout_seconds must be between 0 and {MAX_TIMEOUT_SECONDS}")
    if not docker_executable or not isinstance(docker_executable, str):
        raise ValueError("docker_executable must be a non-empty executable name")

    if shutil.which(docker_executable) is None:
        return {
            "passed": False,
            "status": "sandbox_unavailable",
            "return_code": None,
            "duration_seconds": 0.0,
            "stdout": "",
            "stderr": "Docker CLI was not found. Install Docker and ensure its daemon is running.",
        }

    # JSON serialization safely embeds arbitrary candidate/test strings without
    # interpolating them into shell commands. The container receives code only
    # through stdin; no host directory or credential is mounted into it.
    payload = json.dumps({"code": code, "tests": tests}, ensure_ascii=False)
    runner = (
        "import json, sys, types, unittest, signal\\n"
        "data = json.loads(" + repr(payload) + ")\\n"
        "def _origin_timeout(_signum, _frame): raise TimeoutError('execution time limit exceeded')\\n"
        "signal.signal(signal.SIGALRM, _origin_timeout)\\n"
        "signal.setitimer(signal.ITIMER_REAL, " + repr(float(timeout_seconds)) + ")\\n"
        "candidate = types.ModuleType('candidate')\\n"
        "exec(compile(data['code'], '<origin-candidate>', 'exec'), candidate.__dict__)\\n"
        "sys.modules['candidate'] = candidate\\n"
        "exec(compile(data['tests'], '<origin-tests>', 'exec'), globals())\\n"
        "suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules['__main__'])\\n"
        "result = unittest.TextTestRunner(verbosity=2).run(suite)\\n"
        "raise SystemExit(0 if result.wasSuccessful() else 1)\\n"
    )
    stdin_payload = runner
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="origin-docker-eval-") as directory:
        root = Path(directory)
        cidfile = root / "container.id"
        stdout_path = root / "stdout.log"
        stderr_path = root / "stderr.log"
        command = [
            docker_executable, "run", "--rm", "--pull=missing",
            "--cidfile", str(cidfile),
            "--network=none", "--read-only",
            "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--pids-limit=32", "--memory=256m", "--memory-swap=256m",
            "--cpus=1.0", "--user=65534:65534",
            "--ulimit=nofile=64:64", "--ulimit=fsize=1048576:1048576",
            "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=16m",
            "--env=PYTHONDONTWRITEBYTECODE=1",
            SANDBOX_IMAGE, "python", "-I", "-B", "-",
        ]
        try:
            with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                completed = subprocess.run(
                    command, input=stdin_payload, text=True,
                    stdout=stdout, stderr=stderr,
                    timeout=float(timeout_seconds) + 20.0,
                    check=False,
                )
            passed = completed.returncode == 0
            return {
                "passed": passed,
                "status": "passed" if passed else "failed",
                "return_code": completed.returncode,
                "duration_seconds": round(time.perf_counter() - started, 6),
                "stdout": _tail(stdout_path),
                "stderr": _tail(stderr_path),
                "sandbox": {
                    "runtime": "docker",
                    "image": SANDBOX_IMAGE,
                    "network": "disabled",
                    "root_filesystem": "read_only",
                    "memory_limit": "256m",
                    "cpu_limit": 1.0,
                    "pids_limit": 32,
                    "capabilities": "dropped_all",
                    "host_mounts": 0,
                },
            }
        except subprocess.TimeoutExpired:
            container_id = cidfile.read_text(encoding="utf-8").strip() if cidfile.exists() else ""
            if container_id:
                subprocess.run(
                    [docker_executable, "kill", container_id],
                    capture_output=True, timeout=5, check=False,
                )
                subprocess.run(
                    [docker_executable, "rm", "-f", container_id],
                    capture_output=True, timeout=5, check=False,
                )
            return {
                "passed": False,
                "status": "timeout",
                "return_code": None,
                "duration_seconds": round(time.perf_counter() - started, 6),
                "stdout": _tail(stdout_path) if stdout_path.exists() else "",
                "stderr": _tail(stderr_path) if stderr_path.exists() else "",
                "sandbox": {"runtime": "docker", "network": "disabled"},
            }
        except FileNotFoundError:
            return {
                "passed": False,
                "status": "sandbox_unavailable",
                "return_code": None,
                "duration_seconds": round(time.perf_counter() - started, 6),
                "stdout": "",
                "stderr": "Docker CLI could not be started.",
            }    runner = (
        "import json, sys, types, unittest, signal\\n"
        "data = json.loads(" + repr(payload) + ")\\n"
        "def _origin_timeout(_signum, _frame): raise TimeoutError('execution time limit exceeded')\\n"
        "signal.signal(signal.SIGALRM, _origin_timeout)\\n"
        "signal.setitimer(signal.ITIMER_REAL, " + repr(float(timeout_seconds)) + ")\\n"
        "candidate = types.ModuleType('candidate')\\n"
        "exec(compile(data['code'], '<origin-candidate>', 'exec'), candidate.__dict__)\\n"
        "sys.modules['candidate'] = candidate\\n"
        "exec(compile(data['tests'], '<origin-tests>', 'exec'), globals())\\n"
        "suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules['__main__'])\\n"
        "result = unittest.TextTestRunner(verbosity=2).run(suite)\\n"
        "raise SystemExit(0 if result.wasSuccessful() else 1)\\n"
    )
    stdin_payload = runner
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="origin-docker-eval-") as directory:
        root = Path(directory)
        cidfile = root / "container.id"
        stdout_path = root / "stdout.log"
        stderr_path = root / "stderr.log"
        command = [
            docker_executable, "run", "--rm", "--pull=missing",
            "--cidfile", str(cidfile),
            "--network=none", "--read-only",
            "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--pids-limit=32", "--memory=256m", "--memory-swap=256m",
            "--cpus=1.0", "--user=65534:65534",
            "--ulimit=nofile=64:64", "--ulimit=fsize=1048576:1048576",
            "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=16m",
            "--env=PYTHONDONTWRITEBYTECODE=1",
            SANDBOX_IMAGE, "python", "-I", "-B", "-",
        ]
        try:
            with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                completed = subprocess.run(
                    command, input=stdin_payload, text=True,
                    stdout=stdout, stderr=stderr,
                    timeout=float(timeout_seconds) + 20.0,
                    check=False,
                )
            passed = completed.returncode == 0
            return {
                "passed": passed,
                "status": "passed" if passed else "failed",
                "return_code": completed.returncode,
                "duration_seconds": round(time.perf_counter() - started, 6),
                "stdout": _tail(stdout_path),
                "stderr": _tail(stderr_path),
                "sandbox": {
                    "runtime": "docker",
                    "image": SANDBOX_IMAGE,
                    "network": "disabled",
                    "root_filesystem": "read_only",
                    "memory_limit": "256m",
                    "cpu_limit": 1.0,
                    "pids_limit": 32,
                    "capabilities": "dropped_all",
                    "host_mounts": 0,
                },
            }
        except subprocess.TimeoutExpired:
            container_id = cidfile.read_text(encoding="utf-8").strip() if cidfile.exists() else ""
            if container_id:
                subprocess.run(
                    [docker_executable, "kill", container_id],
                    capture_output=True, timeout=5, check=False,
                )
                subprocess.run(
                    [docker_executable, "rm", "-f", container_id],
                    capture_output=True, timeout=5, check=False,
                )
            return {
                "passed": False,
                "status": "timeout",
                "return_code": None,
                "duration_seconds": round(time.perf_counter() - started, 6),
                "stdout": _tail(stdout_path) if stdout_path.exists() else "",
                "stderr": _tail(stderr_path) if stderr_path.exists() else "",
                "sandbox": {"runtime": "docker", "network": "disabled"},
            }
        except FileNotFoundError:
            return {
                "passed": False,
                "status": "sandbox_unavailable",
                "return_code": None,
                "duration_seconds": round(time.perf_counter() - started, 6),
                "stdout": "",
                "stderr": "Docker CLI could not be started.",
            }
