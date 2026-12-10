"""Polyglot, Docker-isolated project evaluation for Origin Architect.

Supported language contracts:
- Python: __origin_tests__/test_project.py (unittest)
- Java: __origin_tests__/OriginTests.java (main class OriginTests)
- C#: __origin_tests__/OriginTests.cs (static Main entry point)
- C++: __origin_tests__/origin_tests.cpp (test main)

Candidate code and tests share a container and are not a tamper-proof hidden-test
boundary. Docker daemon, host kernel, and compiler images remain trusted.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import PurePosixPath
from typing import Any, Mapping

from .sandbox_runner import MAX_OUTPUT_BYTES, MAX_TIMEOUT_SECONDS, _tail

LANGUAGE_IMAGES = {
    "python": "origin-architect-python:2026-12-10",
    "java": "origin-architect-java:2026-12-10",
    "csharp": "origin-architect-csharp:2026-12-10",
    "cpp": "origin-architect-cpp:2026-12-10",
}

LANGUAGE_ALIASES = {"c#": "csharp", "c++": "cpp", "c-sharp": "csharp"}


def normalize_language(language: str) -> str:
    """Normalize canonical language IDs and common display labels."""
    if not isinstance(language, str):
        raise ValueError(f"unsupported language: {language!r}; expected one of {sorted(LANGUAGE_IMAGES)}")
    normalized = LANGUAGE_ALIASES.get(language.strip().lower(), language.strip().lower())
    if normalized not in LANGUAGE_IMAGES:
        raise ValueError(f"unsupported language: {language!r}; expected one of {sorted(LANGUAGE_IMAGES)}")
    return normalized
MAX_PROJECT_FILES = 64
MAX_PROJECT_BYTES = 48_000
MAX_TEST_BYTES = 32_000
TEST_PREFIX = "__origin_tests__/"


def validate_polyglot_project(language: str, files: Mapping[str, str]) -> dict[str, str]:
    """Validate safe relative paths, source extensions, and language test contract."""
    language = normalize_language(language)
    if not isinstance(files, Mapping) or not files:
        raise ValueError("project files must be a non-empty path-to-source mapping")
    if len(files) > MAX_PROJECT_FILES:
        raise ValueError(f"project may contain at most {MAX_PROJECT_FILES} files")
    extensions = {
        "python": {".py"},
        "java": {".java"},
        "csharp": {".cs"},
        "cpp": {".h", ".hpp", ".hh", ".c", ".cc", ".cpp"},
    }[language]
    test_files = {
        "python": TEST_PREFIX + "test_project.py",
        "java": TEST_PREFIX + "OriginTests.java",
        "csharp": TEST_PREFIX + "OriginTests.cs",
        "cpp": TEST_PREFIX + "origin_tests.cpp",
    }
    normalized: dict[str, str] = {}
    total = 0
    for raw_path, source in files.items():
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("project paths must be non-empty strings")
        is_python_package_marker = (
            language == "python" and PurePosixPath(raw_path).name == "__init__.py"
        )
        if not isinstance(source, str) or (not source.strip() and not is_python_package_marker):
            raise ValueError(f"project source for {raw_path!r} must be non-empty text unless it is a Python package marker")
        if "\\" in raw_path or "\x00" in raw_path:
            raise ValueError(f"project path is not a safe POSIX relative path: {raw_path!r}")
        path = PurePosixPath(raw_path)
        if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
            raise ValueError(f"project path escapes its root: {raw_path!r}")
        canonical = path.as_posix()
        if canonical in normalized:
            raise ValueError(f"duplicate project path: {canonical}")
        if path.suffix.lower() not in extensions:
            raise ValueError(f"unsupported {language} source extension: {canonical}")
        if canonical.startswith(TEST_PREFIX) and canonical != test_files[language]:
            raise ValueError(f"reserved test directory only permits {test_files[language]}")
        normalized[canonical] = source
        total += len(source.encode("utf-8"))
    if test_files[language] not in normalized:
        raise ValueError(
            f"{language} project must include its test harness at {test_files[language]}"
        )
    if total > MAX_PROJECT_BYTES:
        raise ValueError(f"project source exceeds {MAX_PROJECT_BYTES} bytes")
    return dict(sorted(normalized.items()))


def _runner_script(language: str) -> str:
    """Return a fixed, language-specific build/test runner; no user shell commands."""
    return StringRunner.script(language)


class StringRunner:
    @staticmethod
    def script(language: str) -> str:
        return (
            "import json, os, pathlib, subprocess, sys, tempfile, unittest\n"
            "data = json.loads(sys.stdin.read())\n"
            "root = pathlib.Path('/tmp/origin-project')\n"
            "root.mkdir(parents=True, exist_ok=True)\n"
            "for name, source in data['files'].items():\n"
            "    target = root.joinpath(*name.split('/'))\n"
            "    target.parent.mkdir(parents=True, exist_ok=True)\n"
            "    target.write_text(source, encoding='utf-8')\n"
            f"language = {language!r}\n"
            "if language == 'python':\n"
            "    test_dir = root / '__origin_tests__'; (test_dir / '__init__.py').write_text('', encoding='utf-8')\n"
            "    sys.path.insert(0, str(root))\n"
            "    suite = unittest.defaultTestLoader.discover(str(root / '__origin_tests__'), pattern='test_project.py', top_level_dir=str(root))\n"
            "    result = unittest.TextTestRunner(verbosity=2).run(suite)\n"
            "    raise SystemExit(0 if result.wasSuccessful() else 1)\n"
            "if language == 'java':\n"
            "    build = root / 'build'; build.mkdir()\n"
            "    sources = sorted(str(p) for p in root.rglob('*.java'))\n"
            "    compile_result = subprocess.run(['javac', '-encoding', 'UTF-8', '-d', str(build), *sources], cwd=root)\n"
            "    if compile_result.returncode: raise SystemExit(compile_result.returncode)\n"
            "    raise SystemExit(subprocess.run(['java', '-cp', str(build), 'OriginTests'], cwd=root).returncode)\n"
            "if language == 'cpp':\n"
            "    sources = sorted(str(p) for p in root.rglob('*') if p.suffix in {'.cpp', '.cc', '.c'} and '__origin_tests__' not in p.parts)\n"
            "    sources += [str(root / '__origin_tests__' / 'origin_tests.cpp')]\n"
            "    binary = root / 'origin-tests'\n"
            "    compile_result = subprocess.run(['g++', '-std=c++20', '-O2', '-pipe', '-I', str(root), *sources, '-o', str(binary)], cwd=root)\n"
            "    if compile_result.returncode: raise SystemExit(compile_result.returncode)\n"
            "    raise SystemExit(subprocess.run([str(binary)], cwd=root).returncode)\n"
            "if language == 'csharp':\n"
            "    for directory in ('/tmp/dotnet', '/tmp/nuget', '/tmp/.dotnet/shm', '/tmp/runtime'): pathlib.Path(directory).mkdir(parents=True, exist_ok=True)\n"
            "    os.environ['HOME'] = '/tmp/dotnet'; os.environ['DOTNET_CLI_HOME'] = '/tmp/dotnet'; os.environ['TMPDIR'] = '/tmp'; os.environ['XDG_RUNTIME_DIR'] = '/tmp/runtime'; pathlib.Path('/tmp/runtime').chmod(0o700)\n"
            "    project = root / 'Origin.csproj'\n"
            "    project.write_text('<Project Sdk=\"Microsoft.NET.Sdk\"><PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net8.0</TargetFramework><StartupObject>OriginTests</StartupObject><ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable></PropertyGroup></Project>', encoding='utf-8')\n"
            "    build = subprocess.run(['dotnet', 'build', str(project), '--configuration', 'Release', '--verbosity', 'minimal', '--disable-build-servers', '-m:1', '-p:RestoreIgnoreFailedSources=true'], cwd=root, capture_output=True, text=True)\n"
            "    sys.stdout.write(build.stdout); sys.stderr.write(build.stderr)\n"
            "    print('DOTNET_BUILD_RETURN_CODE', build.returncode, flush=True)\n"
            "    if build.returncode: raise SystemExit(build.returncode)\n"
            "    assembly = root / 'bin' / 'Release' / 'net8.0' / 'Origin.dll'\n"
            "    run = subprocess.run(['dotnet', str(assembly)], cwd=root, capture_output=True, text=True)\n"
            "    sys.stdout.write(run.stdout); sys.stderr.write(run.stderr)\n"
            "    print('DOTNET_RUN_RETURN_CODE', run.returncode, flush=True)\n"
            "    raise SystemExit(run.returncode)\n"
            "raise SystemExit(2)\n"
        )


def evaluate_polyglot_project_sandboxed(
    language: str,
    files: Mapping[str, str],
    *,
    timeout_seconds: float = 20.0,
    docker_executable: str = "docker",
) -> dict[str, Any]:
    """Compile/run a validated multi-file project using a pinned language image."""
    language = normalize_language(language)
    normalized = validate_polyglot_project(language, files)
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= MAX_TIMEOUT_SECONDS:
        raise ValueError(f"timeout_seconds must be finite and between 0 and {MAX_TIMEOUT_SECONDS}")
    if not isinstance(docker_executable, str) or not docker_executable.strip():
        raise ValueError("docker_executable must be a non-empty executable name")
    if shutil.which(docker_executable) is None:
        return {
            "passed": False, "status": "sandbox_unavailable", "return_code": None,
            "duration_seconds": 0.0, "stdout": "",
            "stderr": "Docker CLI was not found or is not available on PATH.",
            "language": language, "image": LANGUAGE_IMAGES[language],
        }

    payload = json.dumps({"files": normalized}, ensure_ascii=False)
    runner = _runner_script(language)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="origin-polyglot-") as directory:
        root = __import__("pathlib").Path(directory)
        cidfile = root / "container.id"
        stdout_path = root / "stdout.log"
        stderr_path = root / "stderr.log"
        command = [
            docker_executable, "run", "--rm", "--pull=missing", "--cidfile", str(cidfile),
            "--network=none", "--read-only", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--pids-limit=256",
            "--memory=2048m", "--memory-swap=2048m", "--cpus=1.0",
            "--user=65534:65534", "--ulimit=nofile=512:512",
            "--ulimit=core=0:0",
            "--tmpfs=/tmp:rw,exec,nosuid,nodev,size=512m",
            "--env=DOTNET_CLI_HOME=/tmp/dotnet",
            "--env=HOME=/tmp/dotnet",
            "--env=TMPDIR=/tmp",
            "--env=XDG_RUNTIME_DIR=/tmp/runtime",
            "--env=DOTNET_CLI_TELEMETRY_OPTOUT=1",
            "--env=DOTNET_PROCESSOR_COUNT=1",
            "--env=DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE=1",
            "--env=DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1",
            "--env=DOTNET_NOLOGO=1",
            "--env=NUGET_PACKAGES=/tmp/nuget",
            "-i", LANGUAGE_IMAGES[language],
            "timeout", "-s", "KILL", str(timeout_seconds), "python", "-I", "-B", "-c", runner,
        ]
        try:
            with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                completed = subprocess.run(
                    command, input=payload, text=True, stdout=stdout, stderr=stderr,
                    timeout=float(timeout_seconds) + 90.0, check=False,
                )
            passed = completed.returncode == 0
            status = "passed" if passed else (
                "resource_limit_or_timeout" if completed.returncode in {124, 137, 143}
                else "compile_or_test_failed"
            )
            return {
                "passed": passed, "status": status,
                "return_code": completed.returncode,
                "duration_seconds": round(time.perf_counter() - started, 6),
                "stdout": _tail(stdout_path), "stderr": _tail(stderr_path),
                "language": language, "image": LANGUAGE_IMAGES[language],
                "project": {
                    "files": len(normalized),
                    "paths": list(normalized),
                    "source_bytes": sum(len(value.encode("utf-8")) for value in normalized.values()),
                },
                "sandbox": {
                    "runtime": "docker", "network": "disabled",
                    "root_filesystem": "read_only", "memory_limit": "2048m",
                    "cpu_limit": 1.0, "host_mounts": 0,
                },
            }
        except subprocess.TimeoutExpired:
            container_id = cidfile.read_text(encoding="utf-8").strip() if cidfile.exists() else ""
            if container_id:
                for action in ("kill", "rm"):
                    try:
                        args = [docker_executable, action, "-f", container_id] if action == "rm" else [docker_executable, action, container_id]
                        subprocess.run(args, capture_output=True, timeout=5, check=False)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            return {
                "passed": False, "status": "timeout", "return_code": None,
                "duration_seconds": round(time.perf_counter() - started, 6),
                "stdout": _tail(stdout_path) if stdout_path.exists() else "",
                "stderr": _tail(stderr_path) if stderr_path.exists() else "",
                "language": language, "image": LANGUAGE_IMAGES[language],
            }
        except FileNotFoundError:
            return {
                "passed": False, "status": "sandbox_unavailable", "return_code": None,
                "duration_seconds": round(time.perf_counter() - started, 6),
                "stdout": "", "stderr": "Docker CLI could not be started.",
                "language": language, "image": LANGUAGE_IMAGES[language],
            }


def evaluate_polyglot_tasks(
    tasks,
    solutions: Mapping[str, Mapping[str, str]],
    *,
    timeout_seconds: float = 12.0,
    evaluator=evaluate_polyglot_project_sandboxed,
) -> dict[str, Any]:
    """Evaluate language-tagged task IDs mapped to multi-file project solutions."""
    from .code_tasks import validate_code_tasks

    records = validate_code_tasks(tasks)
    if not isinstance(solutions, Mapping):
        raise TypeError("solutions must map task IDs to project file mappings")
    unknown = set(solutions) - {task["id"] for task in records}
    if unknown:
        raise ValueError("solutions contain unknown task IDs: " + ", ".join(sorted(unknown)))
    results = []
    for task in records:
        project = solutions.get(task["id"])
        if project is None:
            result = {
                "passed": False, "status": "missing_solution", "return_code": None,
                "duration_seconds": 0.0, "stdout": "",
                "stderr": "No project solution supplied.",
            }
        else:
            result = evaluator(task["language"], project, timeout_seconds=timeout_seconds)
        results.append({
            "id": task["id"], "language": task["language"],
            "category": task["category"], "difficulty": task["difficulty"],
            "task_type": task["task_type"], **result,
        })
    passed = sum(bool(item["passed"]) for item in results)
    by_language: dict[str, dict[str, int]] = {}
    for item in results:
        bucket = by_language.setdefault(item["language"], {"tasks": 0, "passed": 0, "failed": 0})
        bucket["tasks"] += 1
        bucket["passed"] += int(bool(item["passed"]))
        bucket["failed"] += int(not item["passed"])
    for bucket in by_language.values():
        bucket["pass_rate"] = bucket["passed"] / bucket["tasks"]
    return {
        "format": "origin-architect-polyglot-evaluation",
        "version": 1,
        "scope": "python_java_csharp_cpp_multi_file_projects",
        "summary": {
            "tasks": len(results), "passed": passed, "failed": len(results) - passed,
            "pass_rate": passed / len(results) if results else 0.0,
            "complete": all(item["status"] not in {"sandbox_unavailable", "missing_solution"} for item in results),
        },
        "breakdown": {"language": by_language},
        "results": results,
        "security_note": (
            "Docker provides defense in depth only. Candidate code and tests share the "
            "container; daemon, host kernel, and compiler images remain trusted."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI for compiler-backed multi-language project benchmark runs."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Evaluate ORIGIN Architect Python/Java/C#/C++ projects.")
    parser.add_argument("--tasks", required=True, help="JSONL tasks containing language and test harness source")
    parser.add_argument("--solutions", required=True, help="JSON mapping task IDs to {relative_path: source}")
    parser.add_argument("--output", default="-", help="Report JSON path, or - for stdout")
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args(argv)
    tasks = []
    with Path(args.tasks).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                tasks.append(json.loads(line))
            except json.JSONDecodeError as error:
                parser.error(f"invalid task JSON on line {line_number}: {error}")
    solutions = json.loads(Path(args.solutions).read_text(encoding="utf-8"))
    if not isinstance(solutions, dict):
        parser.error("solutions must be a JSON object mapping task IDs to project file mappings")
    report = evaluate_polyglot_tasks(tasks, solutions, timeout_seconds=args.timeout)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output == "-":
        print(rendered)
    else:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["summary"]["complete"] and report["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
