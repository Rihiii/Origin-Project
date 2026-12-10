"""Executable, held-out programming-task evaluation for ORIGIN.

Only run candidate code from trusted sources: subprocess isolation and a timeout
are provided, but this is not a security sandbox.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Mapping


TASK_CATEGORIES = {
    "fundamentals", "algorithms", "data_structures", "debugging",
    "testing", "refactoring", "software_design", "multi_file",
}
TASK_DIFFICULTIES = {"easy", "medium", "hard"}
TASK_TYPES = {"implementation", "debugging", "testing", "refactoring"}
SUPPORTED_LANGUAGES = {"python", "java", "csharp", "cpp"}
LANGUAGE_ALIASES = {"c#": "csharp", "c++": "cpp", "c-sharp": "csharp"}


def validate_code_tasks(tasks: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate and normalize benchmark tasks."""
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, task in enumerate(tasks):
        if not isinstance(task, Mapping):
            raise TypeError(f"task {index} must be a mapping")
        task_id = task.get("id")
        prompt = task.get("prompt")
        language = task.get("language", "python")
        tests = task.get("tests")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"task {index} id must be a non-empty string")
        task_id = task_id.strip()
        if task_id in seen_ids:
            raise ValueError(f"duplicate task id: {task_id}")
        seen_ids.add(task_id)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"task {task_id} prompt must be a non-empty string")
        if not isinstance(language, str):
            raise ValueError(f"unsupported executable language for {task_id}: {language}")
        language = LANGUAGE_ALIASES.get(language.strip().lower(), language.strip().lower())
        if language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"unsupported executable language for {task_id}: {language}")
        if not isinstance(tests, str) or not tests.strip():
            raise ValueError(f"task {task_id} tests must be a non-empty Python unittest source")
        starter = task.get("starter_code", "")
        if not isinstance(starter, str):
            raise ValueError(f"task {task_id} starter_code must be a string")
        category = task.get("category", "fundamentals")
        difficulty = task.get("difficulty", "easy")
        task_type = task.get("task_type", "implementation")
        for field, value, allowed in (
            ("category", category, TASK_CATEGORIES),
            ("difficulty", difficulty, TASK_DIFFICULTIES),
            ("task_type", task_type, TASK_TYPES),
        ):
            if not isinstance(value, str) or value not in allowed:
                raise ValueError(
                    f"task {task_id} has invalid {field} {value!r}; "
                    f"expected one of {sorted(allowed)}"
                )
        normalized.append({
            "id": task_id,
            "language": language,
            "category": category,
            "difficulty": difficulty,
            "task_type": task_type,
            "prompt": prompt.strip(),
            "starter_code": starter,
            "tests": tests,
        })
    if not normalized:
        raise ValueError("code task dataset must not be empty")
    return normalized


def load_code_tasks(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate a UTF-8 JSONL programming benchmark."""
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on line {line_number}") from error
            records.append(record)
    return validate_code_tasks(records)


def evaluate_python_solution(
    code: str,
    tests: str,
    *,
    timeout_seconds: float = 3.0,
) -> dict[str, Any]:
    """Run a candidate against trusted unittest source in a temporary subprocess.

    This limits accidental hangs and keeps candidate files temporary. It does
    NOT prevent filesystem, process, or network access; never use with
    untrusted code on a machine containing sensitive data.
    """
    if not isinstance(code, str):
        raise TypeError("code must be a string")
    if not isinstance(tests, str) or not tests.strip():
        raise ValueError("tests must be a non-empty string")
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="origin-code-eval-") as directory:
        root = Path(directory)
        candidate_path = root / "candidate.py"
        runner_path = root / "test_runner.py"
        candidate_path.write_text(code, encoding="utf-8")
        runner_path.write_text(
            "import importlib.util, unittest\n"
            "spec = importlib.util.spec_from_file_location('candidate', 'candidate.py')\n"
            "candidate = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(candidate)\n"
            + tests + "\n"
            "result = unittest.TextTestRunner(verbosity=2).run("
            "unittest.defaultTestLoader.loadTestsFromModule(__import__('__main__')))\n"
            "raise SystemExit(0 if result.wasSuccessful() else 1)\n",
            encoding="utf-8",
        )
        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        try:
            completed = subprocess.run(
                [sys.executable, "-I", "-B", str(runner_path)],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=float(timeout_seconds),
                check=False,
            )
            passed = completed.returncode == 0
            return {
                "passed": passed,
                "status": "passed" if passed else "failed",
                "return_code": completed.returncode,
                "duration_seconds": round(time.perf_counter() - started, 6),
                "stdout": completed.stdout[-12000:],
                "stderr": completed.stderr[-12000:],
            }
        except subprocess.TimeoutExpired as error:
            return {
                "passed": False,
                "status": "timeout",
                "return_code": None,
                "duration_seconds": round(time.perf_counter() - started, 6),
                "stdout": (error.stdout or "")[-12000:] if isinstance(error.stdout, str) else "",
                "stderr": (error.stderr or "")[-12000:] if isinstance(error.stderr, str) else "",
            }


def evaluate_code_tasks(
    tasks: Iterable[Mapping[str, Any]],
    solutions: Mapping[str, str],
    *,
    timeout_seconds: float = 3.0,
) -> dict[str, Any]:
    """Evaluate supplied Python solutions and return task-level diagnostics."""
    records = validate_code_tasks(tasks)
    results = []
    for task in records:
        solution = solutions.get(task["id"])
        if solution is None:
            result = {
                "passed": False,
                "status": "missing_solution",
                "return_code": None,
                "duration_seconds": 0.0,
                "stdout": "",
                "stderr": "No solution supplied for this task.",
            }
        else:
            result = evaluate_python_solution(
                solution, task["tests"], timeout_seconds=timeout_seconds
            )
        results.append({"id": task["id"], **result})
    passed = sum(item["passed"] for item in results)
    total = len(results)
    task_by_id = {task["id"]: task for task in records}
    grouped: dict[str, dict[str, dict[str, int]]] = {
        "category": {}, "difficulty": {}, "task_type": {}
    }
    for result in results:
        task = task_by_id[result["id"]]
        for dimension in grouped:
            key = task[dimension]
            bucket = grouped[dimension].setdefault(key, {"tasks": 0, "passed": 0, "failed": 0})
            bucket["tasks"] += 1
            bucket["passed"] += int(result["passed"])
            bucket["failed"] += int(not result["passed"])
    for dimension in grouped.values():
        for bucket in dimension.values():
            bucket["pass_rate"] = bucket["passed"] / bucket["tasks"]
    return {
        "format": "origin-code-evaluation",
        "version": 1,
        "scope": "trusted_python_unit_test_tasks",
        "warning": (
            "Pass rate measures only the supplied tests. It does not establish "
            "general programming ability, security, code quality, or correctness "
            "outside this benchmark. Candidate code is not sandboxed."
        ),
        "summary": {
            "tasks": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": passed / total if total else 0.0,
        },
        "breakdown": grouped,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate ORIGIN Python code solutions.")
    parser.add_argument("--tasks", required=True, help="Trusted benchmark JSONL file")
    parser.add_argument("--solutions", required=True, help="JSON object mapping task IDs to Python source")
    parser.add_argument("--output", default="-", help="Report JSON path, or - for stdout")
    parser.add_argument("--timeout", type=float, default=3.0)
    args = parser.parse_args(argv)
    tasks = load_code_tasks(args.tasks)
    solutions = json.loads(Path(args.solutions).read_text(encoding="utf-8"))
    if not isinstance(solutions, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in solutions.items()):
        parser.error("solutions file must contain a JSON object mapping IDs to source strings")
    report = evaluate_code_tasks(tasks, solutions, timeout_seconds=args.timeout)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output == "-":
        print(rendered)
    else:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
