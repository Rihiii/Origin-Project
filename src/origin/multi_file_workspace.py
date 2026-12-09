"""Multi-file Python workspace evaluation for Origin Architect.

Candidate source is executed by the existing Docker runner. The runner is
resource-limited, but the tests and candidate share a container/interpreter;
this is not a tamper-proof hidden-test system or a formal VM boundary.
"""
from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import PurePosixPath
from typing import Any, Mapping

from .code_tasks import validate_code_tasks
from .sandbox_runner import MAX_SOURCE_BYTES, evaluate_python_solution_sandboxed

MAX_WORKSPACE_FILES = 64
MAX_WORKSPACE_BYTES = 48_000
_RESERVED_PREFIXES = ("__origin_tests__/",)


def validate_workspace_files(files: Mapping[str, str]) -> dict[str, str]:
    """Validate a flat mapping of safe relative POSIX paths to Python source."""
    if not isinstance(files, Mapping) or not files:
        raise ValueError("workspace files must be a non-empty path-to-source mapping")
    if len(files) > MAX_WORKSPACE_FILES:
        raise ValueError(f"workspace may contain at most {MAX_WORKSPACE_FILES} files")
    normalized: dict[str, str] = {}
    total_bytes = 0
    for raw_path, source in files.items():
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("workspace paths must be non-empty strings")
        if not isinstance(source, str) or (not source.strip() and PurePosixPath(raw_path).name != "__init__.py"):
            raise ValueError(f"workspace source for {raw_path!r} must be non-empty text unless it is a package marker")
        if "\\" in raw_path or "\x00" in raw_path:
            raise ValueError(f"workspace path is not a safe POSIX relative path: {raw_path!r}")
        path = PurePosixPath(raw_path)
        if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
            raise ValueError(f"workspace path escapes its root: {raw_path!r}")
        canonical = path.as_posix()
        if canonical.startswith(_RESERVED_PREFIXES):
            raise ValueError(f"workspace path uses a reserved directory: {canonical}")
        if not canonical.endswith(".py"):
            raise ValueError(f"only Python source files are supported: {canonical}")
        if canonical in normalized:
            raise ValueError(f"duplicate workspace path: {canonical}")
        normalized[canonical] = source
        total_bytes += len(source.encode("utf-8"))
    if total_bytes > MAX_WORKSPACE_BYTES:
        raise ValueError(f"workspace source exceeds {MAX_WORKSPACE_BYTES} bytes")
    return dict(sorted(normalized.items()))


def _build_bootstrap(files: Mapping[str, str]) -> str:
    payload = json.dumps(files, ensure_ascii=False, sort_keys=True)
    return (
        "import json, pathlib, sys, tempfile\n"
        f"_origin_files = json.loads({payload!r})\n"
        "_origin_root = pathlib.Path(tempfile.mkdtemp(prefix='origin-workspace-', dir='/tmp'))\n"
        "for _origin_name, _origin_source in _origin_files.items():\n"
        "    _origin_target = _origin_root.joinpath(*_origin_name.split('/'))\n"
        "    _origin_target.parent.mkdir(parents=True, exist_ok=True)\n"
        "    _origin_target.write_text(_origin_source, encoding='utf-8')\n"
        "sys.path.insert(0, str(_origin_root))\n"
        "candidate_workspace = _origin_root\n"
    )


def evaluate_python_workspace_sandboxed(
    files: Mapping[str, str],
    tests: str,
    *,
    timeout_seconds: float = 5.0,
    evaluator=evaluate_python_solution_sandboxed,
) -> dict[str, Any]:
    """Evaluate a multi-file Python project against unittest source."""
    normalized = validate_workspace_files(files)
    if not isinstance(tests, str) or not tests.strip():
        raise ValueError("tests must be non-empty Python unittest source")
    if len(tests.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError(f"tests must be at most {MAX_SOURCE_BYTES} bytes")
    bootstrap = _build_bootstrap(normalized)
    if len(bootstrap.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError(f"serialized workspace bootstrap exceeds sandbox limit of {MAX_SOURCE_BYTES} bytes")
    result = evaluator(bootstrap, tests, timeout_seconds=timeout_seconds)
    return {
        **result,
        "workspace": {
            "files": len(normalized),
            "paths": list(normalized),
            "source_sha256": hashlib.sha256(
                json.dumps(normalized, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest(),
        },
    }


def evaluate_multi_file_tasks(
    tasks,
    solutions: Mapping[str, Mapping[str, str]],
    *,
    timeout_seconds: float = 5.0,
    evaluator=evaluate_python_workspace_sandboxed,
) -> dict[str, Any]:
    """Evaluate a task-ID to multi-file source mapping."""
    records = validate_code_tasks(tasks)
    if not isinstance(solutions, Mapping):
        raise TypeError("solutions must map task IDs to workspace file mappings")
    unknown = set(solutions) - {task["id"] for task in records}
    if unknown:
        raise ValueError("solutions contain unknown task IDs: " + ", ".join(sorted(unknown)))
    results = []
    for task in records:
        files = solutions.get(task["id"])
        if files is None:
            result = {
                "passed": False, "status": "missing_solution", "return_code": None,
                "duration_seconds": 0.0, "stdout": "",
                "stderr": "No workspace solution supplied for this task.",
            }
        else:
            result = evaluator(files, task["tests"], timeout_seconds=timeout_seconds)
        results.append({
            "id": task["id"], "category": task["category"],
            "difficulty": task["difficulty"], "task_type": task["task_type"],
            **result,
        })
    passed = sum(bool(item["passed"]) for item in results)
    return {
        "format": "origin-architect-multi-file-evaluation",
        "version": 1,
        "scope": "multi_file_python_workspaces",
        "warning": (
            "Scores cover only supplied tests. Candidate code and tests share the "
            "sandbox runtime; this is not tamper-proof hidden-test isolation."
        ),
        "summary": {
            "tasks": len(results), "passed": passed,
            "failed": len(results) - passed,
            "pass_rate": passed / len(results) if results else 0.0,
            "complete": all(item["status"] != "sandbox_unavailable" for item in results)
                        and all(item["status"] != "missing_solution" for item in results),
        },
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate ORIGIN multi-file Python workspaces.")
    parser.add_argument("--tasks", required=True, help="JSONL tasks with unittest source")
    parser.add_argument("--solutions", required=True, help="JSON mapping task IDs to {path: source}")
    parser.add_argument("--output", default="-", help="Report JSON path, or - for stdout")
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args(argv)
    tasks = []
    with open(args.tasks, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    tasks.append(json.loads(line))
                except json.JSONDecodeError as error:
                    parser.error(f"invalid task JSON on line {line_number}: {error}")
    solutions = json.loads(open(args.solutions, encoding="utf-8").read())
    report = evaluate_multi_file_tasks(tasks, solutions, timeout_seconds=args.timeout)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output == "-":
        print(rendered)
    else:
        from pathlib import Path
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["summary"]["complete"] and report["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
