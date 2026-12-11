"""Bounded, test-feedback repair loop for Origin Architect projects.

This is an interactive agent workflow, separate from held-out benchmark scoring.
The model receives compiler diagnostics, but never receives the evaluator-owned
test harness or test source.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Mapping

from .polyglot_runner import TEST_PREFIX, validate_polyglot_project
from .architect_project_analysis import analyze_architect_project, analyze_architect_symbols

MAX_REPAIR_ATTEMPTS = 3
MAX_DIAGNOSTIC_CHARS = 6_000
SENSITIVE_DIAGNOSTIC_MARKERS = (
    "__origin_tests__",
    "OriginTests.java",
    "OriginTests.cs",
    "origin_tests.cpp",
    "test_project.py",
)


def _safe_diagnostics(result: Mapping[str, Any]) -> dict[str, Any]:
    """Keep compiler diagnostics while removing evaluator test-source locations."""
    raw = result.get("stderr", "")
    if not isinstance(raw, str):
        raw = ""
    lines = []
    skip_following = 0
    for line in raw.splitlines():
        if any(marker in line for marker in SENSITIVE_DIAGNOSTIC_MARKERS):
            skip_following = 2
            continue
        if skip_following:
            skip_following -= 1
            continue
        lines.append(line)
    diagnostic = "\n".join(lines).strip()
    if not diagnostic:
        diagnostic = "The compiler or test runner reported a failure without safe source diagnostics."
    return {
        "status": str(result.get("status", "unknown")),
        "return_code": result.get("return_code"),
        "stderr": diagnostic[:MAX_DIAGNOSTIC_CHARS],
    }


def build_architect_repair_prompt(
    task: Mapping[str, Any],
    project_files: Mapping[str, str],
    evaluation_result: Mapping[str, Any],
    *,
    attempt: int,
    lessons=None,
) -> str:
    """Build a repair prompt that excludes all evaluator-owned test files."""
    language = task.get("language")
    task_id = task.get("id")
    requirements = task.get("prompt")
    if not all(isinstance(value, str) and value.strip() for value in (language, task_id, requirements)):
        raise ValueError("repair task requires non-empty id, language, and prompt")
    source_files = {
        path: source for path, source in project_files.items()
        if isinstance(path, str) and not path.startswith(TEST_PREFIX)
    }
    if not source_files:
        raise ValueError("repair project has no source files")
    diagnostic = _safe_diagnostics(evaluation_result)
    architecture = analyze_architect_project(language, source_files)
    symbols = analyze_architect_symbols(language, source_files)
    rendered_files = []
    for path, source in sorted(source_files.items()):
        rendered_files.append(f"FILE: {path}\nSOURCE:\n{source}")
    return (
        "You are Origin Architect, repairing an existing software project.\n"
        f"Task ID: {task_id}\nLanguage: {language}\nRepair attempt: {attempt}\n\n"
        f"Original requirements:\n{requirements}\n\n"
        "Current source files:\n"
        + "\n\n".join(rendered_files)
        + "\n\nStatic project architecture (heuristic):\n"
        + json.dumps(architecture, ensure_ascii=False, indent=2)[:7000]
        + "\n\nFunction and class symbol map (language support is explicitly reported):\n"
        + json.dumps(symbols, ensure_ascii=False, indent=2)[:5000]
        + "\n\nSafe compiler diagnostics:\n"
        + json.dumps(diagnostic, ensure_ascii=False, indent=2)
        + "\n\nVerified reusable repair lessons (advisory):\n"
        + json.dumps(lessons or [], ensure_ascii=False, indent=2)
        + "\n\nReturn only a JSON object mapping every required relative source file path "
        "to its complete source text. You may add, update, or remove source files as needed. "
        "Do not include tests, test harnesses, markdown fences, shell commands, or explanations. "
        "Preserve the original requirements and public interfaces unless a correction is necessary."
    )


def _parse_repair_files(response: str) -> dict[str, str]:
    if not isinstance(response, str) or not response.strip():
        raise ValueError("repair generator returned an empty response")
    candidate = response.strip()
    fence = chr(96) * 3
    if candidate.startswith(fence) and candidate.endswith(fence):
        first_newline = candidate.find("\n")
        if first_newline < 0:
            raise ValueError("repair response contains an empty code fence")
        candidate = candidate[first_newline + 1:-len(fence)].strip()
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as error:
        raise ValueError("repair response must be a JSON path-to-source object") from error
    if not isinstance(value, dict) or not value:
        raise ValueError("repair response must contain at least one source file")
    if not all(isinstance(path, str) and isinstance(source, str) for path, source in value.items()):
        raise ValueError("repair response must map string paths to string source")
    if any(path.startswith(TEST_PREFIX) for path in value):
        raise ValueError("repair response must not contain evaluator-owned tests")
    return value


def repair_architect_project(
    task: Mapping[str, Any],
    project_files: Mapping[str, str],
    *,
    generate: Callable[[str], str],
    evaluate: Callable[..., Mapping[str, Any]],
    max_attempts: int = 2,
    timeout_seconds: float = 20.0,
    lesson_store=None,
) -> dict[str, Any]:
    """Run an initial evaluation and up to three bounded compiler-feedback repairs.

    Only ordinary compile/test failures are sent back for repair. Sandbox-unavailable,
    resource-limit, and timeout states stop immediately rather than encouraging the
    model to work around infrastructure or resource controls.
    """
    from .code_tasks import validate_code_tasks

    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or not 0 <= max_attempts <= MAX_REPAIR_ATTEMPTS:
        raise ValueError(f"max_attempts must be an integer between 0 and {MAX_REPAIR_ATTEMPTS}")
    records = validate_code_tasks([dict(task)])
    normalized_task = records[0]
    language = normalized_task["language"]
    if lesson_store is not None and not all(callable(getattr(lesson_store, name, None)) for name in ("retrieve", "add_verified_lesson")):
        raise TypeError("lesson_store must provide retrieve and add_verified_lesson")
    if not isinstance(project_files, Mapping):
        raise TypeError("project_files must map relative paths to source text")
    current = validate_polyglot_project(language, dict(project_files))
    attempts = []
    lesson_memory_warning = None
    result = evaluate(language, current, timeout_seconds=timeout_seconds)
    if not isinstance(result, Mapping):
        raise TypeError("evaluator must return a mapping")
    attempts.append({"attempt": 0, "result": _safe_diagnostics(result)})
    if result.get("passed"):
        return {
            "format": "origin-architect-repair",
            "version": 1,
            "task_id": normalized_task["id"],
            "language": language,
            "passed": True,
            "repair_attempts": 0,
            "stop_reason": "initial_pass",
            "attempts": attempts,
            "project_files": current,
        }

    stop_reason = str(result.get("status", "unknown"))
    for attempt in range(1, max_attempts + 1):
        if result.get("status") != "compile_or_test_failed":
            break
        previous_failure = result
        lessons = []
        if lesson_store is not None:
            lessons = lesson_store.retrieve(language=language, category=normalized_task.get("category", "general"), diagnostic=_safe_diagnostics(previous_failure).get("stderr", ""), limit=3)
        prompt = build_architect_repair_prompt(normalized_task, current, previous_failure, attempt=attempt, lessons=lessons)
        try:
            response = generate(prompt)
            source_files = _parse_repair_files(response)
            harness_paths = [path for path in current if path.startswith(TEST_PREFIX)]
            if len(harness_paths) != 1:
                raise ValueError("project must contain exactly one protected test harness")
            candidate = dict(source_files)
            candidate[harness_paths[0]] = current[harness_paths[0]]
            candidate = validate_polyglot_project(language, candidate)
        except (ValueError, TypeError) as error:
            attempts.append({
                "attempt": attempt,
                "result": {"status": "invalid_repair_output", "stderr": str(error)[:MAX_DIAGNOSTIC_CHARS]},
            })
            stop_reason = "invalid_repair_output"
            continue

        current = candidate
        result = evaluate(language, current, timeout_seconds=timeout_seconds)
        if not isinstance(result, Mapping):
            raise TypeError("evaluator must return a mapping")
        attempts.append({"attempt": attempt, "result": _safe_diagnostics(result)})
        stop_reason = str(result.get("status", "unknown"))
        if result.get("passed"):
            stop_reason = "repaired_and_passed"
            if lesson_store is not None:
                try:
                    lesson_store.add_verified_lesson(language=language, category=normalized_task.get("category", "general"), diagnostic=_safe_diagnostics(previous_failure).get("stderr", ""), evaluator_result=result)
                except Exception as error:
                    # Knowledge persistence is auxiliary: never turn a verified repair into a failed repair.
                    lesson_memory_warning = f"{type(error).__name__}: {error}"[:1000]
            break
        if result.get("status") != "compile_or_test_failed":
            break

    passed = bool(result.get("passed"))
    return {
        "format": "origin-architect-repair",
        "version": 1,
        "task_id": normalized_task["id"],
        "language": language,
        "passed": passed,
        "repair_attempts": max(0, len(attempts) - 1),
        "stop_reason": stop_reason,
        "attempts": attempts,
        "project_files": current,
        "note": "Interactive repair result; do not use this loop to tune against a held-out final test split.",
        **({"lesson_memory_warning": lesson_memory_warning} if lesson_memory_warning else {}),
    }
