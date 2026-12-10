"""Held-out, answer-keyed reasoning benchmarks for ORIGIN.

The solver receives prompts without reference answers. Reports retain task-set,
solver-output, and checkpoint hashes so changes can be compared reproducibly.
Exact-match scoring is intentionally conservative; it is not a universal
semantic judge and does not measure private chain-of-thought.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _normalize_answer(value: str) -> str:
    return " ".join(value.strip().casefold().split())


def validate_reasoning_tasks(tasks: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate tasks and keep answer keys separate from the solver payload."""
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    allowed_categories = {
        "mathematics", "logic", "constraints", "planning", "multi_step"
    }
    allowed_difficulties = {"easy", "medium", "hard"}
    for index, item in enumerate(tasks):
        if not isinstance(item, Mapping):
            raise TypeError(f"task {index} must be a mapping")
        task_id = item.get("id")
        prompt = item.get("prompt")
        category = item.get("category")
        difficulty = item.get("difficulty")
        answer = item.get("expected_answer")
        alternatives = item.get("acceptable_answers", [])
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"task {index} id must be non-empty text")
        task_id = task_id.strip()
        if task_id in seen:
            raise ValueError(f"duplicate reasoning task id: {task_id}")
        seen.add(task_id)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"task {task_id} prompt must be non-empty text")
        if not isinstance(category, str) or category not in allowed_categories:
            raise ValueError(f"task {task_id} has unsupported category")
        if not isinstance(difficulty, str) or difficulty not in allowed_difficulties:
            raise ValueError(f"task {task_id} has unsupported difficulty")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"task {task_id} expected_answer must be non-empty text")
        if (not isinstance(alternatives, list)
                or any(not isinstance(value, str) or not value.strip() for value in alternatives)):
            raise ValueError(f"task {task_id} acceptable_answers must be a list of non-empty strings")
        records.append({
            "id": task_id,
            "prompt": prompt.strip(),
            "category": category,
            "difficulty": difficulty,
            "expected_answer": answer.strip(),
            "acceptable_answers": [value.strip() for value in alternatives],
        })
    if not records:
        raise ValueError("reasoning task dataset must not be empty")
    return records


def load_reasoning_tasks(path: str | Path) -> list[dict[str, Any]]:
    """Load a UTF-8 JSONL reasoning dataset."""
    tasks = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                tasks.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on line {line_number}") from error
    return validate_reasoning_tasks(tasks)


def run_reasoning_benchmark(
    tasks: Iterable[Mapping[str, Any]],
    solver: Callable[[Mapping[str, str]], str],
    *,
    evaluation_split: str,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run a solver on prompts without answer keys and score exact normalized answers.

    The callback receives only id, prompt, category, and difficulty. Exceptions
    become task-level generation errors rather than silently disappearing.
    """
    if evaluation_split not in {"validation", "test"}:
        raise ValueError("evaluation_split must be 'validation' or 'test'")
    if not callable(solver):
        raise TypeError("solver must be callable")
    records = validate_reasoning_tasks(tasks)
    manifest = [
        {key: task[key] for key in (
            "id", "prompt", "category", "difficulty",
            "expected_answer", "acceptable_answers"
        )}
        for task in records
    ]
    checkpoint_hash = None
    if checkpoint_path is not None:
        digest = hashlib.sha256()
        with Path(checkpoint_path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        checkpoint_hash = digest.hexdigest()

    results = []
    for task in records:
        public_task = {
            key: task[key] for key in ("id", "prompt", "category", "difficulty")
        }
        try:
            answer = solver(public_task)
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("solver must return non-empty text")
            normalized = _normalize_answer(answer)
            accepted = {
                _normalize_answer(task["expected_answer"]),
                *(_normalize_answer(value) for value in task["acceptable_answers"]),
            }
            passed = normalized in accepted
            results.append({
                "id": task["id"],
                "category": task["category"],
                "difficulty": task["difficulty"],
                "passed": passed,
                "status": "passed" if passed else "incorrect",
                "answer": answer.strip(),
                "answer_sha256": hashlib.sha256(answer.strip().encode("utf-8")).hexdigest(),
                "expected_answer": task["expected_answer"],
            })
        except Exception as error:
            results.append({
                "id": task["id"],
                "category": task["category"],
                "difficulty": task["difficulty"],
                "passed": False,
                "status": "generation_error",
                "answer": "",
                "answer_sha256": None,
                "expected_answer": task["expected_answer"],
                "error": f"{type(error).__name__}: {error}"[:1000],
            })

    breakdown: dict[str, dict[str, dict[str, Any]]] = {
        "category": {}, "difficulty": {}
    }
    for row in results:
        for dimension in breakdown:
            key = row[dimension]
            bucket = breakdown[dimension].setdefault(
                key, {"tasks": 0, "passed": 0, "failed": 0}
            )
            bucket["tasks"] += 1
            bucket["passed"] += int(row["passed"])
            bucket["failed"] += int(not row["passed"])
    for dimension in breakdown.values():
        for bucket in dimension.values():
            bucket["pass_rate"] = bucket["passed"] / bucket["tasks"]

    passed = sum(row["passed"] for row in results)
    return {
        "format": "origin-reasoning-benchmark",
        "version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_split": evaluation_split,
        "task_set_sha256": _hash(manifest),
        "solver_output_sha256": _hash({
            row["id"]: row["answer_sha256"] for row in results
        }),
        "checkpoint_sha256": checkpoint_hash,
        "scoring": "casefolded_whitespace_normalized_exact_match",
        "summary": {
            "tasks": len(results),
            "passed": passed,
            "failed": len(results) - passed,
            "pass_rate": passed / len(results),
            "complete": all(row["status"] != "generation_error" for row in results),
        },
        "breakdown": breakdown,
        "results": results,
        "interpretation_limits": [
            "Exact-match scoring is conservative and may reject semantically equivalent wording.",
            "A score measures only this task set; it is not a general intelligence or reasoning percentage.",
            "The benchmark checks final answers, not private chain-of-thought or proof validity.",
            "Keep test tasks untouched until model selection is complete.",
            "A checkpoint hash identifies weights but does not prove the solver used that checkpoint.",
        ],
    }


def compare_reasoning_benchmarks(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any]
) -> dict[str, Any]:
    """Compare complete runs on the same frozen split and task manifest."""
    for name, report in (("baseline", baseline), ("candidate", candidate)):
        if not isinstance(report, Mapping) or report.get("format") != "origin-reasoning-benchmark":
            raise ValueError(f"{name} is not an ORIGIN reasoning benchmark")
        summary = report.get("summary")
        results = report.get("results")
        if not isinstance(summary, Mapping) or not summary.get("complete"):
            raise ValueError(f"{name} benchmark is incomplete")
        if not isinstance(results, list) or not results:
            raise ValueError(f"{name} benchmark has no valid results")
        ids = [row.get("id") for row in results if isinstance(row, Mapping)]
        if len(ids) != len(results) or any(not isinstance(value, str) or not value for value in ids):
            raise ValueError(f"{name} benchmark has malformed result rows")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{name} benchmark contains duplicate result IDs")
        if any(not isinstance(row.get("passed"), bool) for row in results):
            raise ValueError(f"{name} benchmark contains invalid pass/fail values")
        passed_count = sum(row["passed"] for row in results)
        if (summary.get("tasks") != len(results)
                or summary.get("passed") != passed_count
                or summary.get("failed") != len(results) - passed_count):
            raise ValueError(f"{name} benchmark summary does not match its result rows")
        if not isinstance(summary.get("pass_rate"), (int, float)) or isinstance(summary.get("pass_rate"), bool):
            raise ValueError(f"{name} benchmark has invalid pass rate")
        if abs(summary["pass_rate"] - passed_count / len(results)) > 1e-12:
            raise ValueError(f"{name} benchmark pass rate does not match its result rows")
        if not isinstance(report.get("task_set_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", report["task_set_sha256"]):
            raise ValueError(f"{name} benchmark has invalid task-set hash")
    if baseline.get("task_set_sha256") != candidate.get("task_set_sha256"):
        raise ValueError("reasoning task sets differ")
    if baseline.get("evaluation_split") != candidate.get("evaluation_split"):
        raise ValueError("evaluation splits differ")
    before = {row["id"]: row for row in baseline["results"]}
    after = {row["id"]: row for row in candidate["results"]}
    if set(before) != set(after):
        raise ValueError("reasoning task IDs differ")
    improved, regressed, unchanged = [], [], []
    for task_id in sorted(before):
        old, new = bool(before[task_id]["passed"]), bool(after[task_id]["passed"])
        if not old and new:
            improved.append(task_id)
        elif old and not new:
            regressed.append(task_id)
        else:
            unchanged.append(task_id)
    delta = candidate["summary"]["pass_rate"] - baseline["summary"]["pass_rate"]
    return {
        "format": "origin-reasoning-benchmark-comparison",
        "version": 1,
        "evaluation_split": baseline["evaluation_split"],
        "task_set_sha256": baseline["task_set_sha256"],
        "baseline_checkpoint_sha256": baseline.get("checkpoint_sha256"),
        "candidate_checkpoint_sha256": candidate.get("checkpoint_sha256"),
        "baseline_pass_rate": baseline["summary"]["pass_rate"],
        "candidate_pass_rate": candidate["summary"]["pass_rate"],
        "pass_rate_delta": delta,
        "pass_rate_delta_percentage_points": delta * 100.0,
        "improved_tasks": improved,
        "regressed_tasks": regressed,
        "unchanged_tasks": unchanged,
        "regression_free": not regressed,
        "decision": (
            "improved_without_regressions" if delta > 0 and not regressed
            else "improved_with_regressions" if delta > 0
            else "regressed" if delta < 0
            else "no_net_change"
        ),
        "warning": "Evidence applies only to this frozen benchmark and exact-match scoring rule.",
    }


def write_reasoning_report(report: Mapping[str, Any], path: str | Path) -> Path:
    """Atomically write a JSON reasoning benchmark report."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination
