"""Reproducible, sandboxed benchmark runs for Origin Architect."""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .code_tasks import validate_code_tasks
from .sandbox_runner import evaluate_python_solution_sandboxed


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_hash(path: str | Path | None) -> str | None:
    if path is None:
        return None
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_architect_benchmark(
    tasks,
    solutions: Mapping[str, str],
    *,
    evaluation_split: str,
    checkpoint_path: str | Path | None = None,
    timeout_seconds: float = 5.0,
    evaluator=evaluate_python_solution_sandboxed,
) -> dict[str, Any]:
    """Evaluate one solution set in Docker and produce a traceable report.

    The caller must supply tasks from a held-out validation or test file.
    The final test split should be run only after model selection is complete.
    """
    if evaluation_split not in {"validation", "test"}:
        raise ValueError("evaluation_split must be 'validation' or 'test'")
    if (not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool)
            or not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 30):
        raise ValueError("timeout_seconds must be finite and between 0 and 30")
    if not isinstance(solutions, Mapping) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in solutions.items()
    ):
        raise TypeError("solutions must map task IDs to source strings")

    records = validate_code_tasks(tasks)
    if any(task["language"] != "python" or task["category"] == "multi_file" for task in records):
        raise ValueError("run_architect_benchmark is single-file Python-only; use run_architect_torch_checkpoint_benchmark for multilingual or multi-file evaluation")
    task_manifest = [
        {
            "id": task["id"],
            "language": task["language"],
            "category": task["category"],
            "difficulty": task["difficulty"],
            "task_type": task["task_type"],
            "prompt": task["prompt"],
            "starter_code": task["starter_code"],
            "tests": task["tests"],
        }
        for task in records
    ]
    task_ids = {task["id"] for task in records}
    unknown_solutions = set(solutions) - task_ids
    if unknown_solutions:
        raise ValueError("solutions contain unknown task IDs: " + ", ".join(sorted(unknown_solutions)))
    task_set_hash = _canonical_hash(task_manifest)
    checkpoint_hash = _file_hash(checkpoint_path)
    results = []
    for task in records:
        source = solutions.get(task["id"])
        if source is None:
            result = {
                "passed": False,
                "status": "missing_solution",
                "return_code": None,
                "duration_seconds": 0.0,
                "stdout": "",
                "stderr": "No solution supplied for this task.",
            }
        else:
            result = evaluator(
                source, task["tests"], timeout_seconds=timeout_seconds
            )
        results.append({
            "id": task["id"],
            "category": task["category"],
            "difficulty": task["difficulty"],
            "task_type": task["task_type"],
            "solution_sha256": (
                hashlib.sha256(source.encode("utf-8")).hexdigest()
                if source is not None else None
            ),
            **result,
        })

    sandbox_unavailable = any(
        item["status"] == "sandbox_unavailable" for item in results
    )
    passed = sum(bool(item["passed"]) for item in results)
    grouped: dict[str, dict[str, dict[str, Any]]] = {
        "category": {}, "difficulty": {}, "task_type": {}
    }
    for item in results:
        for dimension in grouped:
            key = item[dimension]
            bucket = grouped[dimension].setdefault(
                key, {"tasks": 0, "passed": 0, "failed": 0}
            )
            bucket["tasks"] += 1
            bucket["passed"] += int(bool(item["passed"]))
            bucket["failed"] += int(not item["passed"])
    for dimension in grouped.values():
        for bucket in dimension.values():
            bucket["pass_rate"] = bucket["passed"] / bucket["tasks"]

    return {
        "format": "origin-architect-benchmark",
        "version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_split": evaluation_split,
        "task_set_sha256": task_set_hash,
        "checkpoint": {
            "path": str(checkpoint_path) if checkpoint_path is not None else None,
            "sha256": checkpoint_hash,
        },
        "solution_set_sha256": _canonical_hash({
            key: hashlib.sha256(value.encode("utf-8")).hexdigest()
            for key, value in sorted(solutions.items())
        }),
        "sandbox": {
            "runtime": "docker",
            "available": not sandbox_unavailable,
            "timeout_seconds": timeout_seconds,
        },
        "summary": {
            "tasks": len(results),
            "passed": passed,
            "failed": len(results) - passed,
            "pass_rate": passed / len(results) if results else 0.0,
            "complete": not sandbox_unavailable and all(
                item["status"] != "missing_solution" for item in results
            ),
        },
        "breakdown": grouped,
        "results": results,
        "interpretation_limits": [
            "Scores measure only the supplied tests, not general programming ability.",
            "A task-set hash is required to compare runs fairly.",
            "The validation split is for development; reserve the final test split for a frozen candidate.",
            "Docker is defense in depth, not a formal VM security boundary.",
            "A checkpoint hash identifies weights but does not prove the submitted solutions came from that checkpoint.",
        ],
    }


def compare_architect_benchmarks(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare two complete runs on exactly the same held-out task manifest."""
    for label, report in (("baseline", baseline), ("candidate", candidate)):
        if report.get("format") != "origin-architect-benchmark":
            raise ValueError(f"{label} is not an ORIGIN Architect benchmark report")
        if not report.get("summary", {}).get("complete"):
            raise ValueError(f"{label} benchmark is incomplete")
    if baseline.get("task_set_sha256") != candidate.get("task_set_sha256"):
        raise ValueError("benchmark task sets differ; comparison would be invalid")
    if baseline.get("evaluation_split") != candidate.get("evaluation_split"):
        raise ValueError("evaluation splits differ; comparison would be invalid")

    before = {item["id"]: item for item in baseline.get("results", [])}
    after = {item["id"]: item for item in candidate.get("results", [])}
    if set(before) != set(after):
        raise ValueError("benchmark task IDs differ")
    improved, regressed, unchanged = [], [], []
    for task_id in sorted(before):
        old_passed = bool(before[task_id]["passed"])
        new_passed = bool(after[task_id]["passed"])
        if not old_passed and new_passed:
            improved.append(task_id)
        elif old_passed and not new_passed:
            regressed.append(task_id)
        else:
            unchanged.append(task_id)
    baseline_rate = baseline["summary"]["pass_rate"]
    candidate_rate = candidate["summary"]["pass_rate"]
    delta = candidate_rate - baseline_rate
    return {
        "format": "origin-architect-benchmark-comparison",
        "version": 1,
        "evaluation_split": baseline["evaluation_split"],
        "task_set_sha256": baseline["task_set_sha256"],
        "baseline_checkpoint_sha256": baseline.get("checkpoint", {}).get("sha256"),
        "candidate_checkpoint_sha256": candidate.get("checkpoint", {}).get("sha256"),
        "baseline_pass_rate": baseline_rate,
        "candidate_pass_rate": candidate_rate,
        "pass_rate_delta": delta,
        "pass_rate_delta_percentage_points": delta * 100.0,
        "improved_tasks": improved,
        "regressed_tasks": regressed,
        "unchanged_tasks": unchanged,
        "regression_free": not regressed,
        "candidate_better": delta > 0,
        "decision": (
            "improved_without_regressions" if delta > 0 and not regressed
            else "improved_with_regressions" if delta > 0
            else "regressed" if delta < 0
            else "no_net_change"
        ),
        "warning": "A benchmark comparison is evidence only for this task set and its supplied tests.",
    }


def write_benchmark_report(report: Mapping[str, Any], path: str | Path) -> Path:
    """Atomically write a JSON benchmark or comparison report."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination


def load_benchmark_report(path: str | Path) -> dict[str, Any]:
    """Load a benchmark report and check its top-level format."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("format") not in {
        "origin-architect-benchmark",
        "origin-architect-benchmark-comparison",
    }:
        raise ValueError("not an ORIGIN Architect benchmark report")
    return report


def extract_python_code(response: str) -> str:
    """Extract the largest fenced source block for any supported language."""
    import re

    if not isinstance(response, str):
        raise TypeError("model response must be text")
    blocks = re.findall(
        r"```(?:[A-Za-z0-9_+#.-]+)?[ \t]*\n(.*?)\n```",
        response,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if blocks:
        return max(blocks, key=len).strip()
    return response.strip()


def build_architect_task_prompt(task: Mapping[str, Any]) -> str:
    """Build a language-aware coding prompt for the four supported languages."""
    required = ("id", "language", "category", "difficulty", "task_type", "prompt", "starter_code")
    missing = [key for key in required if key not in task]
    if missing:
        raise ValueError("Architect task is missing fields: " + ", ".join(missing))
    language = str(task["language"]).strip().lower()
    language_specs = {
        "python": ("Python", "python", "complete Python source file"),
        "java": ("Java", "java", "complete Java source files with required public classes"),
        "csharp": ("C#", "csharp", "complete C# source files with required namespaces and types"),
        "cpp": ("C++", "cpp", "complete C++ source files with required headers and definitions"),
    }
    if language not in language_specs:
        raise ValueError(f"unsupported Architect generation language: {language}")
    display, fence, output_kind = language_specs[language]
    starter = task["starter_code"]
    if not isinstance(starter, str):
        raise TypeError("starter_code must be text")
    if task["category"] == "multi_file":
        output_instruction = (
            "Return only a JSON object mapping safe relative source file paths to complete "
            "source strings. Include every required project file, imports, and definitions. "
            "Do not include tests; the evaluator injects a separate test harness. "
            "Do not use absolute paths, parent traversal, markdown fences, or explanations."
        )
    else:
        output_instruction = (
            f"Return the {output_kind}. Include every required import and preserve public "
            "interfaces unless requirements explicitly change them."
        )
    return (
        f"Task ID: {task['id']}\n"
        f"Language: {display}\n"
        f"Category: {task['category']}\n"
        f"Difficulty: {task['difficulty']}\n"
        f"Task type: {task['task_type']}\n\n"
        "Requirements:\n"
        f"{task['prompt']}\n\n"
        "Starter code (complete or correct this code while preserving required public interfaces):\n"
        f"\x60\x60\x60{fence}\n"
        f"{starter}\n"
        "\x60\x60\x60\n\n"
        f"{output_instruction} Do not claim that tests were executed. "
        "Handle specified edge cases."
    )



def generate_architect_solutions(
    tasks,
    generator,
    *,
    max_new_tokens: int = 256,
    seed: int = 42,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Generate one code answer per task through an injected ORIGIN generator."""
    from .dialogue_data import format_dialogue_prompt

    if not callable(generator):
        raise TypeError("generator must be callable")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 1 <= max_new_tokens <= 4096:
        raise ValueError("max_new_tokens must be an integer between 1 and 4096")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")

    records = validate_code_tasks(tasks)
    solutions: dict[str, str] = {}
    generation_rows = []
    system_prompt = (
        "You are Origin Architect, a programming specialist for Python, Java, C#, and C++. "
        "Follow the task language, category, difficulty, task type, and requirements exactly. "
        "Treat starter code as the starting project, not as optional context. "
        "Preserve public interfaces unless the requirements explicitly change them. "
        "For single-file tasks, return the complete source file in the requested language. "
        "For multi-file tasks, return only the JSON path-to-source mapping requested by the user prompt. "
        "Never output evaluator tests, claim tests were run, or substitute another programming language."
    )
    for index, task in enumerate(records):
        user_prompt = build_architect_task_prompt(task)
        prompt = format_dialogue_prompt(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            include_final_assistant_prefix=True,
        )
        response = generator(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=1,
            seed=seed + index,
        )
        if not isinstance(response, str):
            raise TypeError(f"generator returned non-text output for task {task['id']}")
        source = extract_python_code(response)
        status = "generated" if source else "empty_generation"
        if source:
            solutions[task["id"]] = source
        generation_rows.append({
            "id": task["id"],
            "status": status,
            "response_characters": len(response),
            "source_characters": len(source),
            "source_sha256": (
                hashlib.sha256(source.encode("utf-8")).hexdigest() if source else None
            ),
        })
    return solutions, {
        "method": "injected_origin_generator",
        "temperature": 0.0,
        "top_k": 1,
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "tasks_requested": len(records),
        "tasks_with_source": len(solutions),
        "tasks_without_source": len(records) - len(solutions),
        "results": generation_rows,
    }


def _architect_project_files(task: Mapping[str, Any], generated: str) -> dict[str, str]:
    """Convert a generated answer into validated project files plus injected tests."""
    import json
    import re

    language = task["language"]
    test_paths = {
        "python": "__origin_tests__/test_project.py",
        "java": "__origin_tests__/OriginTests.java",
        "csharp": "__origin_tests__/OriginTests.cs",
        "cpp": "__origin_tests__/origin_tests.cpp",
    }
    if task["category"] == "multi_file":
        try:
            files = json.loads(generated)
        except json.JSONDecodeError as error:
            raise ValueError(f"multi-file task {task['id']} must return a JSON path-to-source object") from error
        if not isinstance(files, dict) or not files:
            raise ValueError(f"multi-file task {task['id']} returned an empty or invalid project object")
        if not all(isinstance(path, str) and isinstance(source, str) for path, source in files.items()):
            raise ValueError(f"multi-file task {task['id']} must map string paths to string source")
        project = dict(files)
    else:
        if language == "python":
            source_path = "solution.py"
        elif language == "java":
            class_match = re.search(r"\bpublic\s+(?:final\s+)?class\s+([A-Za-z_$][\w$]*)", generated)
            if class_match is None:
                class_match = re.search(r"\bclass\s+([A-Za-z_$][\w$]*)", generated)
            if class_match is None:
                raise ValueError(f"generated Java source for task {task['id']} has no class declaration")
            package_match = re.search(r"^\s*package\s+([A-Za-z0-9_.]+)\s*;", generated, re.MULTILINE)
            package_path = package_match.group(1).replace(".", "/") + "/" if package_match else ""
            source_path = package_path + class_match.group(1) + ".java"
        elif language == "csharp":
            source_path = "Solution.cs"
        elif language == "cpp":
            source_path = "solution.cpp"
        else:
            raise ValueError(f"unsupported Architect language: {language}")
        project = {source_path: generated}
    if test_paths[language] in project:
        raise ValueError("generated project must not replace the evaluator-owned test harness")
    project[test_paths[language]] = task["tests"]
    return project


def run_architect_torch_checkpoint_benchmark(
    tasks,
    checkpoint_path: str | Path,
    *,
    evaluation_split: str,
    device: str = "cpu",
    max_new_tokens: int = 256,
    seed: int = 42,
    timeout_seconds: float = 5.0,
    evaluator=evaluate_python_solution_sandboxed,
    polyglot_evaluator=None,
    polyglot_timeout_seconds: float = 20.0,
) -> dict[str, Any]:
    """Generate and evaluate code from a checkpoint in Python/Java/C#/C++."""
    from .torch_backend import iter_generate_torch_text, load_torch_checkpoint

    records = validate_code_tasks(tasks)
    model, tokenizer = load_torch_checkpoint(checkpoint_path, device=device)

    def generator(prompt, **settings):
        return "".join(iter_generate_torch_text(
            model,
            tokenizer,
            prompt,
            max_new_tokens=settings["max_new_tokens"],
            temperature=settings["temperature"],
            top_k=settings["top_k"],
            seed=settings["seed"],
        ))

    solutions, generation = generate_architect_solutions(
        records, generator, max_new_tokens=max_new_tokens, seed=seed
    )
    if all(task["language"] == "python" and task["category"] != "multi_file" for task in records):
        report = run_architect_benchmark(
            records,
            solutions,
            evaluation_split=evaluation_split,
            checkpoint_path=checkpoint_path,
            timeout_seconds=timeout_seconds,
            evaluator=evaluator,
        )
    else:
        if evaluation_split not in {"validation", "test"}:
            raise ValueError("evaluation_split must be 'validation' or 'test'")
        from .polyglot_runner import evaluate_polyglot_tasks, evaluate_polyglot_project_sandboxed

        projects = {
            task["id"]: _architect_project_files(task, solutions[task["id"]])
            for task in records if task["id"] in solutions
        }
        report = evaluate_polyglot_tasks(
            records,
            projects,
            timeout_seconds=max(0.1, min(float(polyglot_timeout_seconds), 30.0)),
            evaluator=polyglot_evaluator or evaluate_polyglot_project_sandboxed,
        )
        manifest = [
            {
                "id": task["id"], "language": task["language"],
                "category": task["category"], "difficulty": task["difficulty"],
                "task_type": task["task_type"], "prompt": task["prompt"],
                "starter_code": task["starter_code"], "tests": task["tests"],
            }
            for task in records
        ]
        report["evaluation_split"] = evaluation_split
        report["task_set_sha256"] = _canonical_hash(manifest)
        report["checkpoint"] = {
            "path": str(checkpoint_path),
            "sha256": _file_hash(checkpoint_path),
        }
        report["generated_solutions"] = solutions
    report["generation"] = generation | {
        "backend": "origin_pytorch",
        "device": device,
        "checkpoint_sha256": report["checkpoint"]["sha256"],
    }
    report["generated_solutions"] = solutions
    report["summary"]["complete"] = (
        report["summary"]["complete"]
        and generation["tasks_without_source"] == 0
    )
    return report


def promote_architect_checkpoint(
    baseline_checkpoint: str | Path,
    candidate_checkpoint: str | Path,
    baseline_report: Mapping[str, Any],
    candidate_report: Mapping[str, Any],
    destination: str | Path,
) -> dict[str, Any]:
    """Promote a candidate only after a regression-free validation benchmark gain.

    The final test split is deliberately forbidden here. It must remain reserved
    for a frozen candidate's final report, not repeated model-selection decisions.
    """
    if baseline_report.get("evaluation_split") != "validation" or candidate_report.get("evaluation_split") != "validation":
        raise ValueError("checkpoint promotion requires validation-split reports; test is final-only")
    baseline_hash = _file_hash(baseline_checkpoint)
    candidate_hash = _file_hash(candidate_checkpoint)
    if baseline_report.get("checkpoint", {}).get("sha256") != baseline_hash:
        raise ValueError("baseline report checkpoint hash does not match the supplied checkpoint")
    if candidate_report.get("checkpoint", {}).get("sha256") != candidate_hash:
        raise ValueError("candidate report checkpoint hash does not match the supplied checkpoint")
    comparison = compare_architect_benchmarks(baseline_report, candidate_report)
    if not comparison["candidate_better"] or not comparison["regression_free"]:
        raise ValueError(
            "candidate promotion blocked: it must improve validation pass rate "
            "without regressing any benchmark task"
        )

    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".candidate.tmp")
    try:
        import shutil
        shutil.copy2(candidate_checkpoint, temporary)
        copied_hash = _file_hash(temporary)
        if copied_hash != candidate_hash:
            raise IOError("copied candidate checkpoint hash mismatch")
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()

    return {
        "format": "origin-architect-checkpoint-promotion",
        "version": 1,
        "promoted": True,
        "destination": str(target),
        "checkpoint_sha256": candidate_hash,
        "baseline_checkpoint_sha256": baseline_hash,
        "validation_task_set_sha256": comparison["task_set_sha256"],
        "baseline_pass_rate": comparison["baseline_pass_rate"],
        "candidate_pass_rate": comparison["candidate_pass_rate"],
        "pass_rate_delta_percentage_points": comparison["pass_rate_delta_percentage_points"],
        "improved_tasks": comparison["improved_tasks"],
        "regressed_tasks": comparison["regressed_tasks"],
        "final_test_used_for_promotion": False,
        "note": "This gate only promotes on the supplied validation benchmark; final held-out testing remains required.",
    }
