"""Evaluate Architect code solutions in isolated Docker containers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.origin.code_tasks import load_code_tasks
from src.origin.sandbox_runner import evaluate_python_solution_sandboxed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, help="Trusted task-definition JSONL")
    parser.add_argument("--solutions", required=True, help="JSON object mapping task IDs to source")
    parser.add_argument("--output", default="-", help="Report JSON path, or - for stdout")
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args(argv)

    tasks = load_code_tasks(args.tasks)
    solutions = json.loads(Path(args.solutions).read_text(encoding="utf-8"))
    if not isinstance(solutions, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in solutions.items()
    ):
        parser.error("solutions must be a JSON object mapping task IDs to source strings")

    results = []
    for task in tasks:
        solution = solutions.get(task["id"])
        if solution is None:
            result = {
                "passed": False, "status": "missing_solution",
                "return_code": None, "duration_seconds": 0.0,
                "stdout": "", "stderr": "No solution supplied.",
            }
        else:
            result = evaluate_python_solution_sandboxed(
                solution, task["tests"], timeout_seconds=args.timeout
            )
        results.append({"id": task["id"], **result})

    passed = sum(bool(item["passed"]) for item in results)
    report = {
        "format": "origin-sandboxed-code-evaluation",
        "version": 1,
        "scope": "python_unit_tests_in_docker",
        "summary": {
            "tasks": len(results), "passed": passed,
            "failed": len(results) - passed,
            "pass_rate": passed / len(results) if results else 0.0,
        },
        "results": results,
        "security_note": (
            "Docker isolation is defense in depth, not a formal VM boundary. "
            "The Docker daemon, host kernel, and image remain trusted components."
        ),
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output == "-":
        print(rendered)
    else:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
