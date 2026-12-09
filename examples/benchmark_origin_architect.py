"""Run a reproducible, Docker-isolated Origin Architect benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.origin.architect_benchmark import (
    run_architect_benchmark,
    run_architect_torch_checkpoint_benchmark,
    write_benchmark_report,
)
from src.origin.code_tasks import load_code_tasks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, help="Held-out task JSONL")
    parser.add_argument("--solutions", help="JSON object mapping task IDs to source code")
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--checkpoint", help="Optional ORIGIN PyTorch checkpoint")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:0 for checkpoint generation")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--generated-solutions-output", default="reports/architect-generated-solutions.json")
    parser.add_argument("--output", default="reports/architect_benchmark.json")
    args = parser.parse_args()

    if not args.solutions and not args.checkpoint:
        parser.error("provide --solutions or --checkpoint to generate directly from ORIGIN")
    tasks = load_code_tasks(args.tasks)
    if args.solutions:
        solutions = json.loads(Path(args.solutions).read_text(encoding="utf-8"))
        if not isinstance(solutions, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in solutions.items()
        ):
            parser.error("solutions must be a JSON object mapping task IDs to source strings")
        report = run_architect_benchmark(
            tasks, solutions,
            evaluation_split=args.split,
            checkpoint_path=args.checkpoint,
            timeout_seconds=args.timeout,
        )
    else:
        report = run_architect_torch_checkpoint_benchmark(
            tasks, args.checkpoint,
            evaluation_split=args.split,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
            timeout_seconds=args.timeout,
        )
        generated = report.get("generated_solutions", {})
        destination = Path(args.generated_solutions_output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(generated, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    write_benchmark_report(report, args.output)
    summary = report["summary"] | {
        "evaluation_split": report["evaluation_split"],
        "task_set_sha256": report["task_set_sha256"],
        "checkpoint_sha256": report["checkpoint"]["sha256"],
        "report_path": args.output,
        "sandbox_available": report["sandbox"]["available"],
    }
    if "generation" in report:
        summary["generation"] = {
            "tasks_with_source": report["generation"]["tasks_with_source"],
            "tasks_without_source": report["generation"]["tasks_without_source"],
            "backend": report["generation"]["backend"],
            "device": report["generation"]["device"],
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not report["sandbox"]["available"]:
        return 2
    return 0 if report["summary"]["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
