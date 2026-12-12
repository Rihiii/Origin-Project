"""Benchmark an Architect PyTorch checkpoint on a held-out polyglot task split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.origin.architect_benchmark import (
    run_architect_torch_checkpoint_benchmark,
    write_benchmark_report,
)
from src.origin.code_tasks import load_code_tasks
from src.origin.architect_capability_store import append_host_evaluated_capability_report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Architect PyTorch checkpoint")
    parser.add_argument("--tasks", required=True, help="Held-out JSONL split (validation or test)")
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=20.0, help="Per-project Docker execution timeout")
    parser.add_argument("--output", default="reports/architect_polyglot_benchmark.json")
    parser.add_argument(
        "--generated-solutions-output",
        default="reports/architect_polyglot_generated_solutions.json",
    )
    parser.add_argument(
        "--capability-history",
        help="Optional JSONL path for completed host-evaluated capability history",
    )
    parser.add_argument(
        "--evaluator-id",
        help="Required provenance label when --capability-history is enabled",
    )
    args = parser.parse_args(argv)

    if not 1 <= args.max_new_tokens <= 4096:
        parser.error("--max-new-tokens must be between 1 and 4096")
    if not 0 < args.timeout <= 30:
        parser.error("--timeout must be greater than 0 and at most 30 seconds")
    if args.capability_history and not args.evaluator_id:
        parser.error("--evaluator-id is required with --capability-history")
    if args.evaluator_id and not args.capability_history:
        parser.error("--evaluator-id requires --capability-history")

    tasks = load_code_tasks(args.tasks)
    if not tasks:
        parser.error("task split is empty")
    report = run_architect_torch_checkpoint_benchmark(
        tasks,
        args.checkpoint,
        evaluation_split=args.split,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        polyglot_timeout_seconds=args.timeout,
    )
    write_benchmark_report(report, args.output)

    generated_path = Path(args.generated_solutions_output)
    generated_path.parent.mkdir(parents=True, exist_ok=True)
    generated_path.write_text(
        json.dumps(report.get("generated_solutions", {}), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "evaluation_split": report["evaluation_split"],
        "task_set_sha256": report["task_set_sha256"],
        "checkpoint_sha256": report["checkpoint"]["sha256"],
        "summary": report["summary"],
        "by_language": report.get("breakdown", {}).get("language", {}),
        "generation": {
            "tasks_requested": report["generation"]["tasks_requested"],
            "tasks_with_source": report["generation"]["tasks_with_source"],
            "tasks_without_source": report["generation"]["tasks_without_source"],
        },
        "report_path": args.output,
        "generated_solutions_path": str(generated_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not report["summary"]["complete"]:
        return 2
    if args.capability_history:
        stored = append_host_evaluated_capability_report(
            args.capability_history, report, evaluator_id=args.evaluator_id,
        )
        print(json.dumps({"capability_history": args.capability_history, **stored}, ensure_ascii=False))
    return 0 if report["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
