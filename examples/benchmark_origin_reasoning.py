"""Run ORIGIN's answer-keyed reasoning benchmark on a PyTorch checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.origin.reasoning_benchmark import (
    load_reasoning_tasks,
    run_reasoning_benchmark,
    write_reasoning_report,
)
from src.origin.torch_backend import iter_generate_torch_text, load_torch_checkpoint


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="ORIGIN PyTorch checkpoint")
    parser.add_argument("--tasks", default="data/reasoning_tasks/validation.jsonl")
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="reports/reasoning_benchmark.json")
    args = parser.parse_args(argv)

    if not 1 <= args.max_new_tokens <= 2048:
        parser.error("--max-new-tokens must be between 1 and 2048")
    tasks = load_reasoning_tasks(args.tasks)
    model, tokenizer = load_torch_checkpoint(args.checkpoint, device=args.device)

    def solve(task, task_index):
        prompt = (
            "You are ORIGIN, solving a held-out reasoning benchmark. "
            "Analyze the problem carefully, check constraints and arithmetic, "
            "then return only the final answer with no explanation.\n"
            f"Category: {task['category']}\n"
            f"Difficulty: {task['difficulty']}\n"
            f"Problem: {task['prompt']}\n"
            "Final answer:"
        )
        if len(tokenizer.encode(prompt)) > model.context_size:
            raise ValueError(
                f"prompt for {task['id']} exceeds checkpoint context size "
                f"({model.context_size}); shorten the task or use a larger-context checkpoint"
            )
        return "".join(iter_generate_torch_text(
            model, tokenizer, prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
            top_k=1,
            seed=args.seed + task_index,
        )).removeprefix(prompt).strip()

    task_positions = {task["id"]: index for index, task in enumerate(tasks)}
    report = run_reasoning_benchmark(
        tasks, lambda task: solve(task, task_positions[task["id"]]),
        evaluation_split=args.split,
        checkpoint_path=args.checkpoint,
    )
    write_reasoning_report(report, args.output)
    print(json.dumps({
        "summary": report["summary"],
        "evaluation_split": report["evaluation_split"],
        "task_set_sha256": report["task_set_sha256"],
        "checkpoint_sha256": report["checkpoint_sha256"],
        "breakdown": report["breakdown"],
        "report_path": args.output,
        "scoring": report["scoring"],
        "limitations": report["interpretation_limits"],
    }, ensure_ascii=False, indent=2))
    return 0 if report["summary"]["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
