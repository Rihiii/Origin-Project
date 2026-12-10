"""Run a controlled baseline-vs-candidate reasoning experiment.

Both checkpoints receive the exact same frozen validation tasks. The script
writes individual reports, a task-level comparison, and a conservative
promotion-gate decision. It never deploys or overwrites a checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.origin.reasoning_benchmark import (
    compare_reasoning_benchmarks,
    load_reasoning_tasks,
    run_reasoning_benchmark,
    write_reasoning_report,
)
from src.origin.reasoning_promotion import evaluate_reasoning_checkpoint_promotion
from src.origin.torch_backend import iter_generate_torch_text, load_torch_checkpoint


def _checkpoint_solver(checkpoint_path: str, tasks, *, device: str, max_new_tokens: int, seed: int):
    model, tokenizer = load_torch_checkpoint(checkpoint_path, device=device)
    positions = {task["id"]: index for index, task in enumerate(tasks)}

    def solve(task):
        prompt = (
            "You are ORIGIN, solving a held-out reasoning benchmark. "
            "Analyze the problem carefully, check constraints and arithmetic, "
            "then return only the final answer with no explanation.\\n"
            f"Category: {task['category']}\\n"
            f"Difficulty: {task['difficulty']}\\n"
            f"Problem: {task['prompt']}\\n"
            "Final answer:"
        )
        prompt_tokens = tokenizer.encode(prompt)
        if len(prompt_tokens) > model.context_size:
            raise ValueError(
                f"prompt for {task['id']} exceeds checkpoint context size "
                f"({model.context_size})"
            )
        generated = "".join(iter_generate_torch_text(
            model, tokenizer, prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=1,
            seed=seed + positions[task["id"]],
        ))
        answer = generated.removeprefix(prompt).strip()
        if not answer:
            raise ValueError(f"checkpoint returned an empty answer for {task['id']}")
        return answer

    return solve


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="Baseline PyTorch checkpoint")
    parser.add_argument("--candidate", required=True, help="Candidate PyTorch checkpoint")
    parser.add_argument("--tasks", default="data/reasoning_tasks/validation.jsonl")
    parser.add_argument("--split", choices=("validation",), default="validation")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--minimum-improvement", type=float, default=0.01)
    parser.add_argument("--maximum-regressions", type=int, default=0)
    parser.add_argument("--minimum-tasks", type=int, default=20)
    parser.add_argument("--output-dir", default="reports/reasoning-experiment")
    args = parser.parse_args(argv)

    if not 1 <= args.max_new_tokens <= 2048:
        parser.error("--max-new-tokens must be between 1 and 2048")
    if args.baseline == args.candidate:
        parser.error("--baseline and --candidate must be different checkpoint paths")
    tasks = load_reasoning_tasks(args.tasks)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    baseline_solver = _checkpoint_solver(
        args.baseline, tasks, device=args.device,
        max_new_tokens=args.max_new_tokens, seed=args.seed,
    )
    baseline = run_reasoning_benchmark(
        tasks, baseline_solver, evaluation_split="validation",
        checkpoint_path=args.baseline,
    )
    write_reasoning_report(baseline, output / "baseline.json")

    candidate_solver = _checkpoint_solver(
        args.candidate, tasks, device=args.device,
        max_new_tokens=args.max_new_tokens, seed=args.seed,
    )
    candidate = run_reasoning_benchmark(
        tasks, candidate_solver, evaluation_split="validation",
        checkpoint_path=args.candidate,
    )
    write_reasoning_report(candidate, output / "candidate.json")

    comparison = compare_reasoning_benchmarks(baseline, candidate)
    promotion = evaluate_reasoning_checkpoint_promotion(
        baseline, candidate,
        minimum_improvement=args.minimum_improvement,
        maximum_regressions=args.maximum_regressions,
        minimum_tasks=args.minimum_tasks,
    )
    combined = {
        "format": "origin-reasoning-controlled-experiment",
        "version": 1,
        "baseline_report": "baseline.json",
        "candidate_report": "candidate.json",
        "comparison": comparison,
        "promotion_gate": promotion,
        "generation": {
            "device": args.device,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
            "temperature": 0.0,
            "top_k": 1,
        },
        "limitations": [
            "Both runs use the same frozen validation tasks and deterministic decoding settings.",
            "Exact-match scores are limited to the task set and do not prove general reasoning ability.",
            "A validation promotion decision is only eligibility; final untouched test evaluation is still required.",
            "The benchmark does not inspect or score private chain-of-thought.",
        ],
    }
    write_reasoning_report(combined, output / "experiment.json")
    print(json.dumps({
        "baseline_pass_rate": comparison["baseline_pass_rate"],
        "candidate_pass_rate": comparison["candidate_pass_rate"],
        "delta_percentage_points": comparison["pass_rate_delta_percentage_points"],
        "improved_tasks": comparison["improved_tasks"],
        "regressed_tasks": comparison["regressed_tasks"],
        "promotion_decision": promotion["decision"],
        "promotion_reasons": promotion["reasons"],
        "output_dir": str(output),
    }, ensure_ascii=False, indent=2))
    return 0 if baseline["summary"]["complete"] and candidate["summary"]["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
