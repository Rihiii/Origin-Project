"""Evaluate a saved ORIGIN checkpoint on a separate held-out dialogue JSONL file."""
from __future__ import annotations

import argparse
import json

from src.origin.evaluation import evaluate_checkpoint_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an ORIGIN checkpoint")
    parser.add_argument("--checkpoint", required=True, help="trained ORIGIN checkpoint JSON")
    parser.add_argument("--dialogues", required=True, help="held-out dialogue JSONL (not training data)")
    parser.add_argument("--output", default="reports/origin_evaluation.json")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = evaluate_checkpoint_file(
        args.checkpoint,
        args.dialogues,
        args.output,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(json.dumps({
        "dialogues": report["dialogues"],
        "teacher_forced_token_metrics": report["teacher_forced_token_metrics"],
        "mean_character_ngram_f1": report["generation_diagnostics"]["mean_character_ngram_f1"],
        "report_path": report["report_path"],
        "warning": report["generation_diagnostics"]["warning"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
