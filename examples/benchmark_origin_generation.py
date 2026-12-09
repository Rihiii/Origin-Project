"""Run a reproducible multi-profile ORIGIN generation benchmark."""
from __future__ import annotations

import argparse
import json

from src.origin.generation_benchmark import benchmark_checkpoint_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ORIGIN generation settings")
    parser.add_argument("--checkpoint", required=True, help="ORIGIN JSON checkpoint")
    parser.add_argument("--dialogues", required=True, help="Held-out UTF-8 JSONL dialogue dataset")
    parser.add_argument("--output", default="reports/generation_benchmark.json")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = benchmark_checkpoint_file(
        args.checkpoint, args.dialogues, args.output,
        max_new_tokens=args.max_new_tokens, seed=args.seed,
    )
    print(json.dumps({
        "dialogues": report["dialogues"],
        "profiles": [
            {"name": item["profile"]["name"], "averages": item["averages"]}
            for item in report["profiles"]
        ],
        "report_path": report["report_path"],
        "limitations": report["limitations"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
