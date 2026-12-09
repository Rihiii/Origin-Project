"""Prepare leakage-audited ORIGIN dialogue splits from UTF-8 JSONL."""
from __future__ import annotations

import argparse
import json

from src.origin.prepared_dialogues import prepare_dialogue_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare conversation-level ORIGIN SFT splits.")
    parser.add_argument("input", help="Input JSONL with {messages:[{role,content},...]}")
    parser.add_argument("--output-dir", default="data/dialogues/processed")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = prepare_dialogue_splits(
        args.input,
        args.output_dir,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
