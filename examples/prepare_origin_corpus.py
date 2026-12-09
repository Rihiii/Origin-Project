"""Prepare deduplicated train/validation/test files from licensed local text sources."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.origin.corpus_ingestion import ingest_corpus


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare ORIGIN corpus splits from UTF-8 .txt/.jsonl files"
    )
    parser.add_argument("inputs", nargs="+", help="Input files or directories")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--min-characters", type=int, default=20)
    parser.add_argument("--max-characters", type=int, default=100000)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = ingest_corpus(
        args.inputs, args.output_dir,
        min_characters=args.min_characters,
        max_characters=args.max_characters,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        seed=args.seed,
    )
    print(json.dumps({
        "counts": report["counts"],
        "outputs": report["outputs"],
        "report_path": report["report_path"],
        "tokenizer_guidance": report["tokenizer_guidance"],
        "limitations": report["limitations"],
    }, ensure_ascii=False, indent=2))
    print("\nNext: python -m examples.audit_origin_corpus --split-dir "
          f"{Path(args.output_dir)}")


if __name__ == "__main__":
    main()
