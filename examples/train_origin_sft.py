"""Train ORIGIN with assistant-only loss using persisted dialogue splits."""
from __future__ import annotations

import argparse
import json

from src.origin.dialogue_sft import train_prepared_dialogues


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ORIGIN on prepared Japanese dialogue JSONL.")
    parser.add_argument("--split-dir", default="data/dialogues/processed")
    parser.add_argument("--checkpoint", default="checkpoints/origin-sft.json")
    parser.add_argument("--report", default="reports/dialogue_sft_run.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--context-size", type=int, default=128)
    parser.add_argument("--model-dimension", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--no-quality-gate", action="store_true")
    parser.add_argument("--resume-from", help="Resume from an existing ORIGIN checkpoint with the same tokenizer and model shape")
    parser.add_argument("--audit-log", default="reports/training_audit.jsonl", help="JSONL provenance log; use an empty value to disable")
    args = parser.parse_args()
    result = train_prepared_dialogues(
        args.split_dir,
        args.checkpoint,
        report_path=args.report,
        seed=args.seed,
        vocab_size=args.vocab_size,
        context_size=args.context_size,
        model_dimension=args.model_dimension,
        num_heads=args.heads,
        num_layers=args.layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        quality_gate=not args.no_quality_gate,
        resume_from=args.resume_from,
        audit_log_path=args.audit_log or None,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
