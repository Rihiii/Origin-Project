"""Train Origin Architect from a fully reviewed source task JSONL."""
from __future__ import annotations

import argparse
import json

from src.origin.architect_training import train_architect_from_reviewed_tasks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, help="Source JSONL; every task must be human-reviewed")
    parser.add_argument("--work-dir", default="data/architect_training")
    parser.add_argument("--checkpoint", default="checkpoints/origin-architect.pt")
    parser.add_argument("--report", default="reports/architect-training-pipeline.json")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--context-size", type=int, default=256)
    parser.add_argument("--model-dimension", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--resume-from", help="Resume a compatible Architect checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args(argv)

    report = train_architect_from_reviewed_tasks(
        args.tasks,
        args.work_dir,
        args.checkpoint,
        report_path=args.report,
        device=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        context_size=args.context_size,
        model_dimension=args.model_dimension,
        num_heads=args.heads,
        num_layers=args.layers,
        vocab_size=args.vocab_size,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        precision=args.precision,
        resume_from=args.resume_from,
        training_seed=args.seed,
        split_seed=args.seed,
        benchmark_max_new_tokens=args.max_new_tokens,
    )
    print(json.dumps({
        "checkpoint": report["checkpoint"],
        "training_accepted": report["training"]["accepted"],
        "validation_benchmark": report["validation_benchmark"]["summary"],
        "warnings": report["warnings"],
        "report": args.report,
    }, ensure_ascii=False, indent=2))
    return 0 if report["training"]["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
