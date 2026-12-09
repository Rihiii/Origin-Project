"""Prepare and audit Origin Architect train/validation/test task splits."""
from __future__ import annotations

import argparse
import json

from src.origin.code_dataset import (
    audit_code_task_splits,
    export_architect_dialogue_splits,
    prepare_code_task_splits,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="create deterministic task-level splits")
    prepare.add_argument("--input", required=True, help="source JSONL task file")
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument("--train-ratio", type=float, default=0.8)
    prepare.add_argument("--validation-ratio", type=float, default=0.1)
    prepare.add_argument("--seed", type=int, default=42)
    audit = subparsers.add_parser("audit", help="audit an existing split directory")
    audit.add_argument("--split-dir", required=True)
    export = subparsers.add_parser("export-sft", help="export reviewed splits to dialogue SFT JSONL")
    export.add_argument("--split-dir", required=True)
    export.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    if args.command == "prepare":
        report = prepare_code_task_splits(
            args.input,
            args.output_dir,
            train_ratio=args.train_ratio,
            validation_ratio=args.validation_ratio,
            seed=args.seed,
        )
    elif args.command == "audit":
        report = audit_code_task_splits(args.split_dir)
    else:
        report = export_architect_dialogue_splits(args.split_dir, args.output_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.command == "export-sft":
        return 0 if report["training_safety"]["approved"] else 1
    return 0 if not report["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
