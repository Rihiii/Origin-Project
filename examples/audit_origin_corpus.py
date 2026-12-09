"""Audit train/validation/test JSONL files produced by ORIGIN corpus ingestion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.origin.corpus_audit import audit_corpus_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ORIGIN corpus splits before training")
    parser.add_argument("--split-dir", default="data/processed")
    parser.add_argument("--report", default="reports/corpus_audit.json")
    args = parser.parse_args()

    report = audit_corpus_splits(args.split_dir)
    destination = Path(args.report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "ready_for_training_review": report["ready_for_training_review"],
        "splits": {
            name: {
                "documents": details["documents"],
                "characters": details["characters"],
                "script_counts": details["script_counts"],
            }
            for name, details in report["splits"].items()
        },
        "cross_split_exact_duplicates": report["cross_split_exact_duplicates"],
        "errors": report["errors"],
        "report": str(destination),
    }, ensure_ascii=False, indent=2))
    if not report["ready_for_training_review"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
