"""Audit an ORIGIN JSONL dialogue dataset before training."""
from __future__ import annotations

import argparse
import json

from src.origin.dialogue_audit import audit_dialogue_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ORIGIN dialogue data")
    parser.add_argument("--input", required=True, help="UTF-8 JSONL dialogue dataset")
    parser.add_argument("--output", default="reports/dialogue_audit.json")
    args = parser.parse_args()
    report = audit_dialogue_file(args.input, args.output)
    print(json.dumps({
        "summary": report["summary"],
        "duplicate_count": len(report["duplicates"]),
        "warning_count": len(report["warnings"]),
        "report_path": report["report_path"],
        "limitations": report["limitations"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
