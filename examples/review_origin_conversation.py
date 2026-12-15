"""Refresh a completed ORIGIN conversation benchmark after human review."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.origin.conversation_benchmark import update_human_review_summary


def update_review_file(report_path: str | Path) -> dict:
    path = Path(report_path)
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read benchmark report: {path}") from error
    updated = update_human_review_summary(report)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(updated, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recalculate the human-only quality score after manual benchmark review."
    )
    parser.add_argument("--report", required=True, help="Reviewed benchmark JSON to update in place.")
    args = parser.parse_args()
    updated = update_review_file(args.report)
    print(json.dumps(updated["human_review_summary"], ensure_ascii=False, indent=2))
    print(f"Updated review report: {args.report}")


if __name__ == "__main__":
    main()
