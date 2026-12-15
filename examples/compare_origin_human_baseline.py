"""Compare a reviewed ORIGIN report against a reviewed human-control report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.origin.conversation_benchmark import compare_reviewed_human_baseline


def read_json(path: str | Path) -> dict:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read report: {source}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"report must contain a JSON object: {source}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare ORIGIN and human answers rated on identical conversations."
    )
    parser.add_argument("--origin-report", required=True)
    parser.add_argument("--human-report", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    comparison = compare_reviewed_human_baseline(
        read_json(args.origin_report),
        read_json(args.human_report),
    )
    rendered = json.dumps(comparison, ensure_ascii=False, indent=2)
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(rendered + "\n", encoding="utf-8")
        temporary.replace(destination)
    print(rendered)


if __name__ == "__main__":
    main()
