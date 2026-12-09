"""Generate and verify draft task proposals for Origin Architect."""
from __future__ import annotations

import argparse
import json

from src.origin.task_proposals import generate_architect_task_proposals


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/architect_tasks/generated_proposals.jsonl")
    parser.add_argument("--timeout", type=float, default=2.0)
    args = parser.parse_args(argv)
    report = generate_architect_task_proposals(args.output, timeout_seconds=args.timeout)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
