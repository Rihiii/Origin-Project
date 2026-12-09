"""Record an explicit human review decision for one Architect proposal."""
from __future__ import annotations

import argparse
import json

from src.origin.proposal_review import review_architect_proposal


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Proposal JSONL path (updated in place)")
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--decision", choices=("approve", "reject"), required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--rationale", required=True)
    args = parser.parse_args(argv)
    result = review_architect_proposal(
        args.input, args.task_id, decision=args.decision,
        reviewer=args.reviewer, rationale=args.rationale,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
