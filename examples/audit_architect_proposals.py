"""Audit structure and test density of ORIGIN Architect proposals."""
from __future__ import annotations

import argparse
import json

from src.origin.proposal_review import audit_architect_proposals


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Proposal JSONL path")
    parser.add_argument("--output", default="-", help="Report JSON path, or - for stdout")
    args = parser.parse_args(argv)
    report = audit_architect_proposals(args.input)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output == "-":
        print(rendered)
    else:
        from pathlib import Path
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["summary"]["all_static_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
