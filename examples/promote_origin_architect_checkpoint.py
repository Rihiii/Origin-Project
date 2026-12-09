"""Promote an Architect checkpoint only after regression-free validation gains."""
from __future__ import annotations

import argparse
import json

from src.origin.architect_benchmark import (
    load_benchmark_report,
    promote_architect_checkpoint,
    write_benchmark_report,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-checkpoint", required=True)
    parser.add_argument("--candidate-checkpoint", required=True)
    parser.add_argument("--baseline-report", required=True)
    parser.add_argument("--candidate-report", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--report", default="reports/architect-promotion.json")
    args = parser.parse_args(argv)
    result = promote_architect_checkpoint(
        args.baseline_checkpoint,
        args.candidate_checkpoint,
        load_benchmark_report(args.baseline_report),
        load_benchmark_report(args.candidate_report),
        args.destination,
    )
    write_benchmark_report(result, args.report)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
