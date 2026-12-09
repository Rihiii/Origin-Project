"""Compare two Origin Architect benchmark reports on identical tasks."""
from __future__ import annotations

import argparse
import json

from src.origin.architect_benchmark import (
    compare_architect_benchmarks,
    load_benchmark_report,
    write_benchmark_report,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", default="reports/architect_comparison.json")
    args = parser.parse_args(argv)
    report = compare_architect_benchmarks(
        load_benchmark_report(args.baseline),
        load_benchmark_report(args.candidate),
    )
    write_benchmark_report(report, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["candidate_better"] and report["regression_free"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
