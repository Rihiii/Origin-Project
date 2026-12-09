"""Benchmark streaming byte-BPE training on a UTF-8 text file.

Each non-empty line is treated as one training text.
Run: python -m examples.benchmark_byte_bpe --input path/to/corpus.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from src.origin.byte_bpe_tokenizer import ByteBPETokenizer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure ORIGIN streaming byte-BPE tokenizer throughput."
    )
    parser.add_argument("--input", required=True, help="UTF-8 text file; one sample per line")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--report", default="-", help="JSON report path, or - for stdout")
    args = parser.parse_args()

    source = Path(args.input)
    if not source.is_file():
        raise SystemExit(f"Input file not found: {source}")
    if args.vocab_size < 257 or args.min_frequency < 1:
        raise SystemExit("vocab-size must be >=257 and min-frequency must be positive")

    record_count = 0

    def stream():
        nonlocal record_count
        with source.open("r", encoding="utf-8") as handle:
            for line in handle:
                record_count += 1
                yield line.rstrip("\\r\\n")

    started = perf_counter()
    tokenizer = ByteBPETokenizer.from_stream(
        stream(), vocab_size=args.vocab_size, min_frequency=args.min_frequency
    )
    elapsed = perf_counter() - started
    input_bytes = source.stat().st_size
    report = {
        "input": str(source),
        "input_bytes": input_bytes,
        "records": record_count,
        "elapsed_seconds": round(elapsed, 4),
        "input_megabytes_per_second": round(
            input_bytes / (1024 * 1024) / elapsed, 4
        ) if elapsed else None,
        "records_per_second": round(record_count / elapsed, 2) if elapsed else None,
        "vocabulary_size": tokenizer.vocabulary_size,
        "merge_count": len(tokenizer.merge_rules),
        "min_frequency": args.min_frequency,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report == "-":
        print(rendered)
    else:
        destination = Path(args.report)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\\n", encoding="utf-8")
        print(rendered)


if __name__ == "__main__":
    main()
