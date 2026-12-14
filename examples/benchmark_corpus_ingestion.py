"""Measure disk-backed corpus ingestion time and Python-traced peak memory.

Run with:
    python -m examples.benchmark_corpus_ingestion --documents 10000

The tracemalloc value excludes SQLite native allocations and OS file cache; it
is a Python-allocation indicator, not process RSS.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
import tracemalloc
from pathlib import Path

from src.origin.corpus_ingestion import ingest_corpus, verify_corpus_artifacts


def run_benchmark(documents: int, duplicate_every: int) -> dict:
    if documents < 3:
        raise ValueError("documents must be at least 3 to populate all splits")
    if duplicate_every < 0:
        raise ValueError("duplicate_every must be non-negative")

    with tempfile.TemporaryDirectory(prefix="origin-corpus-benchmark-") as folder:
        root = Path(folder)
        source = root / "synthetic.jsonl"
        with source.open("w", encoding="utf-8", newline="\n") as handle:
            for index in range(documents):
                record = {
                    "text": (
                        f"ORIGIN大規模コーパス測定用の日本語文章番号{index:08d}です。"
                        f"これは固有の内容を持つ学習データです。"
                    )
                }
                serialized = json.dumps(record, ensure_ascii=False)
                handle.write(serialized + "\n")
                if duplicate_every and (index + 1) % duplicate_every == 0:
                    handle.write(serialized + "\n")

        tracemalloc.start()
        started = time.perf_counter()
        report = ingest_corpus(
            [source],
            root / "prepared",
            min_characters=5,
            seed=2026,
        )
        elapsed = time.perf_counter() - started
        _, peak_python_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        verification = verify_corpus_artifacts(report)
        if not verification["valid"]:
            raise RuntimeError(
                "benchmark produced invalid corpus artifacts: "
                + json.dumps(verification["mismatches"], ensure_ascii=False)
            )

        seen = report["counts"]["documents_seen"]
        return {
            "documents_requested": documents,
            "documents_seen_including_duplicates": seen,
            "accepted_unique_documents": report["counts"]["accepted_documents"],
            "duplicates_removed": report["counts"]["duplicates"],
            "elapsed_seconds": round(elapsed, 6),
            "input_documents_per_second": round(seen / elapsed, 2) if elapsed else None,
            "python_tracemalloc_peak_bytes": peak_python_bytes,
            "deduplication_backend": "temporary SQLite; cache_size=-2048 (approximately 2 MiB)",
            "artifact_integrity_valid": verification["valid"],
            "measurement_limit": (
                "tracemalloc excludes SQLite native allocations and OS file cache; "
                "this is not process RSS"
            ),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=int, default=10_000)
    parser.add_argument("--duplicate-every", type=int, default=10)
    args = parser.parse_args()
    print(json.dumps(
        run_benchmark(args.documents, args.duplicate_every),
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
