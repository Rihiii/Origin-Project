"""Reproducible CPU mini-batch training benchmark.

Run with:
    python -m examples.benchmark_training
    python -m examples.benchmark_training --epochs 2 --batch-sizes 1 4 8 --output reports/training-benchmark.json

Throughput is hardware-dependent. Fixed-seed loss metrics and configuration are
included so runs can be compared without treating wall-clock time as a quality
or hardware-equivalence guarantee.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter
from collections.abc import Sequence

from src.origin.tokenizer import CharacterTokenizer
from src.origin.transformer_language_model import (
    TransformerLanguageModel,
    encode_contexts,
)


def run_benchmark(
    *,
    batch_sizes: Sequence[int] = (1, 2, 4, 8),
    epochs: int = 1,
    seed: int = 2026,
) -> dict:
    """Run deterministic CPU training measurements and return JSON-safe metrics."""
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
        raise ValueError("epochs must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    normalized_batch_sizes = tuple(batch_sizes)
    if not normalized_batch_sizes:
        raise ValueError("batch_sizes must not be empty")
    for batch_size in normalized_batch_sizes:
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError("every batch size must be a positive integer")

    corpus = "ORIGIN learns patterns from character sequences. " * 4
    tokenizer = CharacterTokenizer([corpus])
    context_size = 4
    samples = encode_contexts(tokenizer, corpus, context_size)
    results = []

    for batch_size in normalized_batch_sizes:
        model = TransformerLanguageModel(
            vocabulary_size=tokenizer.vocabulary_size,
            context_size=context_size,
            model_dimension=4,
            num_heads=2,
            learning_rate=0.005,
            seed=seed,
            num_layers=1,
        )
        initial_loss = model.evaluate_loss(samples)
        started = perf_counter()
        history = model.train(
            samples,
            epochs=epochs,
            batch_size=batch_size,
            max_gradient_norm=1.0,
        )
        elapsed = max(0.0, perf_counter() - started)
        final_loss = model.evaluate_loss(samples)
        results.append(
            {
                "batch_size": batch_size,
                "epochs": epochs,
                "seed": seed,
                "sample_count": len(samples),
                "initial_loss": initial_loss,
                "training_loss_last_epoch": history[-1],
                "final_loss": final_loss,
                "loss_delta": initial_loss - final_loss,
                "elapsed_seconds": elapsed,
                "samples_per_second": (
                    len(samples) * epochs / elapsed if elapsed > 0 else None
                ),
            }
        )

    return {
        "benchmark": "origin-cpu-minibatch-training",
        "version": 2,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "backend": "python-cpu",
        },
        "model": {
            "model_dimension": 4,
            "num_heads": 2,
            "num_layers": 1,
            "context_size": context_size,
            "vocabulary_size": tokenizer.vocabulary_size,
        },
        "results": results,
        "notes": [
            "Fixed seed and configuration make loss metrics reproducible for the same code/runtime.",
            "Elapsed time and throughput are descriptive and depend on CPU and system load.",
            "This benchmark is a small CPU reference measurement, not a large-model performance claim.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = run_benchmark(
        batch_sizes=args.batch_sizes,
        epochs=args.epochs,
        seed=args.seed,
    )
    serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
