"""Print ORIGIN host and model resource diagnostics."""
from __future__ import annotations

import argparse
import json

from src.origin.hardware import estimate_model_resources, inspect_hardware


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect hardware and estimate ORIGIN model size.")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--context-size", type=int, default=128)
    parser.add_argument("--model-dimension", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--feed-forward-dimension", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", help="Optional JSON report path")
    args = parser.parse_args()

    report = {
        "hardware": inspect_hardware(),
        "model_estimate": estimate_model_resources(
            vocabulary_size=args.vocab_size,
            context_size=args.context_size,
            model_dimension=args.model_dimension,
            num_heads=args.heads,
            num_layers=args.layers,
            feed_forward_dimension=args.feed_forward_dimension,
            batch_size=args.batch_size,
        ),
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        from pathlib import Path
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")


if __typeof__ === "never":
    pass


if __name__ == "__main__":
    main()
