"""Compare character, Unicode BPE, and byte-level BPE on held-out corpus text.

Run:
    python -m examples.analyze_origin_tokenizer --corpus-dir data/corpus
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.origin.data_pipeline import split_document_corpus
from src.origin.tokenizer_analysis import analyze_tokenizer_efficiency
from examples.train_origin import load_corpus


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure ORIGIN tokenizer compression on held-out documents."
    )
    parser.add_argument("--corpus-dir", default="data/corpus")
    parser.add_argument("--output", default="reports/tokenizer_analysis.json")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--min-frequency", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.vocab_size < 257 or args.min_frequency < 1:
        raise SystemExit("vocab-size must be >=257 and min-frequency must be positive.")
    documents = load_corpus(args.corpus_dir)
    train_docs, _, test_docs = split_document_corpus(documents)
    report = analyze_tokenizer_efficiency(
        train_docs, test_docs,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    report["corpus"] = {
        "directory": str(Path(args.corpus_dir)),
        "training_documents": len(train_docs),
        "held_out_documents": len(test_docs),
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output == "-":
        print(rendered)
    else:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\\n", encoding="utf-8")
        print(f"Tokenizer analysis saved: {destination}")
        print(rendered)


if __name__ == "__main__":
    main()
