"""Train ORIGIN from a local text corpus and export an API-loadable checkpoint.

Place UTF-8 .txt or .md files under data/corpus, then run:
    python -m examples.train_origin --epochs 5
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.data_pipeline import (
    TextBatchLoader,
    clean_text_documents,
    iter_next_character_samples,
    split_document_corpus,
)
from src.origin.tokenizer import EOS_TOKEN
from src.origin.transformer_language_model import TransformerLanguageModel


def load_corpus(directory: str | Path) -> list[str]:
    """Read and clean UTF-8 text documents recursively from a corpus directory."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Corpus directory not found: {root}. Add UTF-8 .txt or .md files."
        )
    paths = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}
    )
    documents = []
    for path in paths:
        try:
            documents.append(path.read_text(encoding="utf-8"))
        except UnicodeDecodeError as error:
            raise ValueError(f"Corpus file is not valid UTF-8: {path}") from error
    cleaned = clean_text_documents(documents, min_characters=16, deduplicate=True)
    if len(cleaned) < 3:
        raise ValueError(
            f"At least 3 distinct text documents of 16+ characters are required; found {len(cleaned)}."
        )
    return cleaned


def build_training_data(documents: list[str], *, seed: int, vocab_size: int,
                        context_size: int, batch_size: int):
    """Create leakage-safe train/validation/test splits and a byte-BPE loader."""
    shuffled = list(documents)
    random.Random(seed).shuffle(shuffled)
    train_docs, validation_docs, test_docs = split_document_corpus(
        shuffled, train_ratio=0.8, validation_ratio=0.1
    )
    tokenizer = ByteBPETokenizer(
        train_docs, vocab_size=vocab_size, min_frequency=2
    )
    tokenizer.add_special_tokens([EOS_TOKEN])
    train_stream = [document + EOS_TOKEN for document in train_docs]
    validation_stream = [document + EOS_TOKEN for document in validation_docs]
    test_stream = [document + EOS_TOKEN for document in test_docs]
    loader = TextBatchLoader(
        train_stream, tokenizer, context_size=context_size,
        batch_size=batch_size, shuffle_buffer_size=batch_size * 8, seed=seed,
    )
    validation_samples = list(
        iter_next_character_samples(tokenizer, validation_stream, context_size)
    )
    test_samples = list(
        iter_next_character_samples(tokenizer, test_stream, context_size)
    )
    if not validation_samples or not test_samples:
        raise ValueError("Corpus splits must each contain more tokens than context_size.")
    return tokenizer, loader, validation_samples, test_samples, {
        "train_documents": len(train_docs),
        "validation_documents": len(validation_docs),
        "test_documents": len(test_docs),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the native ORIGIN Transformer.")
    parser.add_argument("--corpus-dir", default="data/corpus")
    parser.add_argument("--checkpoint", default="checkpoints/origin.json")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--vocab-size", type=int, default=280)
    parser.add_argument("--context-size", type=int, default=16)
    parser.add_argument("--model-dimension", type=int, default=16)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.layers <= 0 or args.batch_size <= 0:
        raise SystemExit("epochs, layers, and batch-size must be positive.")
    if args.context_size <= 0 or args.model_dimension <= 0:
        raise SystemExit("context-size and model-dimension must be positive.")
    if args.vocab_size < 257:
        raise SystemExit("vocab-size must be at least 257 for byte-level BPE.")
    if args.learning_rate <= 0:
        raise SystemExit("learning-rate must be positive.")
    if args.model_dimension % 2:
        raise SystemExit("model-dimension must be divisible by 2 attention heads.")

    documents = load_corpus(args.corpus_dir)
    tokenizer, loader, validation_samples, test_samples, split_counts = build_training_data(
        documents, seed=args.seed, vocab_size=args.vocab_size,
        context_size=args.context_size, batch_size=args.batch_size,
    )
    model = TransformerLanguageModel(
        vocabulary_size=tokenizer.vocabulary_size,
        context_size=args.context_size,
        model_dimension=args.model_dimension,
        num_heads=2,
        learning_rate=args.learning_rate,
        seed=args.seed,
        num_layers=args.layers,
    )

    print("ORIGIN native training")
    print(f"Documents: {split_counts}")
    print(f"Vocabulary: {tokenizer.vocabulary_size} tokens")
    print("Validation before:", model.evaluate(validation_samples))

    for epoch in range(1, args.epochs + 1):
        loader.seed = args.seed + epoch
        loss = model.train_streaming(
            loader, epochs=1, optimizer="adam",
            learning_rate=args.learning_rate,
        )[0]
        validation = model.evaluate(validation_samples)
        print(
            f"epoch={epoch}/{args.epochs} train_loss={loss:.4f} "
            f"validation_loss={validation['loss']:.4f} "
            f"validation_accuracy={validation['accuracy']:.3f}"
        )

    print("Held-out test:", model.evaluate(test_samples))
    model.save_checkpoint(args.checkpoint, tokenizer)
    restored, restored_tokenizer = TransformerLanguageModel.load_checkpoint(args.checkpoint)
    if restored.vocabulary_size != restored_tokenizer.vocabulary_size:
        raise RuntimeError("Checkpoint round-trip validation failed.")
    print(f"Checkpoint saved and reloaded: {args.checkpoint}")


if __name__ == "__main__":
    main()
