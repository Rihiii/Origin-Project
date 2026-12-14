"""Train the native ORIGIN Transformer from raw or prepared local corpora.

Preferred workflow:
    python -m examples.prepare_origin_corpus data/corpus --output-dir data/processed
    python -m examples.audit_origin_corpus --split-dir data/processed
    python -m examples.train_origin --data-mode prepared --epochs 5
"""
from __future__ import annotations
import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.data_pipeline import (
    TextBatchLoader, clean_text_documents, iter_next_character_samples,
    split_document_corpus,
)
from src.origin.prepared_corpus import (
    audit_prepared_corpus_splits,
    iter_cleaned_unique_documents,
    verify_prepared_corpus_artifacts,
)
from src.origin.tokenizer import EOS_TOKEN
from src.origin.transformer_language_model import TransformerLanguageModel

def load_corpus(directory: str | Path) -> list[str]:
    """Read and clean UTF-8 text documents recursively from a raw corpus directory."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {root}. Add UTF-8 .txt or .md files.")
    paths = sorted(path for path in root.rglob("*")
                   if path.is_file() and path.suffix.lower() in {".txt", ".md"})
    documents = []
    for path in paths:
        try:
            documents.append(path.read_text(encoding="utf-8"))
        except UnicodeDecodeError as error:
            raise ValueError(f"Corpus file is not valid UTF-8: {path}") from error
    cleaned = clean_text_documents(documents, min_characters=16, deduplicate=True)
    if len(cleaned) < 3:
        raise ValueError(f"At least 3 distinct text documents of 16+ characters are required; found {len(cleaned)}.")
    return cleaned

def build_training_data_from_splits(
    splits: dict[str, list[str]], *, seed: int, vocab_size: int,
    context_size: int, batch_size: int,
):
    """Fit tokenizer on train only and build train/validation/test token streams."""
    required = ("train", "validation", "test")
    if any(name not in splits or not splits[name] for name in required):
        raise ValueError("train, validation, and test splits must all contain documents")
    train_docs = clean_text_documents(splits["train"], min_characters=1, deduplicate=True)
    validation_docs = clean_text_documents(splits["validation"], min_characters=1, deduplicate=True)
    test_docs = clean_text_documents(splits["test"], min_characters=1, deduplicate=True)
    tokenizer = ByteBPETokenizer(train_docs, vocab_size=vocab_size, min_frequency=2)
    tokenizer.add_special_tokens([EOS_TOKEN])
    train_stream = [document + EOS_TOKEN for document in train_docs]
    validation_stream = [document + EOS_TOKEN for document in validation_docs]
    test_stream = [document + EOS_TOKEN for document in test_docs]
    loader = TextBatchLoader(
        train_stream, tokenizer, context_size=context_size,
        batch_size=batch_size, shuffle_buffer_size=batch_size * 8, seed=seed,
    )
    validation_samples = list(iter_next_character_samples(tokenizer, validation_stream, context_size))
    test_samples = list(iter_next_character_samples(tokenizer, test_stream, context_size))
    if not validation_samples or not test_samples:
        raise ValueError("Each validation/test split must contain more tokens than context_size.")
    return tokenizer, loader, validation_samples, test_samples, {
        "train_documents": len(train_docs),
        "validation_documents": len(validation_docs),
        "test_documents": len(test_docs),
    }

def build_training_data_from_prepared_files(
    split_paths: dict[str, str | Path], *, seed: int, vocab_size: int,
    context_size: int, batch_size: int, audit: dict[str, Any] | None = None,
):
    """Build a bounded-memory training path directly from audited JSONL files."""
    required = ("train", "validation", "test")
    if any(name not in split_paths for name in required):
        raise ValueError("train, validation, and test split paths are required")
    paths = {name: Path(split_paths[name]) for name in required}
    if any(not path.is_file() for path in paths.values()):
        raise FileNotFoundError("all prepared train/validation/test files must exist")

    if audit is None:
        audit = audit_prepared_corpus_splits(paths["train"].parent)
    if not audit.get("ready_for_training_review"):
        raise ValueError("prepared corpus audit must pass before tokenizer fitting")

    train_documents = lambda: iter_cleaned_unique_documents(paths["train"])
    validation_documents = lambda: iter_cleaned_unique_documents(paths["validation"])
    test_documents = lambda: iter_cleaned_unique_documents(paths["test"])

    tokenizer = ByteBPETokenizer.from_stream(
        (document + EOS_TOKEN for document in train_documents()),
        vocab_size=vocab_size,
        min_frequency=2,
    )
    tokenizer.add_special_tokens([EOS_TOKEN])

    loader = TextBatchLoader(
        lambda: (document + EOS_TOKEN for document in train_documents()),
        tokenizer,
        context_size=context_size,
        batch_size=batch_size,
        shuffle_buffer_size=batch_size * 8,
        seed=seed,
    )

    validation_samples = lambda: iter_next_character_samples(
        tokenizer,
        (document + EOS_TOKEN for document in validation_documents()),
        context_size,
    )
    test_samples = lambda: iter_next_character_samples(
        tokenizer,
        (document + EOS_TOKEN for document in test_documents()),
        context_size,
    )
    if next(validation_samples(), None) is None or next(test_samples(), None) is None:
        raise ValueError(
            "Each validation/test split must contain more tokens than context_size."
        )

    split_counts = {
        f"{name}_documents": int(
            audit["splits"][name].get("unique_documents", audit["splits"][name]["documents"])
        )
        for name in required
    }
    return tokenizer, loader, validation_samples, test_samples, split_counts


def build_training_data(
    documents: list[str], *, seed: int, vocab_size: int,
    context_size: int, batch_size: int,
):
    """Compatibility path: split raw documents once, then use the shared builder."""
    shuffled = list(documents)
    random.Random(seed).shuffle(shuffled)
    train_docs, validation_docs, test_docs = split_document_corpus(
        shuffled, train_ratio=0.8, validation_ratio=0.1
    )
    return build_training_data_from_splits(
        {"train": train_docs, "validation": validation_docs, "test": test_docs},
        seed=seed, vocab_size=vocab_size, context_size=context_size, batch_size=batch_size,
    )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the native ORIGIN Transformer.")
    parser.add_argument("--data-mode", choices=("auto", "prepared", "raw"), default="auto")
    parser.add_argument("--split-dir", default="data/processed")
    parser.add_argument("--corpus-dir", default="data/corpus")
    parser.add_argument("--checkpoint", default="checkpoints/origin.json")
    parser.add_argument("--report", default="reports/training_run.json")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--vocab-size", type=int, default=280)
    parser.add_argument("--context-size", type=int, default=16)
    parser.add_argument("--model-dimension", type=int, default=16)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

def _load_splits(args: argparse.Namespace):
    split_root = Path(args.split_dir)
    prepared_files = [split_root / f"{name}.jsonl" for name in ("train", "validation", "test")]
    has_any_prepared = any(path.exists() for path in prepared_files)
    use_prepared = args.data_mode == "prepared" or (args.data_mode == "auto" and has_any_prepared)
    if use_prepared:
        audit = audit_prepared_corpus_splits(split_root)
        split_paths = {
            name: split_root / f"{name}.jsonl"
            for name in ("train", "validation", "test")
        }
        return split_paths, "prepared_jsonl", audit
    documents = load_corpus(args.corpus_dir)
    shuffled = list(documents)
    random.Random(args.seed).shuffle(shuffled)
    train, validation, test = split_document_corpus(shuffled, 0.8, 0.1)
    return {"train": train, "validation": validation, "test": test}, "raw_text", None

def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.layers <= 0 or args.batch_size <= 0:
        raise SystemExit("epochs, layers, and batch-size must be positive.")
    if args.context_size <= 0 or args.model_dimension <= 0:
        raise SystemExit("context-size and model-dimension must be positive.")
    if args.vocab_size < 257:
        raise SystemExit("vocab-size must be at least 257 for byte-level BPE.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise SystemExit("learning-rate must be a finite positive number.")
    if args.model_dimension % 2:
        raise SystemExit("model-dimension must be divisible by 2 attention heads.")

    splits, data_source, audit = _load_splits(args)
    if data_source == "prepared_jsonl":
        tokenizer, loader, validation_factory, test_factory, split_counts = (
            build_training_data_from_prepared_files(
                splits, seed=args.seed, vocab_size=args.vocab_size,
                context_size=args.context_size, batch_size=args.batch_size,
                audit=audit,
            )
        )
    else:
        tokenizer, loader, validation_samples, test_samples, split_counts = (
            build_training_data_from_splits(
                splits, seed=args.seed, vocab_size=args.vocab_size,
                context_size=args.context_size, batch_size=args.batch_size,
            )
        )
        validation_factory = lambda: iter(validation_samples)
        test_factory = lambda: iter(test_samples)
    model = TransformerLanguageModel(
        vocabulary_size=tokenizer.vocabulary_size, context_size=args.context_size,
        model_dimension=args.model_dimension, num_heads=2,
        learning_rate=args.learning_rate, seed=args.seed, num_layers=args.layers,
    )
    expected_artifacts = None
    if data_source == "prepared_jsonl":
        verification = (audit or {}).get("artifact_verification", {})
        expected_artifacts = verification.get("artifacts")
        model.training_metadata = {
            **model.training_metadata,
            "data_source": "prepared_corpus_jsonl",
            "seed": args.seed,
            "split_sha256": (
                {
                    name: expected_artifacts[name]["sha256"]
                    for name in ("train", "validation", "test")
                }
                if isinstance(expected_artifacts, dict) else None
            ),
            "split_artifacts": expected_artifacts,
            "legacy_without_manifest": bool(
                verification.get("legacy_without_manifest", False)
            ),
            "training_config": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "optimizer": "adam",
                "seed": args.seed,
                "streaming": True,
            },
        }

    def verify_training_snapshot() -> None:
        if data_source == "prepared_jsonl":
            verify_prepared_corpus_artifacts(
                args.split_dir,
                expected_artifacts=expected_artifacts,
            )

    checkpoint_path = Path(args.checkpoint)
    report_path = Path(args.report)
    best_validation_loss = math.inf
    best_epoch = 0
    history: list[dict[str, float | int]] = []
    print("ORIGIN native training")
    print(f"Data source: {data_source}")
    print(f"Documents: {split_counts}")
    print(f"Vocabulary: {tokenizer.vocabulary_size} tokens")
    print("Validation before:", model.evaluate(validation_factory()))

    for epoch in range(1, args.epochs + 1):
        loader.seed = args.seed + epoch
        train_loss = model.train_streaming(loader, epochs=1, optimizer="adam",
                                           learning_rate=args.learning_rate)[0]
        validation = model.evaluate(validation_factory())
        if not math.isfinite(float(validation["loss"])):
            raise RuntimeError(f"non-finite validation loss at epoch {epoch}")
        improved = float(validation["loss"]) < best_validation_loss
        if improved:
            best_validation_loss = float(validation["loss"])
            best_epoch = epoch
            verify_training_snapshot()
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            model.save_checkpoint(checkpoint_path, tokenizer)
        row = {
            "epoch": epoch, "train_loss": float(train_loss),
            "validation_loss": float(validation["loss"]),
            "validation_accuracy": float(validation["accuracy"]),
            "best_so_far": int(improved),
        }
        history.append(row)
        print(f"epoch={epoch}/{args.epochs} train_loss={train_loss:.4f} "
              f"validation_loss={validation['loss']:.4f} "
              f"validation_accuracy={validation['accuracy']:.3f}"
              + (" [best checkpoint]" if improved else ""))

    if best_epoch == 0 or not checkpoint_path.is_file():
        raise RuntimeError("training did not produce a valid best checkpoint")
    verify_training_snapshot()
    best_model, restored_tokenizer = TransformerLanguageModel.load_checkpoint(checkpoint_path)
    if restored_tokenizer.to_dict() != tokenizer.to_dict():
        raise RuntimeError("checkpoint tokenizer round-trip validation failed")
    if best_model.vocabulary_size != tokenizer.vocabulary_size:
        raise RuntimeError("checkpoint model/tokenizer vocabulary mismatch")
    # Test is evaluated once, after selecting the best validation checkpoint.
    test_metrics = best_model.evaluate(test_factory())
    verify_training_snapshot()
    report = {
        "format": "origin-training-report", "version": 1,
        "data_source": data_source, "split_counts": split_counts,
        "artifact_verification": (
            audit.get("artifact_verification") if audit is not None else None
        ),
        "corpus_audit_ready_for_training_review": audit["ready_for_training_review"] if audit is not None else None,
        "config": {
            "epochs_requested": args.epochs, "best_epoch": best_epoch,
            "vocab_size": tokenizer.vocabulary_size, "context_size": args.context_size,
            "model_dimension": args.model_dimension, "layers": args.layers,
            "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "seed": args.seed,
        },
        "history": history, "best_validation_loss": best_validation_loss,
        "held_out_test": test_metrics, "checkpoint": str(checkpoint_path),
        "limitations": [
            "Loss and next-token accuracy do not establish factuality, reasoning, or conversational quality.",
            "The test split was evaluated after validation-based checkpoint selection and must remain held out for future tuning.",
            "Corpus rights, privacy, factuality, safety, and Japanese language quality require separate human review.",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Best epoch:", best_epoch)
    print("Held-out test:", test_metrics)
    print(f"Checkpoint saved and reloaded: {checkpoint_path}")
    print(f"Training report: {report_path}")

if __name__ == "__main__":
    main()
