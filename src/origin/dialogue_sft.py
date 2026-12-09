"""Train ORIGIN on persisted dialogue splits with assistant-only targets."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .byte_bpe_tokenizer import ByteBPETokenizer
from .context_analysis import analyze_dialogue_context_coverage
from .dialogue_data import ROLE_PREFIX
from .dialogue_pipeline import train_dialogues
from .dialogue_workflow import _build_training_texts
from .prepared_dialogues import load_prepared_dialogue_splits
from .transformer_language_model import TransformerLanguageModel


def train_prepared_dialogues(
    split_dir: str | Path,
    checkpoint_path: str | Path,
    *,
    report_path: str | Path = "reports/dialogue_sft_run.json",
    seed: int = 42,
    vocab_size: int = 512,
    context_size: int = 128,
    model_dimension: int = 32,
    num_heads: int = 4,
    num_layers: int = 2,
    epochs: int = 2,
    batch_size: int = 8,
    learning_rate: float = 0.001,
    quality_gate: bool = True,
) -> dict:
    """Train using saved splits without reshuffling; fit ByteBPE on train only."""
    if vocab_size < 257:
        raise ValueError("vocab_size must be at least 257 for byte-level BPE")
    if context_size <= 0 or model_dimension <= 0 or num_heads <= 0 or num_layers <= 0:
        raise ValueError("context_size, model_dimension, num_heads and num_layers must be positive")
    if model_dimension % num_heads:
        raise ValueError("model_dimension must be divisible by num_heads")
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be a finite positive number")

    splits, audit = load_prepared_dialogue_splits(split_dir)
    training_texts = _build_training_texts(splits["train"])
    tokenizer = ByteBPETokenizer(
        training_texts + list(ROLE_PREFIX.values()),
        vocab_size=vocab_size,
        min_frequency=2,
    )
    model = TransformerLanguageModel(
        tokenizer.vocabulary_size,
        context_size=context_size,
        model_dimension=model_dimension,
        num_heads=num_heads,
        num_layers=num_layers,
        learning_rate=learning_rate,
        seed=seed,
    )

    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # Keep a usable baseline artifact if the validation quality gate rejects the update.
    model.save_checkpoint(checkpoint, tokenizer)
    training = train_dialogues(
        model,
        tokenizer,
        splits["train"],
        splits["validation"],
        splits["test"],
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        quality_gate=quality_gate,
        checkpoint_path=checkpoint,
    )
    context_analysis = analyze_dialogue_context_coverage(
        tokenizer, splits["train"], context_size
    )
    accepted = bool(training["accepted"])
    report = {
        "format": "origin-dialogue-sft-report",
        "version": 1,
        "data_source": "prepared_dialogue_jsonl",
        "split_dir": str(split_dir),
        "split_audit": audit,
        "split_counts": {name: len(records) for name, records in splits.items()},
        "tokenizer_fit_split": "train",
        "tokenizer_vocabulary_size": tokenizer.vocabulary_size,
        "assistant_targets_only": True,
        "model_config": {
            "context_size": context_size,
            "model_dimension": model_dimension,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "quality_gate": quality_gate,
        },
        "context_coverage": context_analysis,
        "training": training,
        "checkpoint": str(checkpoint),
        "checkpoint_kind": "candidate" if accepted else "baseline_after_rejected_update",
        "limitations": [
            "Validation and test conversations are not used to fit the tokenizer.",
            "The held-out test split is evaluated after training and must not be used for tuning.",
            "Teacher-forced next-token loss does not establish factuality, reasoning, safety or conversational quality.",
            "This small from-scratch model may still produce incoherent Japanese; human review is required.",
            "Only data with appropriate rights, consent and privacy review should be used.",
        ],
    }
    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
