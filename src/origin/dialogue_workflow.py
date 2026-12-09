"""End-to-end, leakage-aware training workflow for user-provided dialogue JSONL."""
from __future__ import annotations

from pathlib import Path

from .byte_bpe_tokenizer import ByteBPETokenizer
from .dialogue_data import ROLE_PREFIX, load_dialogue_dataset
from .dialogue_pipeline import split_dialogues, train_dialogues
from .context_analysis import analyze_dialogue_context_coverage
from .transformer_language_model import TransformerLanguageModel


def _build_training_texts(dialogues: list[dict]) -> list[str]:
    """Build tokenizer corpus with the same message boundaries used for training.

    User/system messages end with a newline in create_dialogue_samples; assistant
    messages end at the dedicated EOS token instead.
    """
    return [
        ROLE_PREFIX[message["role"]] + message["content"]
        + ("\n" if message["role"] != "assistant" else "")
        for dialogue in dialogues
        for message in dialogue["messages"]
    ]


def train_dialogue_file(
    dataset_path: str | Path,
    checkpoint_path: str | Path,
    *,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    seed: int = 42,
    vocab_size: int = 512,
    context_size: int = 128,
    model_dimension: int = 32,
    num_heads: int = 4,
    num_layers: int = 2,
    epochs: int = 2,
    batch_size: int = 8,
    learning_rate: float = 0.01,
    quality_gate: bool = True,
) -> dict:
    """Split conversations first, fit ByteBPE on train only, train and save checkpoint.

    This is a CPU-friendly starter workflow, not a claim of production-scale quality.
    """
    dialogues = load_dialogue_dataset(dataset_path)
    splits = split_dialogues(
        dialogues, train_ratio, validation_ratio, seed=seed
    )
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
    result = train_dialogues(
        model, tokenizer, splits["train"], splits["validation"], splits["test"],
        epochs=epochs, learning_rate=learning_rate, batch_size=batch_size,
        quality_gate=quality_gate, checkpoint_path=checkpoint_path,
    )
    context_analysis = analyze_dialogue_context_coverage(
        tokenizer, splits["train"], context_size
    )
    return {
        "dataset_path": str(dataset_path),
        "checkpoint_path": str(checkpoint_path),
        "tokenizer_fit_split": "train",
        "split_counts": {name: len(records) for name, records in splits.items()},
        "tokenizer_vocabulary_size": tokenizer.vocabulary_size,
        "training_context_analysis": context_analysis,
        "model_config": {
            "context_size": context_size, "model_dimension": model_dimension,
            "num_heads": num_heads, "num_layers": num_layers,
        },
        "training": result,
        "limitations": [
            "Tokenizer is fitted only on training conversations; validation and test remain held out.",
            "The model is a small from-scratch baseline and may generate incoherent Japanese.",
            "Quality gating measures validation next-token loss, not factuality or conversational usefulness.",
            "Use only dialogue data you have permission to train on.",
        ],
    }
