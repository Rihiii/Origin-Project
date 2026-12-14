"""Train ORIGIN on persisted dialogue splits with assistant-only targets."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .byte_bpe_tokenizer import ByteBPETokenizer
from .context_analysis import analyze_dialogue_context_coverage
from .dialogue_data import EOS_TOKEN, ROLE_PREFIX
from .dialogue_pipeline import train_dialogues
from .dialogue_workflow import _build_training_texts
from .prepared_dialogues import load_prepared_dialogue_splits
from .transformer_language_model import TransformerLanguageModel
from .experiment_registry import record_training_run


def _streaming_sha256(path: Path) -> str:
    """Hash a split without loading the entire file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    resume_from: str | Path | None = None,
    audit_log_path: str | Path | None = "reports/training_audit.jsonl",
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
    split_hashes = {
        name: _streaming_sha256(Path(split_dir) / f"{name}.jsonl")
        for name in ("train", "validation", "test")
    }
    verified_artifacts = audit.get("artifact_verification", {}).get("artifacts", {})
    if verified_artifacts:
        manifest_hashes = {
            name: verified_artifacts[name]["sha256"]
            for name in ("train", "validation", "test")
        }
        if manifest_hashes != split_hashes:
            raise RuntimeError(
                "dialogue split files changed while loading; reload the prepared dataset"
            )
    training_texts = _build_training_texts(splits["train"])
    tokenizer = ByteBPETokenizer(
        training_texts + list(ROLE_PREFIX.values()),
        vocab_size=vocab_size,
        min_frequency=2,
    )
    # Register EOS before model construction so the initial embedding/output tables
    # already have the final vocabulary shape (no first-step optimizer reset).
    tokenizer.add_special_tokens([EOS_TOKEN])
    resume_data_fingerprint_verified = False
    if resume_from is not None:
        model, saved_tokenizer = TransformerLanguageModel.load_checkpoint(resume_from)
        saved_split_hashes = model.training_metadata.get("split_sha256")
        if saved_split_hashes is not None:
            if saved_split_hashes != split_hashes:
                raise ValueError(
                    "resume checkpoint data fingerprints do not match the current "
                    "Train / Validation / Test splits"
                )
            resume_data_fingerprint_verified = True
        if saved_tokenizer.to_dict() != tokenizer.to_dict():
            raise ValueError(
                "resume checkpoint tokenizer does not match the current training split; "
                "use the original train split and tokenizer settings"
            )
        if (model.context_size != context_size or model.model_dimension != model_dimension
                or model.num_layers != num_layers
                or model.block.attention.num_heads != num_heads):
            raise ValueError("resume checkpoint model dimensions do not match requested configuration")
        model.learning_rate = learning_rate
    else:
        model = TransformerLanguageModel(
            tokenizer.vocabulary_size,
            context_size=context_size,
            model_dimension=model_dimension,
            num_heads=num_heads,
            num_layers=num_layers,
            learning_rate=learning_rate,
            seed=seed,
        )

    model.training_metadata = {
        **model.training_metadata,
        "data_source": "prepared_dialogue_jsonl",
        "split_sha256": dict(split_hashes),
        "tokenizer_fit_split": "train",
        "seed": seed,
        "training_config": {
            "vocab_size": vocab_size,
            "context_size": context_size,
            "model_dimension": model_dimension,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "quality_gate": quality_gate,
        },
    }
    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # Preserve the starting checkpoint on rejection. For a fresh run, write a baseline
    # first; for resume, the source checkpoint itself remains untouched.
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
    final_split_hashes = {
        name: _streaming_sha256(Path(split_dir) / f"{name}.jsonl")
        for name in ("train", "validation", "test")
    }
    if final_split_hashes != split_hashes:
        raise RuntimeError("dialogue split files changed during training; candidate provenance is invalid")
    report = {
        "format": "origin-dialogue-sft-report",
        "version": 1,
        "data_source": "prepared_dialogue_jsonl",
        "split_dir": str(split_dir),
        "split_audit": audit,
        "split_counts": {name: len(records) for name, records in splits.items()},
        "split_sha256": split_hashes,
        "tokenizer_fit_split": "train",
        "resume_data_fingerprint_verified": resume_data_fingerprint_verified,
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
            "resume_from": str(resume_from) if resume_from is not None else None,
        },
        "context_coverage": context_analysis,
        "training": training,
        "checkpoint": str(checkpoint),
        "resume_from": str(resume_from) if resume_from is not None else None,
        "checkpoint_kind": "candidate" if accepted else "baseline_after_rejected_update",
        "limitations": [
            "Validation and test conversations are not used to fit the tokenizer.",
            "The held-out test split is evaluated after training and must not be used for tuning.",
            "Teacher-forced next-token loss does not establish factuality, reasoning, safety or conversational quality.",
            "This small from-scratch model may still produce incoherent Japanese; human review is required.",
            "Only data with appropriate rights, consent and privacy review should be used.",
        ],
    }
    if audit_log_path is not None:
        audit_result = {
            **training.get("training", {}),
            "accepted": accepted,
            "checkpoint_saved": training.get("training", {}).get("checkpoint_saved", False),
        }
        report["audit_record"] = record_training_run(
            audit_log_path,
            audit_result,
            metadata={
                "split_sha256": split_hashes,
                "model_config": report["model_config"],
                "checkpoint": str(checkpoint),
                "resume_from": str(resume_from) if resume_from is not None else None,
            },
            documents=training_texts,
        )
    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
