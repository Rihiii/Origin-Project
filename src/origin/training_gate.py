"""Validation-loss-gated training with rollback for ORIGIN models."""
from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any


def train_with_quality_gate(
    model,
    train_samples: Iterable[tuple[Sequence[int], int]],
    validation_samples: Iterable[tuple[Sequence[int], int]],
    *,
    epochs: int = 1,
    learning_rate: float | None = None,
    batch_size: int = 1,
    optimizer: str = "adam",
    max_gradient_norm: float | None = 1.0,
    min_improvement: float = 0.0,
    checkpoint_path: str | Path | None = None,
    tokenizer=None,
    audit_log_path: str | Path | None = None,
    audit_metadata: dict[str, Any] | None = None,
    training_documents: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Train a candidate model and keep it only when validation loss improves.

    The complete in-memory model state (including RNG and optimizer state) is
    restored on rejection. An optional checkpoint is written only after an
    accepted update. This is a loss-based safeguard, not a guarantee of factual
    quality or generalization beyond the supplied validation set.
    """
    if not isinstance(min_improvement, (int, float)) or isinstance(min_improvement, bool):
        raise ValueError("min_improvement must be a finite non-negative number")
    try:
        finite_min_improvement = math.isfinite(min_improvement)
    except (OverflowError, TypeError):
        finite_min_improvement = False
    if not finite_min_improvement or min_improvement < 0:
        raise ValueError("min_improvement must be a finite non-negative number")
    training_data = [(list(context), target) for context, target in train_samples]
    validation_data = [(list(context), target) for context, target in validation_samples]
    if not training_data:
        raise ValueError("training samples must not be empty")
    if not validation_data:
        raise ValueError("validation samples must not be empty")
    if checkpoint_path is not None and tokenizer is None:
        raise ValueError("tokenizer is required when checkpoint_path is provided")

    baseline = model.evaluate(validation_data)
    snapshot = copy.deepcopy(model.__dict__)
    try:
        training_losses = model.train(
            training_data,
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
            optimizer=optimizer,
            max_gradient_norm=max_gradient_norm,
        )
        candidate = model.evaluate(validation_data)
        improvement = baseline["loss"] - candidate["loss"]
        accepted = improvement > min_improvement
        checkpoint_saved = False
        if accepted and checkpoint_path is not None:
            model.save_checkpoint(checkpoint_path, tokenizer)
            checkpoint_saved = True
        if not accepted:
            model.__dict__.clear()
            model.__dict__.update(snapshot)
        result = {
            "accepted": accepted,
            "baseline_validation_loss": baseline["loss"],
            "candidate_validation_loss": candidate["loss"],
            "improvement": improvement,
            "training_losses": training_losses,
            "checkpoint_saved": checkpoint_saved,
        }
        if audit_log_path is not None:
            from .experiment_registry import record_training_run
            record_training_run(
                audit_log_path,
                result,
                metadata=audit_metadata,
                documents=training_documents,
            )
        return result
    except Exception:
        model.__dict__.clear()
        model.__dict__.update(snapshot)
        raise


def train_with_streaming_quality_gate(
    model,
    train_batches: Iterable[Sequence[tuple[Sequence[int], int]]],
    validation_samples_factory,
    *,
    epochs: int = 1,
    learning_rate: float | None = None,
    optimizer: str = "adam",
    max_gradient_norm: float | None = 1.0,
    min_improvement: float = 0.0,
    checkpoint_path: str | Path | None = None,
    tokenizer=None,
    audit_log_path: str | Path | None = None,
    audit_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a validation gate using re-openable bounded-memory sample streams.

    Training batches are consumed one mini-batch at a time. Validation is
    reopened for the baseline and candidate passes. On rejection or any error,
    model parameters, optimizer state, history, and RNG state are restored.
    """
    if not isinstance(min_improvement, (int, float)) or isinstance(min_improvement, bool):
        raise ValueError("min_improvement must be a finite non-negative number")
    try:
        finite_min_improvement = math.isfinite(min_improvement)
    except (OverflowError, TypeError):
        finite_min_improvement = False
    if not finite_min_improvement or min_improvement < 0:
        raise ValueError("min_improvement must be a finite non-negative number")
    if not callable(validation_samples_factory):
        raise TypeError("validation_samples_factory must be callable")
    if iter(train_batches) is train_batches:
        raise ValueError("train_batches must be re-iterable")
    if checkpoint_path is not None and tokenizer is None:
        raise ValueError("tokenizer is required when checkpoint_path is provided")

    baseline = model.evaluate(validation_samples_factory())
    if baseline["samples"] <= 0:
        raise ValueError("validation samples must not be empty")
    snapshot = copy.deepcopy(model.__dict__)
    try:
        training_losses = model.train_streaming(
            train_batches,
            epochs=epochs,
            learning_rate=learning_rate,
            optimizer=optimizer,
            max_gradient_norm=max_gradient_norm,
        )
        candidate = model.evaluate(validation_samples_factory())
        improvement = baseline["loss"] - candidate["loss"]
        accepted = improvement > min_improvement
        checkpoint_saved = False
        if accepted and checkpoint_path is not None:
            model.save_checkpoint(checkpoint_path, tokenizer)
            checkpoint_saved = True
        if not accepted:
            model.__dict__.clear()
            model.__dict__.update(snapshot)

        result = {
            "accepted": accepted,
            "baseline_validation_loss": baseline["loss"],
            "candidate_validation_loss": candidate["loss"],
            "improvement": improvement,
            "training_losses": training_losses,
            "checkpoint_saved": checkpoint_saved,
        }
        if audit_log_path is not None:
            from .experiment_registry import record_training_run
            record_training_run(
                audit_log_path,
                result,
                metadata=audit_metadata,
                documents=None,
            )
        return result
    except Exception:
        model.__dict__.clear()
        model.__dict__.update(snapshot)
        raise
