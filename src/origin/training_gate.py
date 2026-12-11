"""Validation-loss-gated training with transactional rollback for ORIGIN."""
from __future__ import annotations

import copy
import math
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


def _validated_loss(metrics: Any, label: str) -> float:
    if not isinstance(metrics, Mapping):
        raise TypeError(f"{label} evaluation must return a mapping")
    loss = metrics.get("loss")
    if (not isinstance(loss, (int, float)) or isinstance(loss, bool)
            or not math.isfinite(loss) or loss < 0):
        raise ValueError(f"{label} validation loss must be finite and non-negative")
    return float(loss)


def _rollback_file(path: Path, existed: bool, original: bytes | None) -> None:
    """Restore the exact previous file bytes, or remove a newly created file."""
    if not existed:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".rollback", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(original or b"")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _rollback_audit(path: Path, existed: bool, original_size: int) -> None:
    if not existed:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return
    with path.open("r+b") as handle:
        handle.truncate(original_size)
        handle.flush()
        os.fsync(handle.fileno())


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
    """Train a candidate and commit model/checkpoint/audit only on valid evidence.

    In-memory model state, an existing checkpoint, and the audit log are restored
    if evaluation, checkpoint writing, or audit recording fails. This is a
    loss-based safeguard, not a guarantee of factual quality or generalization.
    """
    if (not isinstance(min_improvement, (int, float))
            or isinstance(min_improvement, bool)
            or not math.isfinite(min_improvement) or min_improvement < 0):
        raise ValueError("min_improvement must be a finite non-negative number")
    if checkpoint_path is not None and tokenizer is None:
        raise ValueError("tokenizer is required when checkpoint_path is provided")

    training_data = [(list(context), target) for context, target in train_samples]
    validation_data = [(list(context), target) for context, target in validation_samples]
    if not training_data:
        raise ValueError("training samples must not be empty")
    if not validation_data:
        raise ValueError("validation samples must not be empty")

    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    audit = Path(audit_log_path) if audit_log_path is not None else None
    if checkpoint is not None and audit is not None:
        if checkpoint.resolve() == audit.resolve():
            raise ValueError("checkpoint and audit log paths must be different")

    checkpoint_existed = checkpoint.is_file() if checkpoint is not None else False
    checkpoint_original = checkpoint.read_bytes() if checkpoint_existed else None
    if checkpoint is not None and checkpoint.exists() and not checkpoint_existed:
        raise ValueError("checkpoint path exists but is not a regular file")

    audit_existed = audit.is_file() if audit is not None else False
    audit_original_size = audit.stat().st_size if audit_existed else 0
    if audit is not None and audit.exists() and not audit_existed:
        raise ValueError("audit log path exists but is not a regular file")

    snapshot = copy.deepcopy(model.__dict__)
    try:
        baseline = _validated_loss(model.evaluate(validation_data), "baseline")
        training_losses = model.train(
            training_data,
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
            optimizer=optimizer,
            max_gradient_norm=max_gradient_norm,
        )
        if (not isinstance(training_losses, (list, tuple)) or not training_losses
                or any(not isinstance(value, (int, float)) or isinstance(value, bool)
                       or not math.isfinite(value) or value < 0
                       for value in training_losses)):
            raise ValueError("training losses must be a non-empty sequence of finite non-negative numbers")

        candidate = _validated_loss(model.evaluate(validation_data), "candidate")
        improvement = baseline - candidate
        accepted = improvement > min_improvement
        checkpoint_saved = False

        if not accepted:
            model.__dict__.clear()
            model.__dict__.update(snapshot)
        else:
            if checkpoint is not None:
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                model.save_checkpoint(checkpoint, tokenizer)
                if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
                    raise OSError("checkpoint save did not produce a non-empty file")
                checkpoint_saved = True

        result = {
            "accepted": accepted,
            "baseline_validation_loss": baseline,
            "candidate_validation_loss": candidate,
            "improvement": improvement,
            "training_losses": [float(value) for value in training_losses],
            "checkpoint_saved": checkpoint_saved,
        }
        if audit is not None:
            from .experiment_registry import record_training_run
            record_training_run(
                audit,
                result,
                metadata=audit_metadata,
                documents=training_documents,
            )
        return result
    except Exception:
        model.__dict__.clear()
        model.__dict__.update(snapshot)
        rollback_errors = []
        if checkpoint is not None:
            try:
                _rollback_file(checkpoint, checkpoint_existed, checkpoint_original)
            except Exception as rollback_error:
                rollback_errors.append(f"checkpoint rollback failed: {rollback_error}")
        if audit is not None:
            try:
                _rollback_audit(audit, audit_existed, audit_original_size)
            except Exception as rollback_error:
                rollback_errors.append(f"audit rollback failed: {rollback_error}")
        if rollback_errors:
            raise RuntimeError("; ".join(rollback_errors)) from None
        raise
