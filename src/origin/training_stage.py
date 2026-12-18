"""Helpers for deciding whether ORIGIN training metadata can be resumed."""

from __future__ import annotations


def same_training_stage(checkpoint_stage: object, requested_stage: str) -> bool:
    """Validation metrics and optimizer state are reusable only within the same stage."""
    return isinstance(checkpoint_stage, str) and checkpoint_stage == requested_stage
