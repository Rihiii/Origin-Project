"""Conversation-level dataset splitting and CPU-friendly dialogue training."""
from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .dialogue_data import create_dialogue_samples, load_dialogue_dataset, validate_dialogues
from .training_gate import train_with_quality_gate


def split_dialogues(
    dialogues: Iterable[Mapping],
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    *,
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Split conversations without exact-content or provenance-group leakage.

    Exact duplicate content can join otherwise distinct source groups. Connected
    groups are assigned together. Ratios apply to unique connected groups, so
    returned record counts can differ from the requested ratios.
    """
    records = validate_dialogues(dialogues)
    if len(records) < 3:
        raise ValueError("at least three dialogues are required for train/validation/test")
    if not isinstance(train_ratio, (int, float)) or isinstance(train_ratio, bool):
        raise TypeError("train_ratio must be numeric")
    if not isinstance(validation_ratio, (int, float)) or isinstance(validation_ratio, bool):
        raise TypeError("validation_ratio must be numeric")
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1:
        raise ValueError("split ratios must be between 0 and 1")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio + validation_ratio must be less than 1")

    parents: dict[str, str] = {}
    fingerprint_groups: dict[str, str] = {}

    def find_root(group_key: str) -> str:
        parents.setdefault(group_key, group_key)
        path = []
        current = group_key
        while parents[current] != current:
            path.append(current)
            current = parents[current]
        for item in path:
            parents[item] = current
        return current

    def merge_groups(left: str, right: str) -> str:
        left_root, right_root = find_root(left), find_root(right)
        if left_root == right_root:
            return left_root
        root, child = sorted((left_root, right_root))
        parents[child] = root
        return root

    fingerprints = []
    for record in records:
        fingerprint = json.dumps(
            {"messages": record["messages"]},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        source_id = record.get("group_id")
        group_key = (
            "source:" + hashlib.sha256(source_id.encode("utf-8")).hexdigest()
            if source_id is not None else "dialogue:" + fingerprint
        )
        find_root(group_key)
        previous_group = fingerprint_groups.get(fingerprint)
        if previous_group is not None:
            # A repeated conversation can connect otherwise separate provenance
            # groups. Merge them before calculating split assignments.
            merge_groups(group_key, previous_group)
        else:
            fingerprint_groups[fingerprint] = group_key
        fingerprints.append(fingerprint)

    grouped: dict[str, list[dict]] = {}
    for record, fingerprint in zip(records, fingerprints):
        root = find_root(fingerprint_groups[fingerprint])
        grouped.setdefault(root, []).append(record)
    groups = list(grouped.values())
    if len(groups) < 3:
        raise ValueError(
            "at least three unique dialogues are required; exact duplicates "
            "are grouped to prevent train/validation/test leakage"
        )
    random.Random(seed).shuffle(groups)
    train_count = max(1, int(len(groups) * train_ratio))
    validation_count = max(1, int(len(groups) * validation_ratio))
    if train_count + validation_count >= len(groups):
        train_count = len(groups) - 2
        validation_count = 1

    group_splits = {
        "train": groups[:train_count],
        "validation": groups[train_count:train_count + validation_count],
        "test": groups[train_count + validation_count:],
    }
    return {
        name: [record for group in split for record in group]
        for name, split in group_splits.items()
    }


def split_dialogue_file(
    path: str | Path,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    *,
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Load JSONL and split at conversation granularity."""
    return split_dialogues(
        load_dialogue_dataset(path), train_ratio, validation_ratio, seed=seed
    )


def _make_samples(tokenizer, dialogues, context_size):
    return create_dialogue_samples(tokenizer, dialogues, context_size)


def train_dialogues(
    model,
    tokenizer,
    train_dialogues_data: Iterable[Mapping],
    validation_dialogues_data: Iterable[Mapping],
    test_dialogues_data: Iterable[Mapping],
    *,
    epochs: int = 5,
    learning_rate: float | None = None,
    batch_size: int = 8,
    optimizer: str = "adam",
    max_gradient_norm: float | None = 1.0,
    min_improvement: float = 0.0,
    quality_gate: bool = True,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train on assistant targets, select by validation loss, and report held-out test loss.

    The tokenizer must be fitted using training conversations only. The function
    registers EOS, expands the model vocabulary if needed, and never trains on test data.
    """
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
        raise ValueError("epochs must be a positive integer")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    train_records = validate_dialogues(train_dialogues_data)
    validation_records = validate_dialogues(validation_dialogues_data)
    test_records = validate_dialogues(test_dialogues_data)
    train_samples = _make_samples(tokenizer, train_records, model.context_size)
    validation_samples = _make_samples(tokenizer, validation_records, model.context_size)
    test_samples = _make_samples(tokenizer, test_records, model.context_size)
    if model.vocabulary_size > tokenizer.vocabulary_size:
        raise ValueError("model vocabulary cannot be larger than tokenizer vocabulary")
    if model.vocabulary_size < tokenizer.vocabulary_size:
        model.resize_vocabulary(tokenizer.vocabulary_size)

    if quality_gate:
        training = train_with_quality_gate(
            model, train_samples, validation_samples,
            epochs=epochs, learning_rate=learning_rate, batch_size=batch_size,
            optimizer=optimizer, max_gradient_norm=max_gradient_norm,
            min_improvement=min_improvement, checkpoint_path=checkpoint_path,
            tokenizer=tokenizer if checkpoint_path is not None else None,
        )
        accepted = training["accepted"]
    else:
        losses = model.train(
            train_samples, epochs=epochs, learning_rate=learning_rate,
            batch_size=batch_size, optimizer=optimizer,
            max_gradient_norm=max_gradient_norm,
        )
        training = {
            "accepted": True,
            "training_losses": losses,
            "baseline_validation_loss": None,
            "candidate_validation_loss": model.evaluate(validation_samples)["loss"],
            "checkpoint_saved": False,
        }
        if checkpoint_path is not None:
            model.save_checkpoint(checkpoint_path, tokenizer)
            training["checkpoint_saved"] = True
        accepted = True

    return {
        "accepted": accepted,
        "training": training,
        "train_dialogues": len(train_records),
        "validation_dialogues": len(validation_records),
        "test_dialogues": len(test_records),
        "train_target_tokens": len(train_samples),
        "validation_target_tokens": len(validation_samples),
        "test_target_tokens": len(test_samples),
        "assistant_targets_only": True,
        "test_metrics": model.evaluate(test_samples),
        "metric_scope": "held_out_teacher_forced_next_token",
    }
