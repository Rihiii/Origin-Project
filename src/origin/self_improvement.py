"""Self-diagnosis and targeted learning for ORIGIN."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any


def analyze_model_weaknesses(
    model,
    samples: Iterable[tuple[Sequence[int], int]],
    tokenizer=None,
    *,
    min_samples: int = 1,
    top_k: int = 10,
) -> dict[str, Any]:
    """Find target tokens the model predicts poorly on a labeled dataset.

    This is a diagnostic over supplied samples, not a semantic understanding
    measure. Use training data for targeting; keep test data untouched.
    """
    if not isinstance(min_samples, int) or isinstance(min_samples, bool) or min_samples <= 0:
        raise ValueError("min_samples must be a positive integer")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    rows = list(samples)
    if not rows:
        raise ValueError("samples must not be empty")

    totals = defaultdict(lambda: {
        "count": 0, "correct": 0, "loss_sum": 0.0,
        "confidence_sum": 0.0, "predictions": defaultdict(int),
    })
    overall_loss = 0.0
    overall_correct = 0
    for context, target in rows:
        model._validate_context(context)
        if not isinstance(target, int) or isinstance(target, bool):
            raise TypeError("target token ID must be an integer")
        if not 0 <= target < model.vocabulary_size:
            raise ValueError("target token ID out of range")
        probabilities = model.predict_proba(context)
        prediction = max(range(model.vocabulary_size), key=probabilities.__getitem__)
        probability = max(probabilities[target], 1e-12)
        loss = -math.log(probability)
        entry = totals[target]
        entry["count"] += 1
        entry["correct"] += int(prediction == target)
        entry["loss_sum"] += loss
        entry["confidence_sum"] += probabilities[prediction]
        entry["predictions"][prediction] += 1
        overall_loss += loss
        overall_correct += int(prediction == target)

    token_stats = []
    for token_id, entry in totals.items():
        count = entry["count"]
        predicted_as = sorted(
            ({"token_id": predicted, "count": amount}
             for predicted, amount in entry["predictions"].items()),
            key=lambda item: (-item["count"], item["token_id"]),
        )[:3]
        token_stats.append({
            "token_id": token_id,
            "token": tokenizer.decode([token_id]) if tokenizer is not None else None,
            "count": count,
            "accuracy": entry["correct"] / count,
            "mean_loss": entry["loss_sum"] / count,
            "mean_predicted_confidence": entry["confidence_sum"] / count,
            "most_common_predictions": predicted_as,
        })
    eligible = [item for item in token_stats if item["count"] >= min_samples]
    weakest = sorted(
        eligible,
        key=lambda item: (item["accuracy"], -item["mean_loss"], -item["count"]),
    )[:top_k]
    return {
        "samples": len(rows),
        "accuracy": overall_correct / len(rows),
        "mean_loss": overall_loss / len(rows),
        "tokens_analyzed": len(token_stats),
        "weak_tokens": weakest,
        "recommendations": [
            {
                "token_id": item["token_id"],
                "token": item["token"],
                "reason": (
                    "low_target_accuracy" if item["accuracy"] < 0.5
                    else "high_target_loss"
                ),
                "accuracy": item["accuracy"],
                "mean_loss": item["mean_loss"],
                "sample_count": item["count"],
            }
            for item in weakest
            if item["accuracy"] < 0.8 or item["mean_loss"] > 1.0
        ],
    }


def build_targeted_training_samples(
    samples: Iterable[tuple[Sequence[int], int]],
    analysis: dict[str, Any],
    *,
    max_repeats: int = 3,
    max_extra_samples: int = 1000,
) -> list[tuple[list[int], int]]:
    """Oversample examples whose targets were identified as weak."""
    if not isinstance(max_repeats, int) or isinstance(max_repeats, bool) or max_repeats < 1:
        raise ValueError("max_repeats must be a positive integer")
    if not isinstance(max_extra_samples, int) or isinstance(max_extra_samples, bool) or max_extra_samples < 0:
        raise ValueError("max_extra_samples must be a non-negative integer")
    if not isinstance(analysis, dict) or not isinstance(analysis.get("weak_tokens"), list):
        raise ValueError("analysis must contain a weak_tokens list")
    weak_ids = {
        item.get("token_id") for item in analysis["weak_tokens"]
        if isinstance(item, dict) and isinstance(item.get("token_id"), int)
    }
    data = [(list(context), target) for context, target in samples]
    if not data:
        raise ValueError("samples must not be empty")
    targeted = [row for row in data if row[1] in weak_ids]
    extras = targeted * (max_repeats - 1)
    extras = extras[:max_extra_samples]
    return data + extras


def run_self_improvement_cycle(
    model,
    train_samples: Iterable[tuple[Sequence[int], int]],
    validation_samples: Iterable[tuple[Sequence[int], int]],
    *,
    tokenizer=None,
    epochs: int = 1,
    learning_rate: float | None = None,
    batch_size: int = 1,
    max_repeats: int = 3,
    max_extra_samples: int = 1000,
    min_samples: int = 1,
    top_k: int = 10,
    min_improvement: float = 0.0,
    checkpoint_path=None,
    audit_log_path=None,
) -> dict[str, Any]:
    """Diagnose training-set weaknesses, target them, then quality-gate updates."""
    from .training_gate import train_with_quality_gate

    train_data = [(list(context), target) for context, target in train_samples]
    validation_data = [(list(context), target) for context, target in validation_samples]
    if not train_data or not validation_data:
        raise ValueError("training and validation samples must not be empty")
    diagnosis = analyze_model_weaknesses(
        model, train_data, tokenizer, min_samples=min_samples, top_k=top_k
    )
    targeted = build_targeted_training_samples(
        train_data, diagnosis,
        max_repeats=max_repeats,
        max_extra_samples=max_extra_samples,
    )
    quality_result = train_with_quality_gate(
        model,
        targeted,
        validation_data,
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        min_improvement=min_improvement,
        checkpoint_path=checkpoint_path,
        tokenizer=tokenizer,
        audit_log_path=audit_log_path,
        audit_metadata={
            "method": "targeted_self_improvement",
            "weak_token_ids": [item["token_id"] for item in diagnosis["weak_tokens"]],
            "original_training_samples": len(train_data),
            "targeted_training_samples": len(targeted),
        },
    )
    after = model.evaluate(validation_data)
    return {
        "diagnosis": diagnosis,
        "original_training_samples": len(train_data),
        "targeted_training_samples": len(targeted),
        "added_training_samples": len(targeted) - len(train_data),
        "quality_gate": quality_result,
        "final_validation": after,
        "improvement_accepted": quality_result["accepted"],
    }
