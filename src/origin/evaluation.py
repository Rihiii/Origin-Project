"""Held-out dialogue evaluation for a saved ORIGIN checkpoint.

The evaluator reports teacher-forced token metrics and clearly-labeled lexical
overlap diagnostics. It does not claim to measure factuality or semantic quality.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

from .dialogue_data import (
    create_dialogue_samples,
    format_dialogue_prompt,
    validate_dialogues,
)
from .generation import compare_generation_to_references, generate_text


def evaluate_dialogue_checkpoint(
    model,
    tokenizer,
    dialogues,
    *,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate held-out conversations without updating model weights."""
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or temperature < 0:
        raise ValueError("temperature must be a non-negative number")
    records = validate_dialogues(dialogues)
    samples = create_dialogue_samples(tokenizer, records, model.context_size)
    if model.vocabulary_size != tokenizer.vocabulary_size:
        raise ValueError("checkpoint model and tokenizer vocabulary sizes do not match")

    token_metrics = model.evaluate(samples)
    examples = []
    lexical_scores: dict[str, list[float]] = {"1": [], "2": [], "3": []}
    for index, dialogue in enumerate(records):
        messages = dialogue["messages"]
        expected = messages[-1]["content"]
        prompt = format_dialogue_prompt(messages[:-1], include_final_assistant_prefix=True)
        combined = generate_text(
            model,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=seed + index,
            stop_on_eos=True,
        )
        answer = combined[len(prompt):].strip()
        lexical = compare_generation_to_references(answer, [expected])
        for order, score in lexical["ngram_f1"].items():
            lexical_scores[order].append(score)
        examples.append({
            "prompt": prompt,
            "reference": expected,
            "generated": answer,
            "lexical_diagnostics": lexical,
        })

    return {
        "format": "origin-dialogue-evaluation",
        "version": 1,
        "scope": "held_out_dialogues_only",
        "dialogues": len(records),
        "teacher_forced_token_metrics": token_metrics,
        "generation_diagnostics": {
            "mean_character_ngram_f1": {
                order: mean(scores) if scores else 0.0
                for order, scores in lexical_scores.items()
            },
            "warning": (
                "Character n-gram overlap is only a lexical diagnostic. "
                "It does not measure meaning, factual correctness, helpfulness, or safety."
            ),
        },
        "generation_settings": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "seed": seed,
        },
        "examples": examples,
    }


def evaluate_checkpoint_file(
    checkpoint_path: str | Path,
    dialogue_path: str | Path,
    output_path: str | Path,
    **kwargs,
) -> dict[str, Any]:
    """Load a checkpoint and held-out JSONL dataset, then save a JSON report."""
    from .dialogue_data import load_dialogue_dataset
    from .transformer_language_model import TransformerLanguageModel

    model, tokenizer = TransformerLanguageModel.load_checkpoint(checkpoint_path)
    dialogues = load_dialogue_dataset(dialogue_path)
    report = evaluate_dialogue_checkpoint(model, tokenizer, dialogues, **kwargs)
    report["checkpoint_path"] = str(checkpoint_path)
    report["dialogue_path"] = str(dialogue_path)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report["report_path"] = str(destination)
    return report
