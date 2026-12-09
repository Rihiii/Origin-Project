"""Reproducible multi-profile generation benchmark for ORIGIN checkpoints.

Lexical and repetition metrics are diagnostics only; they do not measure meaning,
factuality, helpfulness, or naturalness.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from .dialogue_data import format_dialogue_prompt, load_dialogue_dataset, validate_dialogues
from .generation import compare_generation_to_references, evaluate_generation, generate_text
from .transformer_language_model import TransformerLanguageModel


DEFAULT_PROFILES = (
    {"name": "greedy", "temperature": 0.0, "top_k": None, "repetition_penalty": 1.0, "repetition_window": 0},
    {"name": "balanced", "temperature": 0.7, "top_k": 20, "repetition_penalty": 1.1, "repetition_window": 48},
    {"name": "creative", "temperature": 0.9, "top_k": 40, "repetition_penalty": 1.05, "repetition_window": 32},
)


def _validate_profiles(profiles) -> list[dict[str, Any]]:
    if not isinstance(profiles, (list, tuple)) or not profiles:
        raise ValueError("profiles must be a non-empty list or tuple")
    normalized = []
    names = set()
    for profile in profiles:
        if not isinstance(profile, dict):
            raise TypeError("each profile must be a dictionary")
        name = profile.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("profile names must be non-empty and unique")
        temperature = profile.get("temperature", 0.0)
        top_k = profile.get("top_k")
        penalty = profile.get("repetition_penalty", 1.0)
        window = profile.get("repetition_window", 0)
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature < 0:
            raise ValueError(f"invalid temperature in profile {name}")
        if top_k is not None and (not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0):
            raise ValueError(f"invalid top_k in profile {name}")
        if isinstance(penalty, bool) or not isinstance(penalty, (int, float)) or penalty < 1:
            raise ValueError(f"invalid repetition_penalty in profile {name}")
        if not isinstance(window, int) or isinstance(window, bool) or window < 0:
            raise ValueError(f"invalid repetition_window in profile {name}")
        names.add(name)
        normalized.append({
            "name": name, "temperature": float(temperature), "top_k": top_k,
            "repetition_penalty": float(penalty), "repetition_window": window,
        })
    return normalized


def benchmark_generation_profiles(
    model,
    tokenizer,
    dialogues,
    *,
    profiles=DEFAULT_PROFILES,
    max_new_tokens: int = 96,
    seed: int = 42,
) -> dict[str, Any]:
    """Run identical held-out prompts through several decoding profiles."""
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")
    records = validate_dialogues(dialogues)
    if tokenizer.vocabulary_size != model.vocabulary_size:
        raise ValueError("checkpoint model and tokenizer vocabulary sizes do not match")
    configs = _validate_profiles(profiles)

    results = []
    for profile in configs:
        examples = []
        metric_rows = []
        for index, dialogue in enumerate(records):
            messages = dialogue["messages"]
            prompt = format_dialogue_prompt(messages[:-1], include_final_assistant_prefix=True)
            reference = messages[-1]["content"]
            started = perf_counter()
            combined = generate_text(
                model, tokenizer, prompt, max_new_tokens=max_new_tokens,
                temperature=profile["temperature"], top_k=profile["top_k"],
                seed=seed + index, stop_on_eos=True,
                repetition_penalty=profile["repetition_penalty"],
                repetition_window=profile["repetition_window"],
            )
            elapsed = perf_counter() - started
            generated = combined[len(prompt):].strip()
            diagnostics = evaluate_generation(generated)
            lexical = compare_generation_to_references(generated, [reference])
            row = {
                **diagnostics,
                "elapsed_seconds": elapsed,
                "reference_ngram_f1": lexical["ngram_f1"],
            }
            metric_rows.append(row)
            examples.append({
                "prompt": prompt,
                "reference": reference,
                "generated": generated,
                "metrics": row,
            })

        numeric_keys = (
            "characters", "distinct_1", "distinct_2", "distinct_3",
            "repetition_rate", "repetition_rate_2", "repetition_rate_3",
            "replacement_rate", "longest_repeated_character_run", "elapsed_seconds",
        )
        averages = {
            key: mean(float(row[key]) for row in metric_rows)
            for key in numeric_keys
        }
        averages["reference_ngram_f1"] = {
            order: mean(row["reference_ngram_f1"][order] for row in metric_rows)
            for order in ("1", "2", "3")
        }
        results.append({"profile": profile, "averages": averages, "examples": examples})

    return {
        "format": "origin-generation-profile-benchmark",
        "version": 1,
        "scope": "held_out_dialogues_only",
        "dialogues": len(records),
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "profiles": results,
        "limitations": [
            "Character n-gram overlap is a lexical diagnostic, not a measure of semantic correctness.",
            "Distinct-n and repetition rates do not establish naturalness or helpfulness.",
            "Elapsed time depends on hardware and system load; compare profiles on the same machine.",
            "Human review is required to judge relevance, factuality, grammar, and safety.",
        ],
    }


def benchmark_checkpoint_file(
    checkpoint_path: str | Path,
    dialogue_path: str | Path,
    output_path: str | Path,
    **kwargs,
) -> dict[str, Any]:
    """Load a checkpoint and held-out JSONL dataset, then save a benchmark report."""
    model, tokenizer = TransformerLanguageModel.load_checkpoint(checkpoint_path)
    dialogues = load_dialogue_dataset(dialogue_path)
    report = benchmark_generation_profiles(model, tokenizer, dialogues, **kwargs)
    report["checkpoint_path"] = str(checkpoint_path)
    report["dialogue_path"] = str(dialogue_path)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["report_path"] = str(destination)
    return report
