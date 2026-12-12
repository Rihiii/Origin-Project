"""Compare deterministic and sampled text generation for an experimental checkpoint.

The report is deliberately not a semantic quality score or approval decision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable
from collections import Counter
from difflib import SequenceMatcher

from src.origin.dialogue_data import format_dialogue_prompt, iter_dialogue_dataset


def _reference_character_similarity(reference: str, generated: str) -> float:
    """Measure character-level surface overlap; this is not a semantic metric."""
    return SequenceMatcher(None, reference, generated, autojunk=False).ratio()


def _mean_reference_similarity(examples: list[dict[str, Any]]) -> float:
    if not examples:
        return 0.0
    return sum(
        _reference_character_similarity(
            str(item.get("reference_answer", "")),
            str(item.get("generated_answer", "")),
        )
        for item in examples
    ) / len(examples)


def _generation_health(examples: list[dict[str, Any]]) -> dict[str, Any]:
    """Detect obvious token/character collapse without claiming semantic quality."""
    outputs = [str(item.get("generated_answer", "")) for item in examples]
    nonempty = [value for value in outputs if value.strip()]
    char_ratios = []
    distinct_ratios = []
    for value in nonempty:
        counts = Counter(value)
        char_ratios.append(max(counts.values()) / len(value))
        distinct_ratios.append(len(counts) / len(value))
    identical_ratio = (
        max(Counter(nonempty).values()) / len(nonempty) if nonempty else 1.0
    )
    mean_max_char_ratio = sum(char_ratios) / len(char_ratios) if char_ratios else 1.0
    mean_distinct_ratio = sum(distinct_ratios) / len(distinct_ratios) if distinct_ratios else 0.0
    collapsed = (
        not nonempty
        or mean_max_char_ratio >= 0.55
        or mean_distinct_ratio <= 0.30
        or (len(nonempty) >= 2 and identical_ratio >= 0.75)
    )
    return {
        "status": "collapsed" if collapsed else "not_obviously_collapsed",
        "mean_max_character_frequency_ratio": mean_max_char_ratio,
        "mean_distinct_character_ratio": mean_distinct_ratio,
        "most_common_output_ratio": identical_ratio,
        "warnings": ([
            "Obvious generation collapse detected; do not use this checkpoint for chat."
        ] if collapsed else []),
        "limitations": [
            "This heuristic detects obvious repetition only.",
            "Passing does not establish semantic correctness, helpfulness, safety, or fluent Japanese.",
        ],
    }


def _generate_examples(
    dialogues: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    text_generator: Callable[..., Any],
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    seed_offset: int = 42,
) -> list[dict[str, Any]]:
    examples = []
    for index, dialogue in enumerate(dialogues):
        messages = dialogue["messages"]
        prompt = format_dialogue_prompt(messages[:-1], include_final_assistant_prefix=True)
        generated = "".join(text_generator(
            model, tokenizer, prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=seed_offset + index,
        ))
        examples.append({
            "index": index,
            "prompt": messages[-2]["content"],
            "reference_answer": messages[-1]["content"],
            "generated_answer": generated,
            "generated_characters": len(generated),
            "reference_character_similarity": _reference_character_similarity(
                messages[-1]["content"], generated
            ),
            "empty_generation": not bool(generated.strip()),
        })
    return examples


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    split_path: str | Path,
    output_path: str | Path,
    *,
    max_prompts: int = 16,
    max_new_tokens: int = 64,
    device: str = "cpu",
    model_loader: Callable[..., Any] | None = None,
    text_generator: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    if isinstance(max_prompts, bool) or not isinstance(max_prompts, int) or not 1 <= max_prompts <= 32:
        raise ValueError("max_prompts must be between 1 and 32")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 128:
        raise ValueError("max_new_tokens must be between 1 and 128")
    checkpoint = Path(checkpoint_path)
    split = Path(split_path)
    if not checkpoint.is_file() or not split.is_file():
        raise FileNotFoundError("checkpoint and held-out split must both exist")
    if model_loader is None:
        from src.origin.torch_backend import load_torch_checkpoint
        model_loader = load_torch_checkpoint
    if text_generator is None:
        from src.origin.torch_backend import iter_generate_torch_text
        text_generator = iter_generate_torch_text

    model, tokenizer = model_loader(str(checkpoint), device=device)
    dialogues = list(iter_dialogue_dataset(split))[:max_prompts]
    if not dialogues:
        raise ValueError("held-out dialogue split is empty")

    # Greedy decoding is useful as a reproducible baseline but often repeats.
    greedy_examples = _generate_examples(
        dialogues, model, tokenizer, text_generator,
        max_new_tokens=max_new_tokens, temperature=0.0, top_k=1,
    )
    # Sampling provides a controlled comparison; it is not assumed to be better.
    sampled_examples = _generate_examples(
        dialogues, model, tokenizer, text_generator,
        max_new_tokens=max_new_tokens, temperature=0.7, top_k=40,
    )
    generation_health = _generation_health(greedy_examples)
    sampling_health = _generation_health(sampled_examples)
    report = {
        "format": "origin-architect-torch-dialogue-diagnostic",
        "version": 2,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "held_out_split_sha256": hashlib.sha256(split.read_bytes()).hexdigest(),
        "device": device,
        "prompts_evaluated": len(greedy_examples),
        "max_new_tokens": max_new_tokens,
        "generation_strategies": {
            "greedy": {"temperature": 0.0, "top_k": 1},
            "sampling": {"temperature": 0.7, "top_k": 40},
        },
        "empty_generations": sum(item["empty_generation"] for item in greedy_examples),
        "mean_generated_characters": (
            sum(item["generated_characters"] for item in greedy_examples) / len(greedy_examples)
        ),
        "examples": greedy_examples,
        "generation_health": generation_health,
        "sampling_examples": sampled_examples,
        "sampling_generation_health": sampling_health,
        "reference_similarity_diagnostic": {
            "metric": "difflib.SequenceMatcher.ratio over Unicode characters",
            "greedy_mean": _mean_reference_similarity(greedy_examples),
            "sampling_mean": _mean_reference_similarity(sampled_examples),
            "interpretation": "Surface-form overlap only; not semantic correctness, factuality, usefulness, safety, or Japanese fluency.",
        },
        "candidate_not_obviously_collapsed": (
            generation_health["status"] == "not_obviously_collapsed"
            and sampling_health["status"] == "not_obviously_collapsed"
        ),
        "evaluation_classification": "experimental_diagnostic_only",
        "semantic_quality_score": None,
        "human_review_required": True,
        "automatic_quality_approval": False,
        "production_ready": False,
        "limitations": [
            "The held-out prompts come from the same synthetic draft corpus family.",
            "Greedy and sampled decoding are compared, but neither is automatically judged for factuality, usefulness, safety, or Japanese fluency.",
            "Sampling diversity is not evidence of answer quality.",
            "This report does not establish programming pass rate or general reasoning ability.",
            "Do not use this diagnostic to promote or deploy a checkpoint.",
        ],
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", default="reports/architect-experimental-generation.json")
    parser.add_argument("--max-prompts", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    report = evaluate_checkpoint(
        args.checkpoint, args.split, args.output,
        max_prompts=args.max_prompts,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
    )
    print(json.dumps({
        "prompts_evaluated": report["prompts_evaluated"],
        "empty_generations": report["empty_generations"],
        "mean_generated_characters": report["mean_generated_characters"],
        "checkpoint_sha256": report["checkpoint_sha256"],
        "evaluation_classification": report["evaluation_classification"],
        "production_ready": report["production_ready"],
        "greedy_generation_health": report["generation_health"],
        "sampling_generation_health": report["sampling_generation_health"],
        "reference_similarity_diagnostic": report["reference_similarity_diagnostic"],
        "candidate_not_obviously_collapsed": report["candidate_not_obviously_collapsed"],
        "report": args.output,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
