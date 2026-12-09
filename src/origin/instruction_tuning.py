"""Instruction/answer fine-tuning utilities for ORIGIN.

This module creates teacher-forced next-token examples for answer spans only.
It does not add a separate encoder-decoder or guarantee instruction following.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

from .generation import generate_text
from .tokenizer import TokenizerProtocol


def format_instruction_prompt(instruction: str, input_text: str = "") -> str:
    """Return ORIGIN's stable instruction prompt format."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")
    if not isinstance(input_text, str):
        raise TypeError("input_text must be a string")
    prompt = "### 指示:\n" + instruction.strip()
    if input_text.strip():
        prompt += "\n### 入力:\n" + input_text.strip()
    return prompt + "\n### 回答:\n"


def _read_example(example: Mapping) -> tuple[str, str, str]:
    if not isinstance(example, Mapping):
        raise TypeError("each instruction example must be a mapping")
    instruction = example.get("instruction", example.get("question"))
    answer = example.get("output", example.get("answer"))
    extra_input = example.get("input", "")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("each example needs a non-empty instruction or question")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("each example needs a non-empty output or answer")
    if not isinstance(extra_input, str):
        raise TypeError("example input must be a string")
    return instruction, extra_input, answer


def create_instruction_samples(
    tokenizer: TokenizerProtocol,
    examples: Iterable[Mapping],
    context_size: int,
) -> list[tuple[list[int], int]]:
    """Create next-token samples for answer tokens only, never prompt tokens.

    Each context contains the end of the formatted prompt and any preceding
    answer tokens. Contexts are left-padded with UNK ID 0 to the model's fixed
    context size. Build the tokenizer from training examples only.
    """
    if not callable(getattr(tokenizer, "encode", None)):
        raise TypeError("tokenizer must provide encode(text)")
    if not isinstance(context_size, int) or isinstance(context_size, bool) or context_size <= 0:
        raise ValueError("context_size must be a positive integer")
    if examples is None:
        raise TypeError("examples must be iterable")

    samples: list[tuple[list[int], int]] = []
    found = False
    for example in examples:
        found = True
        instruction, extra_input, answer = _read_example(example)
        prompt_ids = tokenizer.encode(format_instruction_prompt(instruction, extra_input))
        answer_ids = tokenizer.encode(answer.strip())
        if not answer_ids:
            raise ValueError("answer must encode to at least one token")
        for answer_index, target in enumerate(answer_ids):
            prefix = prompt_ids + answer_ids[:answer_index]
            context = prefix[-context_size:]
            context = [0] * (context_size - len(context)) + context
            samples.append((context, target))
    if not found:
        raise ValueError("instruction examples must not be empty")
    return samples


def train_instructions(
    model,
    tokenizer: TokenizerProtocol,
    examples: Iterable[Mapping],
    *,
    epochs: int = 10,
    learning_rate: float | None = None,
    batch_size: int = 16,
    optimizer: str = "adam",
    max_gradient_norm: float | None = 1.0,
) -> dict:
    """Fine-tune the existing causal LM on answer-token targets."""
    if tokenizer.vocabulary_size != model.vocabulary_size:
        raise ValueError("tokenizer vocabulary size must match the model")
    samples = create_instruction_samples(tokenizer, examples, model.context_size)
    history = model.train(
        samples, epochs=epochs, learning_rate=learning_rate,
        batch_size=batch_size, optimizer=optimizer,
        max_gradient_norm=max_gradient_norm,
    )
    return {
        "history": history,
        "training_samples": len(samples),
        "answer_tokens_only": True,
        "final_training_loss": history[-1],
    }


def generate_instruction_response(
    model,
    tokenizer: TokenizerProtocol,
    instruction: str,
    *,
    input_text: str = "",
    max_new_tokens: int = 80,
    temperature: float = 0.7,
    top_k: int | None = None,
    seed: int | None = None,
) -> dict:
    """Generate a continuation after the formatted instruction prompt."""
    prompt = format_instruction_prompt(instruction, input_text)
    answer_with_prompt = generate_text(
        model, tokenizer, prompt, max_new_tokens=max_new_tokens,
        temperature=temperature, top_k=top_k, seed=seed,
    )
    return {
        "prompt": prompt,
        "answer": answer_with_prompt[len(prompt):],
        "generated_text": answer_with_prompt,
    }


def evaluate_instruction_model(
    model,
    tokenizer: TokenizerProtocol,
    examples: Iterable[Mapping],
) -> dict:
    """Measure teacher-forced loss/accuracy on held-out answer tokens."""
    samples = create_instruction_samples(tokenizer, examples, model.context_size)
    metrics = model.evaluate(samples)
    return {
        **metrics,
        "answer_tokens_only": True,
        "metric_scope": "teacher_forced_next_token",
    }
