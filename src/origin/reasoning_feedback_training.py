"""Quality-gated PyTorch SFT training for human-approved reasoning feedback."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .reasoning_feedback_dataset import prepare_reasoning_feedback_dialogues


def train_reviewed_reasoning_feedback(
    records,
    output_dir: str | Path,
    checkpoint_path: str | Path,
    *,
    protected_prompts=(),
    report_path: str | Path | None = None,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    split_seed: int = 42,
    vocab_size: int = 512,
    context_size: int = 256,
    model_dimension: int = 128,
    num_heads: int = 4,
    num_layers: int = 4,
    feed_forward_dimension: int | None = None,
    dropout: float = 0.0,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 0.0003,
    weight_decay: float = 0.01,
    gradient_clip: float = 1.0,
    training_seed: int = 42,
    device: str = "auto",
    num_workers: int = 0,
    shuffle_buffer_size: int = 65536,
    gradient_accumulation_steps: int = 1,
    precision: str = "auto",
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """Train a candidate checkpoint; publish it only if validation loss improves.

    Existing destination checkpoints are never overwritten. Training happens in
    a temporary sibling file. A rejected candidate is discarded, preserving both
    an existing baseline and any resume source checkpoint.
    """
    destination = Path(checkpoint_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing checkpoint: {destination}")
    resume = Path(resume_from) if resume_from is not None else None
    if resume is not None:
        if not resume.is_file():
            raise FileNotFoundError(f"resume checkpoint not found: {resume}")
        if resume.resolve() == destination.resolve():
            raise ValueError("output checkpoint must differ from resume checkpoint")

    work = Path(output_dir)
    work.mkdir(parents=True, exist_ok=True)
    split_dir = work / "splits"
    dataset_report = prepare_reasoning_feedback_dialogues(
        records,
        work / "dataset",
        protected_prompts=protected_prompts,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        seed=split_seed,
    )

    from .byte_bpe_tokenizer import ByteBPETokenizer
    from .dialogue_data import EOS_TOKEN, ROLE_PREFIX, iter_dialogue_dataset, iter_dialogue_samples
    from .torch_backend import train_torch_sft

    # The adapter writes splits/ beneath its output directory.
    split_dir = Path(dataset_report["output_directory"])
    def training_text_stream():
        for dialogue in iter_dialogue_dataset(split_dir / "train.jsonl"):
            for message in dialogue["messages"]:
                yield ROLE_PREFIX[message["role"]] + message["content"] + (
                    "\\n" if message["role"] != "assistant" else ""
                )

    if resume is not None:
        # Fine-tuning must retain the exact tokenizer embedded in the source
        # checkpoint; byte-level fallback still supports unseen UTF-8 text.
        from .torch_backend import load_torch_checkpoint
        _, tokenizer = load_torch_checkpoint(resume, device="cpu")
        tokenizer_source = "resume_checkpoint"
    else:
        tokenizer = ByteBPETokenizer.from_stream(
            training_text_stream(), vocab_size=vocab_size, min_frequency=2
        )
        tokenizer.add_special_tokens([EOS_TOKEN])
        tokenizer_source = "train_split"
    train_samples = iter_dialogue_samples(
        tokenizer, iter_dialogue_dataset(split_dir / "train.jsonl"), context_size
    )
    validation_samples = iter_dialogue_samples(
        tokenizer, iter_dialogue_dataset(split_dir / "validation.jsonl"), context_size
    )
    test_samples = iter_dialogue_samples(
        tokenizer, iter_dialogue_dataset(split_dir / "test.jsonl"), context_size
    )

    temporary_checkpoint = destination.with_name(
        f".{destination.name}.candidate-{os.getpid()}.tmp"
    )
    if temporary_checkpoint.exists():
        temporary_checkpoint.unlink()
    try:
        training = train_torch_sft(
            train_samples,
            validation_samples,
            test_samples,
            tokenizer,
            temporary_checkpoint,
            context_size=context_size,
            model_dimension=model_dimension,
            num_heads=num_heads,
            num_layers=num_layers,
            feed_forward_dimension=feed_forward_dimension,
            dropout=dropout,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            gradient_clip=gradient_clip,
            seed=training_seed,
            device=device,
            num_workers=num_workers,
            shuffle_buffer_size=shuffle_buffer_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            precision=precision,
            resume_from=resume,
            quality_gate=True,
        )
        if not temporary_checkpoint.is_file():
            raise RuntimeError("PyTorch trainer did not produce its candidate checkpoint")
        accepted = bool(training.get("accepted"))
        if accepted:
            # Hard-link-free atomic rename within the same filesystem.
            if destination.exists():
                raise FileExistsError(f"checkpoint appeared during training: {destination}")
            # os.link creates the destination atomically and fails if it exists;
            # unlike replace(), it cannot clobber a checkpoint created concurrently.
            os.link(temporary_checkpoint, destination)
            temporary_checkpoint.unlink()
        candidate_hash = _sha256(destination if accepted else temporary_checkpoint)
        report = {
            "format": "origin-reviewed-reasoning-feedback-training",
            "version": 1,
            "dataset": dataset_report,
            "training_backend": "pytorch",
            "tokenizer_fit_source": tokenizer_source,
            "training": training,
            "checkpoint": {
                "path": str(destination) if accepted else None,
                "sha256": candidate_hash,
                "accepted": accepted,
                "resume_source": str(resume) if resume is not None else None,
                "published": accepted,
            },
            "policy": [
                "Only reviewed reference answers were used as assistant targets.",
                "Tokenizer was fitted on the train split only.",
                "Validation loss controls checkpoint acceptance; test samples are evaluated after training only.",
                "Rejected candidates are discarded and existing checkpoints are not overwritten.",
            ],
            "limitations": [
                "Teacher-forced next-token loss does not prove reasoning correctness or answer quality.",
                "Exact prompt matching does not detect paraphrase or semantic leakage.",
                "A small feedback dataset can overfit and is not evidence of broad intelligence improvement.",
                "The test split must remain untouched for final independent evaluation.",
            ],
        }
        if report_path is not None:
            report_file = Path(report_path)
            report_file.parent.mkdir(parents=True, exist_ok=True)
            temporary_report = report_file.with_suffix(report_file.suffix + ".tmp")
            temporary_report.write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\\n",
                encoding="utf-8",
            )
            temporary_report.replace(report_file)
        return report
    finally:
        try:
            temporary_checkpoint.unlink()
        except FileNotFoundError:
            pass


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
