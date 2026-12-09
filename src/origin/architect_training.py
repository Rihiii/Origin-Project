"""End-to-end, review-gated training pipeline for Origin Architect."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_architect_from_reviewed_tasks(
    source_tasks_path: str | Path,
    work_dir: str | Path,
    checkpoint_path: str | Path,
    *,
    report_path: str | Path = "reports/architect_training_pipeline.json",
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
    benchmark_max_new_tokens: int = 256,
    benchmark_timeout_seconds: float = 5.0,
) -> dict[str, Any]:
    """Prepare, audit, train, and validate an Architect checkpoint.

    Training is refused unless every source task has explicit provenance and
    human review status 'reviewed'. The test split is never used for code
    benchmark-based model selection.
    """
    from .byte_bpe_tokenizer import ByteBPETokenizer
    from .code_dataset import (
        audit_code_task_splits,
        export_architect_dialogue_splits,
        prepare_code_task_splits,
    )
    from .code_tasks import load_code_tasks
    from .dialogue_data import (
        EOS_TOKEN,
        ROLE_PREFIX,
        iter_dialogue_dataset,
        iter_dialogue_samples,
    )
    from .prepared_dialogues import audit_prepared_dialogues
    from .torch_backend import train_torch_sft
    from .architect_benchmark import run_architect_torch_checkpoint_benchmark

    source = Path(source_tasks_path)
    if not source.is_file():
        raise FileNotFoundError(f"Architect source task file not found: {source}")
    work = Path(work_dir)
    split_dir = work / "task-splits"
    dialogue_dir = work / "dialogue-splits"
    work.mkdir(parents=True, exist_ok=True)

    split_report = prepare_code_task_splits(
        source, split_dir,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        seed=split_seed,
    )
    task_audit = audit_code_task_splits(split_dir)
    if not task_audit["ready_for_training_review"]:
        raise ValueError(
            "Architect training blocked by source review/provenance audit: "
            + "; ".join(task_audit["errors"] + task_audit["warnings"])
        )

    export_report = export_architect_dialogue_splits(split_dir, dialogue_dir)
    dialogue_audit = audit_prepared_dialogues(dialogue_dir)
    if not dialogue_audit["ready_for_training_review"]:
        raise ValueError(
            "Architect dialogue split audit failed: "
            + "; ".join(dialogue_audit["errors"])
        )

    def training_text_stream():
        for dialogue in iter_dialogue_dataset(dialogue_dir / "train.jsonl"):
            for message in dialogue["messages"]:
                yield ROLE_PREFIX[message["role"]] + message["content"] + (
                    "\\n" if message["role"] != "assistant" else ""
                )

    tokenizer = ByteBPETokenizer.from_stream(
        training_text_stream(), vocab_size=vocab_size, min_frequency=2
    )
    tokenizer.add_special_tokens([EOS_TOKEN])
    train_samples = iter_dialogue_samples(
        tokenizer, iter_dialogue_dataset(dialogue_dir / "train.jsonl"), context_size
    )
    validation_samples = iter_dialogue_samples(
        tokenizer, iter_dialogue_dataset(dialogue_dir / "validation.jsonl"), context_size
    )
    test_samples = iter_dialogue_samples(
        tokenizer, iter_dialogue_dataset(dialogue_dir / "test.jsonl"), context_size
    )

    training_report = train_torch_sft(
        train_samples,
        validation_samples,
        test_samples,
        tokenizer,
        checkpoint_path,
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
        resume_from=resume_from,
        quality_gate=True,
    )
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        raise RuntimeError("PyTorch trainer returned without writing a checkpoint")

    validation_tasks = load_code_tasks(split_dir / "validation.jsonl")
    benchmark = run_architect_torch_checkpoint_benchmark(
        validation_tasks,
        checkpoint,
        evaluation_split="validation",
        device=training_report["device"],
        max_new_tokens=benchmark_max_new_tokens,
        seed=training_seed,
        timeout_seconds=benchmark_timeout_seconds,
    )
    source_count = task_audit["splits"]["train"]["tasks"] + task_audit["splits"]["validation"]["tasks"] + task_audit["splits"]["test"]["tasks"]
    warnings = []
    if source_count < 100:
        warnings.append(
            "Fewer than 100 reviewed tasks: this is a pipeline smoke-scale dataset, "
            "not enough evidence for broad programming competence."
        )
    if training_report["model_config"]["context_size"] < 512:
        warnings.append(
            "Context size is below 512 tokens; longer software requirements may be truncated."
        )
    if not benchmark["summary"]["complete"]:
        warnings.append("Validation code benchmark is incomplete; Docker may be unavailable or generation returned empty source.")
    if not training_report["accepted"]:
        warnings.append(
            "The quality gate rejected all training epochs; the saved checkpoint is the baseline."
        )
    report = {
        "format": "origin-architect-training-pipeline",
        "version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": str(source),
            "sha256": _sha256(source),
            "reviewed_tasks": source_count,
        },
        "splits": {
            "directory": str(split_dir),
            "preparation": split_report,
            "audit": task_audit,
            "dialogue_export": export_report,
            "dialogue_audit": dialogue_audit,
        },
        "training_configuration": {
            "vocab_size": vocab_size,
            "context_size": context_size,
            "model_dimension": model_dimension,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "feed_forward_dimension": feed_forward_dimension,
            "dropout": dropout,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "gradient_clip": gradient_clip,
            "training_seed": training_seed,
            "device_requested": device,
            "num_workers": num_workers,
            "shuffle_buffer_size": shuffle_buffer_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "precision": precision,
            "resume_from": str(resume_from) if resume_from is not None else None,
        },
        "training": training_report,
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": _sha256(checkpoint),
            "accepted": bool(training_report["accepted"]),
            "specialist": "origin-architect",
            "resumed_from": str(resume_from) if resume_from is not None else None,
        },
        "validation_benchmark": benchmark,
        "warnings": warnings,
        "limitations": [
            "A passing training pipeline does not imply broad programming ability; dataset size and diversity matter.",
            "The code benchmark uses only the reviewed validation split; the test split remains held out.",
            "The PyTorch trainer computes teacher-forced test loss once after training; it does not use test loss for optimization.",
            "Generated source is evaluated in Docker; Docker daemon and host kernel remain trusted.",
            "Resume is supported only when checkpoint tokenizer, architecture, and model configuration match the current training run.",
            "The tokenizer is fitted only on the Architect training split.",
        ],
    }
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return report
