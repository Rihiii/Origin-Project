"""Train ORIGIN on persisted dialogue splits with assistant-only targets."""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TypeAlias

from .byte_bpe_tokenizer import ByteBPETokenizer
from .context_analysis import analyze_dialogue_context_coverage_streaming
from .experiment_registry import record_training_run
from .dialogue_data import (
    EOS_TOKEN,
    ROLE_PREFIX,
    iter_dialogue_dataset,
    iter_dialogue_samples,
)
from .prepared_dialogues import (
    audit_prepared_dialogues,
    verify_prepared_dialogue_artifacts,
)
from .training_gate import train_with_streaming_quality_gate
from .transformer_language_model import TransformerLanguageModel

Sample: TypeAlias = tuple[list[int], int]


def _streaming_sha256(path: Path) -> str:
    """Hash a split without loading the entire file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_positive_integer(value: object, name: str, minimum: int = 1) -> None:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _iter_training_texts(path: Path) -> Iterable[str]:
    """Yield tokenizer input for Train only, preserving assistant EOS boundaries."""
    for dialogue in iter_dialogue_dataset(path):
        for message in dialogue["messages"]:
            text = (
                ROLE_PREFIX[message["role"]]
                + message["content"]
                + ("\n" if message["role"] != "assistant" else "")
            )
            yield text
    # Keep every role prefix in the vocabulary, as the legacy list path did.
    yield from ROLE_PREFIX.values()


def _sample_factory(path: Path, tokenizer, context_size: int) -> Callable[[], Iterable[Sample]]:
    """Return a factory that reopens one prepared JSONL split per pass."""
    return lambda: iter_dialogue_samples(
        tokenizer,
        iter_dialogue_dataset(path),
        context_size,
    )


def _count_samples(factory: Callable[[], Iterable[Sample]]) -> int:
    """Count assistant-only targets with a streaming pass."""
    return sum(1 for _ in factory())


class _ReiterableSampleBatches:
    """Bounded-memory, reopenable mini-batches for assistant-only SFT targets."""

    def __init__(
        self,
        samples_factory: Callable[[], Iterable[Sample]],
        batch_size: int,
        *,
        shuffle_buffer_size: int = 0,
        seed: int = 42,
        epoch_offset: int = 0,
    ) -> None:
        if not callable(samples_factory):
            raise TypeError("samples_factory must be callable")
        _require_positive_integer(batch_size, "batch_size")
        if (
            not isinstance(shuffle_buffer_size, int)
            or isinstance(shuffle_buffer_size, bool)
            or shuffle_buffer_size < 0
        ):
            raise ValueError("shuffle_buffer_size must be a non-negative integer")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("seed must be an integer")
        if not isinstance(epoch_offset, int) or isinstance(epoch_offset, bool) or epoch_offset < 0:
            raise ValueError("epoch_offset must be a non-negative integer")
        self.samples_factory = samples_factory
        self.batch_size = batch_size
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        self.epoch_offset = epoch_offset
        self._next_epoch = 0

        first = iter(samples_factory())
        second = iter(samples_factory())
        if first is second:
            close = getattr(first, "close", None)
            if callable(close):
                close()
            raise ValueError("samples_factory must return a fresh iterable each time")
        for iterator in (first, second):
            close = getattr(iterator, "close", None)
            if callable(close):
                close()

    def _iter_samples(self, epoch: int) -> Iterable[Sample]:
        source = iter(self.samples_factory())
        if not self.shuffle_buffer_size:
            yield from source
            return

        # Each epoch gets a deterministic but distinct bounded shuffle. Using
        # seed + absolute epoch makes a resumed run continue the same order.
        rng = random.Random(self.seed + epoch)
        buffer: list[Sample] = []
        for sample in source:
            if len(buffer) < self.shuffle_buffer_size:
                buffer.append(sample)
                continue
            selected_index = rng.randrange(len(buffer))
            selected = buffer[selected_index]
            buffer[selected_index] = sample
            yield selected
        rng.shuffle(buffer)
        yield from buffer

    def __iter__(self):
        epoch = self.epoch_offset + self._next_epoch
        self._next_epoch += 1
        batch: list[Sample] = []
        for sample in self._iter_samples(epoch):
            batch.append(sample)
            if len(batch) >= self.batch_size:
                yield batch
                batch = []
        if batch:
            yield batch


def _audit_and_verify_split_directory(root: Path) -> tuple[dict, dict[str, str]]:
    """Audit and hash all splits without materializing dialogue records."""
    if (root / ".dialogue_split_in_progress").exists():
        raise ValueError(
            "dialogue split generation is incomplete; rerun prepare_dialogue_splits"
        )
    audit = audit_prepared_dialogues(root)
    if not audit["ready_for_training_review"]:
        raise ValueError(
            "prepared dialogue split audit failed: " + ", ".join(audit["errors"])
        )

    manifest_path = root / "dialogue_split_manifest.json"
    if manifest_path.is_file():
        verification = verify_prepared_dialogue_artifacts(root)
        if not verification["valid"]:
            raise ValueError(
                "prepared dialogue artifact verification failed: "
                + json.dumps(verification["mismatches"], ensure_ascii=False)
            )
        audit["artifact_verification"] = verification
    else:
        audit["artifact_verification"] = {
            "valid": None,
            "legacy_without_manifest": True,
            "mismatches": [],
        }

    split_hashes = {
        name: _streaming_sha256(root / f"{name}.jsonl")
        for name in ("train", "validation", "test")
    }
    verified_artifacts = audit.get("artifact_verification", {}).get("artifacts", {})
    if verified_artifacts:
        manifest_hashes = {
            name: verified_artifacts[name]["sha256"]
            for name in ("train", "validation", "test")
        }
        if manifest_hashes != split_hashes:
            raise RuntimeError(
                "dialogue split files changed while verifying; reload the prepared dataset"
            )
    return audit, split_hashes


def train_prepared_dialogues(
    split_dir: str | Path,
    checkpoint_path: str | Path,
    *,
    report_path: str | Path = "reports/dialogue_sft_run.json",
    seed: int = 42,
    vocab_size: int = 512,
    context_size: int = 128,
    model_dimension: int = 32,
    num_heads: int = 4,
    num_layers: int = 2,
    epochs: int = 2,
    batch_size: int = 8,
    learning_rate: float = 0.001,
    quality_gate: bool = True,
    resume_from: str | Path | None = None,
    audit_log_path: str | Path | None = "reports/training_audit.jsonl",
) -> dict:
    """Train prepared dialogue splits via bounded-memory streaming SFT.

    The tokenizer is fitted only from the Train JSONL. Assistant-target streams,
    mini-batches, validation, test, and context diagnostics all reopen the source
    files rather than retaining the three dialogue splits or token samples.
    """
    _require_positive_integer(vocab_size, "vocab_size", minimum=257)
    _require_positive_integer(context_size, "context_size")
    _require_positive_integer(model_dimension, "model_dimension")
    _require_positive_integer(num_heads, "num_heads")
    _require_positive_integer(num_layers, "num_layers")
    _require_positive_integer(epochs, "epochs")
    _require_positive_integer(batch_size, "batch_size")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if (
        not isinstance(learning_rate, (int, float))
        or isinstance(learning_rate, bool)
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("learning_rate must be a finite positive number")
    if not isinstance(quality_gate, bool):
        raise TypeError("quality_gate must be a boolean")

    root = Path(split_dir)
    audit, split_hashes = _audit_and_verify_split_directory(root)
    split_paths = {
        name: root / f"{name}.jsonl"
        for name in ("train", "validation", "test")
    }

    tokenizer = ByteBPETokenizer.from_stream(
        _iter_training_texts(split_paths["train"]),
        vocab_size=vocab_size,
        min_frequency=2,
    )
    # Register EOS before model construction so initial parameter shapes are final.
    tokenizer.add_special_tokens([EOS_TOKEN])

    resume_data_fingerprint_verified = False
    epochs_completed = 0
    if resume_from is not None:
        model, saved_tokenizer = TransformerLanguageModel.load_checkpoint(resume_from)
        saved_seed = model.training_metadata.get("seed")
        if not isinstance(saved_seed, int) or isinstance(saved_seed, bool):
            raise ValueError("resume checkpoint is missing valid training seed metadata")
        if saved_seed != seed:
            raise ValueError(
                "resume checkpoint seed does not match the requested training seed"
            )
        if "epochs_completed" not in model.training_metadata:
            raise ValueError(
                "resume checkpoint is missing epochs_completed metadata; "
                "start a new SFT run to establish a resumable baseline"
            )
        saved_config = model.training_metadata.get("training_config", {})
        if not isinstance(saved_config, dict):
            raise ValueError("resume checkpoint training_config metadata is invalid")
        requested_resume_config = {
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "quality_gate": quality_gate,
            "shuffle_buffer_size": batch_size * 8,
        }
        missing_config = sorted(set(requested_resume_config) - set(saved_config))
        if missing_config:
            raise ValueError(
                "resume checkpoint training_config is missing required fields: "
                + ", ".join(missing_config)
            )
        for name, requested_value in requested_resume_config.items():
            saved_value = saved_config[name]
            if saved_value != requested_value:
                raise ValueError(
                    f"resume checkpoint {name} does not match the requested training configuration"
                )
        epochs_completed = model.training_metadata.get("epochs_completed", 0)
        if (
            not isinstance(epochs_completed, int)
            or isinstance(epochs_completed, bool)
            or epochs_completed < 0
        ):
            raise ValueError("resume checkpoint epochs_completed metadata is invalid")
        saved_split_hashes = model.training_metadata.get("split_sha256")
        if (
            not isinstance(saved_split_hashes, dict)
            or set(saved_split_hashes) != {"train", "validation", "test"}
            or any(
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
                for value in saved_split_hashes.values()
            )
        ):
            raise ValueError(
                "resume checkpoint is missing complete Train / Validation / Test data fingerprints"
            )
        if saved_split_hashes != split_hashes:
            raise ValueError(
                "resume checkpoint data fingerprints do not match the current "
                "Train / Validation / Test splits"
            )
        resume_data_fingerprint_verified = True
        if saved_tokenizer.to_dict() != tokenizer.to_dict():
            raise ValueError(
                "resume checkpoint tokenizer does not match the current training split; "
                "use the original train split and tokenizer settings"
            )
        if (
            model.context_size != context_size
            or model.model_dimension != model_dimension
            or model.num_layers != num_layers
            or model.block.attention.num_heads != num_heads
        ):
            raise ValueError("resume checkpoint model dimensions do not match requested configuration")
        model.learning_rate = learning_rate
    else:
        model = TransformerLanguageModel(
            tokenizer.vocabulary_size,
            context_size=context_size,
            model_dimension=model_dimension,
            num_heads=num_heads,
            num_layers=num_layers,
            learning_rate=learning_rate,
            seed=seed,
        )

    model.training_metadata = {
        **model.training_metadata,
        "data_source": "prepared_dialogue_jsonl",
        "split_sha256": dict(split_hashes),
        "tokenizer_fit_split": "train",
        "seed": seed,
        "epochs_completed": epochs_completed,
        "training_config": {
            "vocab_size": vocab_size,
            "context_size": context_size,
            "model_dimension": model_dimension,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "quality_gate": quality_gate,
            "shuffle_buffer_size": batch_size * 8,
            "streaming": True,
        },
    }

    train_factory = _sample_factory(split_paths["train"], tokenizer, context_size)
    validation_factory = _sample_factory(split_paths["validation"], tokenizer, context_size)
    test_factory = _sample_factory(split_paths["test"], tokenizer, context_size)
    target_counts = {
        "train": _count_samples(train_factory),
        "validation": _count_samples(validation_factory),
        "test": _count_samples(test_factory),
    }
    if any(value <= 0 for value in target_counts.values()):
        raise ValueError("train, validation, and test must each contain assistant targets")

    train_batches = _ReiterableSampleBatches(
        train_factory,
        batch_size,
        shuffle_buffer_size=batch_size * 8,
        seed=seed,
        epoch_offset=epochs_completed,
    )

    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # Preserve a baseline on rejection; an accepted candidate atomically replaces it.
    model.save_checkpoint(checkpoint, tokenizer)

    if quality_gate:
        training = train_with_streaming_quality_gate(
            model,
            train_batches,
            validation_factory,
            epochs=epochs,
            learning_rate=learning_rate,
            optimizer="adam",
            max_gradient_norm=1.0,
            # Candidate publication is deferred until the final split hashes
            # have been rechecked after training, validation, test and diagnostics.
            checkpoint_path=None,
            tokenizer=tokenizer,
            audit_metadata={
                "split_sha256": split_hashes,
                "tokenizer_fit_split": "train",
                "streaming": True,
            },
        )
        accepted = bool(training["accepted"])
    else:
        baseline = model.evaluate(validation_factory())
        training_losses = model.train_streaming(
            train_batches,
            epochs=epochs,
            learning_rate=learning_rate,
            optimizer="adam",
            max_gradient_norm=1.0,
        )
        candidate = model.evaluate(validation_factory())
        training = {
            "accepted": True,
            "baseline_validation_loss": baseline["loss"],
            "candidate_validation_loss": candidate["loss"],
            "improvement": baseline["loss"] - candidate["loss"],
            "training_losses": training_losses,
            "checkpoint_saved": False,
        }
        training["checkpoint_saved"] = False
        accepted = True

    test_metrics = model.evaluate(test_factory())
    training.update({
        "train_dialogues": audit["splits"]["train"]["dialogues"],
        "validation_dialogues": audit["splits"]["validation"]["dialogues"],
        "test_dialogues": audit["splits"]["test"]["dialogues"],
        "train_target_tokens": target_counts["train"],
        "validation_target_tokens": target_counts["validation"],
        "test_target_tokens": target_counts["test"],
        "assistant_targets_only": True,
        "test_metrics": test_metrics,
        "metric_scope": "held_out_teacher_forced_next_token",
    })

    context_analysis = analyze_dialogue_context_coverage_streaming(
        tokenizer,
        iter_dialogue_dataset(split_paths["train"]),
        context_size,
    )
    final_split_hashes = {
        name: _streaming_sha256(split_paths[name])
        for name in ("train", "validation", "test")
    }
    if final_split_hashes != split_hashes:
        raise RuntimeError(
            "dialogue split files changed during training; candidate provenance is invalid"
        )

    # Publish only after every split remains byte-identical to the audited input.
    # If training was rejected, the baseline checkpoint written before training
    # remains untouched.
    if accepted:
        model.training_metadata["epochs_completed"] = epochs_completed + epochs
        model.save_checkpoint(checkpoint, tokenizer)
        training["checkpoint_saved"] = True
    else:
        training["checkpoint_saved"] = False

    report = {
        "format": "origin-dialogue-sft-report",
        "version": 1,
        "data_source": "prepared_dialogue_jsonl",
        "split_dir": str(split_dir),
        "split_audit": audit,
        "split_counts": {
            name: audit["splits"][name]["dialogues"]
            for name in ("train", "validation", "test")
        },
        "split_sha256": split_hashes,
        "tokenizer_fit_split": "train",
        "resume_data_fingerprint_verified": resume_data_fingerprint_verified,
        "tokenizer_vocabulary_size": tokenizer.vocabulary_size,
        "assistant_targets_only": True,
        "model_config": {
            "context_size": context_size,
            "model_dimension": model_dimension,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "quality_gate": quality_gate,
            "resume_from": str(resume_from) if resume_from is not None else None,
            "streaming": True,
        },
        "context_coverage": context_analysis,
        "training": training,
        "checkpoint": str(checkpoint),
        "resume_from": str(resume_from) if resume_from is not None else None,
        "checkpoint_kind": "candidate" if accepted else "baseline_after_rejected_update",
        "limitations": [
            "Validation and test conversations are not used to fit the tokenizer.",
            "The held-out test split is evaluated after training and must not be used for tuning.",
            "Teacher-forced next-token loss does not establish factuality, reasoning, safety or conversational quality.",
            "This small from-scratch model may still produce incoherent Japanese; human review is required.",
            "Only data with appropriate rights, consent and privacy review should be used.",
            "Training audit logs retain split SHA-256 fingerprints; individual training-text hashes are omitted to keep the audit path bounded-memory.",
        ],
    }
    if audit_log_path is not None:
        audit_result = {
            **training,
            "accepted": accepted,
            "checkpoint_saved": bool(training.get("checkpoint_saved", False)),
        }
        report["audit_record"] = record_training_run(
            audit_log_path,
            audit_result,
            metadata={
                "split_sha256": split_hashes,
                "model_config": report["model_config"],
                "checkpoint": str(checkpoint),
                "resume_from": str(resume_from) if resume_from is not None else None,
            },
            documents=None,
        )
    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
