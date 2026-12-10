"""Audited adapter from human-approved reasoning feedback to dialogue SFT splits.

Only reviewed reference answers become assistant targets. The adapter rejects
unreviewed records, malformed provenance, duplicate IDs/prompts, and overlap
with caller-supplied held-out prompts before creating deterministic splits.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from collections.abc import Iterable, Mapping
from typing import Any

from .prepared_dialogues import prepare_dialogue_splits

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _prompt_fingerprint(prompt: str) -> str:
    return hashlib.sha256(_normalize(prompt).encode("utf-8")).hexdigest()


def load_approved_feedback_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load JSONL and reject malformed rows with their line numbers."""
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on line {line_number}") from error
            if not isinstance(row, Mapping):
                raise ValueError(f"record on line {line_number} must be an object")
            records.append(dict(row))
    if not records:
        raise ValueError("approved feedback dataset must not be empty")
    return records


def prepare_reasoning_feedback_dialogues(
    records: Iterable[Mapping[str, Any]],
    output_dir: str | Path,
    *,
    protected_prompts: Iterable[str] = (),
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Audit reviewed records and write train/validation/test dialogue JSONL.

    protected_prompts should contain prompts from benchmark validation or test
    sets that must remain untouched. Exact normalized prompt overlap is
    rejected before split generation. This does not detect paraphrase leakage.
    """
    protected = set()
    for index, prompt in enumerate(protected_prompts):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"protected prompt {index} must be non-empty text")
        protected.add(_prompt_fingerprint(prompt))

    seen_ids: set[str] = set()
    seen_prompts: dict[str, str] = {}
    dialogues = []
    provenance_hashes: set[str] = set()
    for index, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise TypeError(f"feedback record {index} must be an object")
        feedback_id = row.get("id")
        prompt = row.get("prompt")
        answer = row.get("expected_answer")
        category = row.get("category")
        difficulty = row.get("difficulty")
        source_task_id = row.get("source_task_id")
        source_hash = row.get("source_task_set_sha256")
        reviewer = row.get("reviewed_by")
        evidence = row.get("review_evidence")

        if not isinstance(feedback_id, str) or not feedback_id.strip():
            raise ValueError(f"feedback record {index} has no valid id")
        if feedback_id in seen_ids:
            raise ValueError(f"duplicate feedback id: {feedback_id}")
        seen_ids.add(feedback_id)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"feedback record {index} has no valid prompt")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"feedback record {index} has no reviewed answer")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"feedback record {index} has no category")
        if not isinstance(difficulty, str) or not difficulty.strip():
            raise ValueError(f"feedback record {index} has no difficulty")
        if not isinstance(source_task_id, str) or not source_task_id.strip():
            raise ValueError(f"feedback record {index} has no source task id")
        if not isinstance(source_hash, str) or not _SHA256.fullmatch(source_hash):
            raise ValueError(f"feedback record {index} has invalid source task-set SHA-256")
        if not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError(f"feedback record {index} has no reviewer")
        if not isinstance(evidence, str) or len(evidence.strip()) < 12:
            raise ValueError(f"feedback record {index} has insufficient review evidence")

        prompt_hash = _prompt_fingerprint(prompt)
        if prompt_hash in protected:
            raise ValueError(f"held-out prompt leakage detected for feedback id: {feedback_id}")
        previous_target = seen_prompts.get(prompt_hash)
        if previous_target is not None:
            if previous_target != _normalize(answer):
                raise ValueError("same normalized prompt has conflicting reviewed targets")
            raise ValueError("duplicate normalized prompt in approved feedback")
        seen_prompts[prompt_hash] = _normalize(answer)
        provenance_hashes.add(source_hash)

        # Build a fresh record: untrusted extra fields, including model_answer,
        # never enter the training dialogue.
        dialogues.append({
            "messages": [
                {"role": "user", "content": prompt.strip()},
                {"role": "assistant", "content": answer.strip()},
            ]
        })

    if len(dialogues) < 3:
        raise ValueError("at least three unique approved feedback records are required")

    source_path = _write_temp_jsonl(dialogues, output_dir)
    split_report = prepare_dialogue_splits(
        source_path,
        Path(output_dir) / "splits",
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        seed=seed,
    )
    return {
        "format": "origin-reviewed-reasoning-dialogue-dataset",
        "version": 1,
        "records_accepted": len(dialogues),
        "feedback_ids_sha256": hashlib.sha256(
            "\n".join(sorted(seen_ids)).encode("utf-8")
        ).hexdigest(),
        "source_task_set_sha256": sorted(provenance_hashes),
        "protected_prompt_count": len(protected),
        "split_report": split_report,
        "output_directory": str(Path(output_dir) / "splits"),
        "policy": [
            "Only human-reviewed expected_answer values become assistant targets.",
            "Model-generated answers and unknown source fields are discarded.",
            "Exact normalized prompt overlap with protected prompts is rejected.",
            "Train/validation/test are separated at whole-dialogue level.",
        ],
        "limitations": [
            "Exact prompt matching does not detect paraphrases or semantic leakage.",
            "Reviewer identity and evidence are recorded but are not cryptographically authenticated.",
            "This prepares data only; it does not start training or modify model weights.",
        ],
    }


def _write_temp_jsonl(dialogues: list[dict[str, Any]], output_dir: str | Path) -> Path:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / ".reviewed-dialogues-source.jsonl"
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for dialogue in dialogues:
            handle.write(json.dumps(dialogue, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)
    return path
