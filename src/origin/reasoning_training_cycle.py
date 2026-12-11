"""Train and re-evaluate ORIGIN on human-approved reasoning feedback.

This is the end-to-end bridge between reviewed corrections, PyTorch fine-tuning,
frozen reasoning benchmarks, and the promotion gate. It never overwrites the
baseline checkpoint or activates candidate weights.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from .reasoning_benchmark import run_reasoning_benchmark, validate_reasoning_tasks, compare_reasoning_benchmarks
from .reasoning_feedback import collect_approved_reasoning_feedback
from .reasoning_promotion import evaluate_reasoning_checkpoint_promotion
from .reasoning_feedback_training import train_reviewed_reasoning_feedback


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_approved_feedback(feedback_items):
    """Accept either reviewed queue items or the canonical approved JSONL rows."""
    items = list(feedback_items)
    if not items:
        raise ValueError("approved reasoning feedback must not be empty")
    if all(isinstance(item, Mapping) and "status" in item for item in items):
        return collect_approved_reasoning_feedback(items)
    if any(isinstance(item, Mapping) and "status" in item for item in items):
        raise ValueError("do not mix review-queue items and canonical approved JSONL rows")
    required = {
        "id", "prompt", "category", "difficulty", "expected_answer",
        "source_task_id", "source_task_set_sha256", "reviewed_by", "review_evidence",
    }
    normalized = []
    seen = set()
    for index, item in enumerate(items):
        if not isinstance(item, Mapping) or not required.issubset(item):
            raise ValueError(f"canonical approved feedback row {index} is missing required provenance")
        row = dict(item)
        if not isinstance(row["id"], str) or not row["id"].strip() or row["id"] in seen:
            raise ValueError(f"canonical approved feedback row {index} has an invalid or duplicate id")
        seen.add(row["id"])
        if not isinstance(row["expected_answer"], str) or not row["expected_answer"].strip():
            raise ValueError(f"canonical approved feedback row {index} has no reviewed answer")
        if not isinstance(row["reviewed_by"], str) or not row["reviewed_by"].strip():
            raise ValueError(f"canonical approved feedback row {index} has no reviewer")
        if not isinstance(row["review_evidence"], str) or len(row["review_evidence"].strip()) < 12:
            raise ValueError(f"canonical approved feedback row {index} has insufficient review evidence")
        if (not isinstance(row["source_task_set_sha256"], str)
                or len(row["source_task_set_sha256"]) != 64
                or any(char not in "0123456789abcdef" for char in row["source_task_set_sha256"])):
            raise ValueError(f"canonical approved feedback row {index} has invalid source provenance")
        normalized.append(row)
    return normalized


def _checkpoint_solver_factory(checkpoint_path, *, device, max_new_tokens):
    """Load the exact checkpoint and return deterministic ORIGIN text inference."""
    from .dialogue_data import format_dialogue_prompt
    from .torch_backend import generate_torch_text, load_torch_checkpoint

    model, tokenizer = load_torch_checkpoint(checkpoint_path, device=device)

    def solve(task):
        prompt = format_dialogue_prompt(
            [{"role": "user", "content": task["prompt"]}],
            include_final_assistant_prefix=True,
        )
        if len(tokenizer.encode(prompt)) > model.context_size:
            raise ValueError(
                f"task {task['id']} exceeds checkpoint context_size={model.context_size}"
            )
        generated = generate_torch_text(
            model, tokenizer, prompt, max_new_tokens=max_new_tokens,
            temperature=0.0, top_k=1, seed=42,
        )
        if not generated.startswith(prompt):
            raise RuntimeError("checkpoint generator did not preserve the input prompt")
        answer = generated[len(prompt):].strip()
        if not answer:
            raise ValueError("checkpoint generated an empty answer")
        return answer

    return solve


def _write_report(report, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination


def run_reviewed_reasoning_training_cycle(
    baseline_checkpoint,
    feedback_items,
    validation_tasks,
    output_dir,
    candidate_checkpoint,
    *,
    test_tasks=None,
    report_path=None,
    device="cpu",
    max_new_tokens=128,
    minimum_improvement=0.01,
    maximum_regressions=0,
    minimum_tasks=20,
    training_options=None,
    trainer=None,
    solver_factory=None,
):
    """Fine-tune from reviewed corrections, then benchmark before eligibility.

    Baseline and candidate are evaluated on the exact same frozen validation
    manifest. Only validation results enter the promotion gate. An optional,
    disjoint test set is run once after eligibility and is reported separately.
    Trainer and solver factory injection exists for deterministic tests.
    """
    baseline_path = Path(baseline_checkpoint)
    candidate_path = Path(candidate_checkpoint)
    if not baseline_path.is_file():
        raise FileNotFoundError(f"baseline checkpoint not found: {baseline_path}")
    if baseline_path.resolve() == candidate_path.resolve():
        raise ValueError("candidate checkpoint must differ from baseline checkpoint")
    if candidate_path.exists():
        raise FileExistsError(f"refusing to overwrite candidate checkpoint: {candidate_path}")
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a non-empty device name")
    if (not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool)
            or not 1 <= max_new_tokens <= 4096):
        raise ValueError("max_new_tokens must be between 1 and 4096")

    validation = validate_reasoning_tasks(validation_tasks)
    test = validate_reasoning_tasks(test_tasks) if test_tasks is not None else None
    if not isinstance(minimum_tasks, int) or isinstance(minimum_tasks, bool) or minimum_tasks < 1:
        raise ValueError("minimum_tasks must be a positive integer")
    if len(validation) < minimum_tasks:
        raise ValueError(f"validation set must contain at least {minimum_tasks} tasks")
    validation_ids = {item["id"] for item in validation}
    validation_prompts = {item["prompt"].casefold().strip() for item in validation}
    if test is not None:
        if validation_ids.intersection(item["id"] for item in test):
            raise ValueError("validation and test task IDs must be disjoint")
        if validation_prompts.intersection(item["prompt"].casefold().strip() for item in test):
            raise ValueError("validation and test prompts must be disjoint")

    approved = _normalize_approved_feedback(feedback_items)
    if len(approved) < 3:
        raise ValueError("at least three human-approved feedback records are required")
    protected_prompts = [item["prompt"] for item in validation]
    if test is not None:
        protected_prompts.extend(item["prompt"] for item in test)

    make_solver = solver_factory or _checkpoint_solver_factory
    train = trainer or train_reviewed_reasoning_feedback
    baseline_hash = _sha256(baseline_path)
    baseline_solver = make_solver(
        baseline_path, device=device, max_new_tokens=max_new_tokens
    )
    baseline_report = run_reasoning_benchmark(
        validation, baseline_solver, evaluation_split="validation",
        checkpoint_path=baseline_path,
    )

    options = dict(training_options or {})
    reserved = {"protected_prompts", "resume_from", "report_path"}
    conflicts = reserved.intersection(options)
    if conflicts:
        raise ValueError(
            "training_options cannot override controlled arguments: "
            + ", ".join(sorted(conflicts))
        )
    training_report = train(
        approved, output_dir, candidate_path,
        protected_prompts=protected_prompts,
        resume_from=baseline_path,
        report_path=None,
        **options,
    )
    if not isinstance(training_report, Mapping):
        raise TypeError("training function must return a report mapping")

    training_status = training_report.get("training", {})
    checkpoint_info = training_report.get("checkpoint", {})
    trained_candidate = bool(
        isinstance(training_status, Mapping)
        and training_status.get("accepted")
        and isinstance(checkpoint_info, Mapping)
        and checkpoint_info.get("accepted")
        and checkpoint_info.get("published")
        and candidate_path.is_file()
    )
    if not trained_candidate:
        report = {
            "format": "origin-reviewed-reasoning-training-cycle",
            "version": 1,
            "status": "training_rejected",
            "baseline_checkpoint_sha256": baseline_hash,
            "approved_feedback_records": len(approved),
            "training": dict(training_report),
            "baseline_validation": baseline_report,
            "candidate_validation": None,
            "promotion_gate": None,
            "test_evaluation": None,
            "weights_activated": False,
            "limitations": [
                "The SFT validation-loss gate rejected the candidate; reasoning promotion was not attempted.",
                "No baseline checkpoint was overwritten or activated.",
            ],
        }
        if report_path is not None:
            _write_report(report, report_path)
        return report

    candidate_hash = _sha256(candidate_path)
    reported_hash = checkpoint_info.get("sha256")
    if reported_hash is not None and reported_hash != candidate_hash:
        raise ValueError("training report checkpoint hash does not match candidate file")
    if candidate_hash == baseline_hash:
        raise ValueError("candidate checkpoint is byte-identical to the baseline")

    candidate_solver = make_solver(
        candidate_path, device=device, max_new_tokens=max_new_tokens
    )
    candidate_report = run_reasoning_benchmark(
        validation, candidate_solver, evaluation_split="validation",
        checkpoint_path=candidate_path,
    )
    gate = evaluate_reasoning_checkpoint_promotion(
        baseline_report, candidate_report,
        minimum_improvement=minimum_improvement,
        maximum_regressions=maximum_regressions,
        minimum_tasks=minimum_tasks,
    )
    comparison = compare_reasoning_benchmarks(baseline_report, candidate_report)

    test_evaluation = None
    if test is not None and gate["approved"]:
        baseline_test = run_reasoning_benchmark(
            test,
            make_solver(baseline_path, device=device, max_new_tokens=max_new_tokens),
            evaluation_split="test", checkpoint_path=baseline_path,
        )
        candidate_test = run_reasoning_benchmark(
            test,
            make_solver(candidate_path, device=device, max_new_tokens=max_new_tokens),
            evaluation_split="test", checkpoint_path=candidate_path,
        )
        test_evaluation = {
            "baseline": baseline_test,
            "candidate": candidate_test,
            "comparison": compare_reasoning_benchmarks(baseline_test, candidate_test),
            "used_for_selection": False,
        }

    report = {
        "format": "origin-reviewed-reasoning-training-cycle",
        "version": 1,
        "status": (
            "eligible_pending_human_review"
            if gate["approved"] else "candidate_rejected_by_reasoning_gate"
        ),
        "baseline_checkpoint_sha256": baseline_hash,
        "candidate_checkpoint_sha256": candidate_hash,
        "approved_feedback_records": len(approved),
        "protected_validation_prompts": len(validation),
        "protected_test_prompts": len(test) if test is not None else 0,
        "training": dict(training_report),
        "baseline_validation": baseline_report,
        "candidate_validation": candidate_report,
        "validation_comparison": comparison,
        "promotion_gate": gate,
        "test_evaluation": test_evaluation,
        "weights_activated": False,
        "candidate_checkpoint_path": str(candidate_path),
        "limitations": [
            "Only human-approved reference answers become assistant training targets; model-generated wrong answers are excluded.",
            "The trainer first gates on held-out dialogue validation loss; the reasoning benchmark is a separate second gate.",
            "The promotion gate uses only the frozen validation reasoning set. The optional test set is evaluated only after eligibility and is not used to select the candidate.",
            "Exact-match answer scoring is conservative and does not verify intermediate proofs or general intelligence.",
            "An eligible candidate remains a separate checkpoint and requires human review before deployment.",
            "The candidate is fine-tuned from the supplied baseline, not pretrained from scratch.",
        ],
    }
    if report_path is not None:
        _write_report(report, report_path)
    return report
