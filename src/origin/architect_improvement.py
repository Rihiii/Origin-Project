"""Controlled, evidence-gated improvement cycles for Origin Architect.

The planner proposes distinct hypotheses; an implementer creates isolated
candidate projects; a host-owned evaluator decides whether each candidate is
acceptable. Model self-ratings are never used as verification evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .code_tasks import validate_code_tasks
from .polyglot_runner import TEST_PREFIX, validate_polyglot_project
from .improvement_experiment_ledger import append_experiment_record
from .architect_capability import assess_architect_capabilities
from .architect_capability_trends import analyze_architect_capability_trends

MAX_CANDIDATES = 5
MAX_PLAN_TEXT = 800
_INFRASTRUCTURE_STATES = {
    "sandbox_unavailable", "resource_limit_or_timeout", "timeout",
    "evaluation_error", "cancelled",
}


def _evidence_hash(value: Any) -> str:
    """Return a deterministic SHA-256 fingerprint for JSON-compatible evidence."""
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _project_hash(files: Mapping[str, str]) -> str:
    return _evidence_hash({path: files[path] for path in sorted(files)})


def _required_text(value: Any, field: str, *, maximum: int = MAX_PLAN_TEXT) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    value = value.strip()
    if len(value) > maximum:
        raise ValueError(f"{field} exceeds {maximum} characters")
    return value


def _validate_plans(value: Any, maximum: int) -> list[dict[str, str]]:
    if not isinstance(value, list) or not value:
        raise ValueError("planner must return a non-empty list of improvement plans")
    if len(value) > maximum:
        raise ValueError(f"planner may return at most {maximum} plans")
    fields = ("title", "hypothesis", "change", "expected_benefit", "risk", "validation_focus")
    plans = []
    seen = set()
    for index, raw in enumerate(value):
        if not isinstance(raw, Mapping):
            raise TypeError(f"plan {index} must be a mapping")
        plan = {
            field: _required_text(raw.get(field), f"plan[{index}].{field}")
            for field in fields
        }
        signature = tuple(plan[field].casefold() for field in ("title", "hypothesis", "change"))
        if signature in seen:
            raise ValueError("planner returned duplicate improvement plans")
        seen.add(signature)
        plans.append(plan)
    return plans


def _evaluation_summary(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} evaluator must return a mapping")
    passed = value.get("passed")
    status = value.get("status")
    if not isinstance(passed, bool) or not isinstance(status, str) or not status:
        raise ValueError(f"{label} evaluator must return boolean passed and non-empty status")
    score = value.get("quality_score")
    if score is not None:
        if (not isinstance(score, (int, float)) or isinstance(score, bool)
                or not math.isfinite(score) or not 0.0 <= score <= 1.0):
            raise ValueError(f"{label} quality_score must be between 0 and 1")
        score = float(score)
    return {
        "passed": passed and status == "passed",
        "reported_passed": passed,
        "status": status,
        "quality_score": score,
        "return_code": value.get("return_code"),
        "diagnostic": str(value.get("stderr", ""))[:2000],
    }


def build_oracle_improvement_advisory(
    oracle_report: Mapping[str, Any],
    *,
    minimum_paired_cases: int = 2,
    minimum_absolute_delta: float = 0.25,
) -> dict[str, Any]:
    """Convert a human-reviewed Oracle report into bounded planning hints."""
    if not isinstance(oracle_report, Mapping):
        raise TypeError("oracle_report must be a mapping")
    if oracle_report.get("format") != "origin-oracle-human-evaluation":
        raise ValueError("unsupported Oracle report format")
    if oracle_report.get("version") != 1:
        raise ValueError("unsupported Oracle report version")
    if oracle_report.get("evaluation_method") != "human_review_only":
        raise ValueError("Oracle advisory requires human-reviewed evaluation data")
    if (isinstance(minimum_paired_cases, bool)
            or not isinstance(minimum_paired_cases, int)
            or minimum_paired_cases < 2):
        raise ValueError("minimum_paired_cases must be an integer of at least 2")
    if (isinstance(minimum_absolute_delta, bool)
            or not isinstance(minimum_absolute_delta, (int, float))
            or not math.isfinite(minimum_absolute_delta)
            or not 0 < minimum_absolute_delta <= 4):
        raise ValueError("minimum_absolute_delta must be finite and between 0 and 4")
    comparisons = oracle_report.get("paired_comparisons")
    if not isinstance(comparisons, Mapping):
        raise ValueError("Oracle report paired_comparisons must be a mapping")
    observations = []
    dimensions = ("overall", "coherence", "analysis_depth", "faithfulness",
                  "context_retention", "calibration")
    for pair_name, comparison in sorted(comparisons.items()):
        if not isinstance(pair_name, str) or not isinstance(comparison, Mapping):
            raise ValueError("Oracle paired comparison entries must be named mappings")
        candidate_a = _required_text(comparison.get("candidate_a"), "candidate_a")
        candidate_b = _required_text(comparison.get("candidate_b"), "candidate_b")
        if candidate_a == candidate_b:
            raise ValueError("Oracle comparison candidates must be different")
        if pair_name != f"{candidate_a} vs {candidate_b}":
            raise ValueError("Oracle comparison name does not match candidate order")
        if comparison.get("delta_definition") != (
            "candidate_a minus candidate_b; positive favors candidate_a"
        ):
            raise ValueError("Oracle comparison has an unsupported delta definition")
        case_count = comparison.get("paired_case_count")
        if (isinstance(case_count, bool) or not isinstance(case_count, int)
                or case_count < 0):
            raise ValueError("paired_case_count must be a non-negative integer")
        review_count = comparison.get("paired_review_count")
        if (isinstance(review_count, bool) or not isinstance(review_count, int)
                or review_count < case_count):
            raise ValueError("paired_review_count must be an integer at least paired_case_count")
        per_case = comparison.get("per_case")
        if not isinstance(per_case, list) or len(per_case) != case_count:
            raise ValueError("Oracle per_case rows must match paired_case_count")
        seen_case_ids = set()
        per_case_values = {dimension: [] for dimension in dimensions}
        per_case_review_total = 0
        for row_index, row in enumerate(per_case):
            if not isinstance(row, Mapping):
                raise ValueError(f"Oracle per_case row {row_index} must be a mapping")
            case_id = row.get("case_id")
            if not isinstance(case_id, str) or not case_id.strip() or case_id in seen_case_ids:
                raise ValueError("Oracle per_case case IDs must be unique non-empty text")
            seen_case_ids.add(case_id)
            row_reviews = row.get("paired_review_count")
            if (isinstance(row_reviews, bool) or not isinstance(row_reviews, int)
                    or row_reviews < 1):
                raise ValueError("Oracle per_case paired_review_count must be positive")
            per_case_review_total += row_reviews
            row_deltas = row.get("mean_score_delta")
            if not isinstance(row_deltas, Mapping):
                raise ValueError("Oracle per_case mean_score_delta must be a mapping")
            for dimension in dimensions:
                value = row_deltas.get(dimension)
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value) or not -4 <= value <= 4):
                    raise ValueError(f"Oracle per_case delta for {dimension} must be finite and between -4 and 4")
                per_case_values[dimension].append(float(value))
        if per_case_review_total != review_count:
            raise ValueError("Oracle paired_review_count does not match per_case totals")
        deltas = comparison.get("mean_score_delta")
        if not isinstance(deltas, Mapping):
            raise ValueError("mean_score_delta must be a mapping")
        selected = {}
        for dimension in dimensions:
            value = deltas.get(dimension)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not -4 <= value <= 4):
                raise ValueError(f"Oracle delta for {dimension} must be finite and between -4 and 4")
            expected = round(sum(per_case_values[dimension]) / case_count, 4) if case_count else 0.0
            if round(float(value), 4) != expected:
                raise ValueError(f"Oracle aggregate delta for {dimension} does not match per_case means")
            if case_count >= minimum_paired_cases and abs(value) >= minimum_absolute_delta:
                selected[dimension] = round(float(value), 4)
        if case_count < minimum_paired_cases:
            continue
        if selected:
            observations.append({
                "comparison": pair_name,
                "candidate_a": candidate_a,
                "candidate_b": candidate_b,
                "paired_case_count": case_count,
                "deltas": selected,
                "interpretation": "positive favors candidate_a; negative favors candidate_b",
            })
    return {
        "format": "origin-architect-oracle-advisory",
        "version": 1,
        "status": "advisory_only",
        "minimum_paired_cases": minimum_paired_cases,
        "minimum_absolute_delta": float(minimum_absolute_delta),
        "observations": observations,
        "limitations": [
            "Human rubric scores are subjective and are not ground-truth correctness labels.",
            "Only paired comparisons meeting the configured case-count threshold are included.",
            "The report is a planning hint; host tests and independent evaluation remain authoritative.",
            "No training data, model-weight update, code adoption, or deployment is performed.",
        ],
    }


def run_architect_improvement_cycle(
    task: Mapping[str, Any],
    project_files: Mapping[str, str],
    *,
    planner: Callable[[Mapping[str, Any], Mapping[str, Any]], Any],
    implementer: Callable[[Mapping[str, Any], Mapping[str, str], Mapping[str, Any], int], Mapping[str, str]],
    evaluator: Callable[..., Mapping[str, Any]],
    max_candidates: int = 3,
    timeout_seconds: float = 20.0,
    experiment_ledger_path: str | None = None,
    capability_reports: Sequence[Mapping[str, Any]] | None = None,
    minimum_capability_evidence: int = 3,
) -> dict[str, Any]:
    """Plan, implement, and independently evaluate isolated project alternatives.

    Each candidate starts from the same immutable baseline. The protected test
    harness is copied from the host's baseline and cannot be supplied by the
    planner or implementer. A passing candidate replaces a failing baseline.
    If the baseline already passes, a candidate is adopted only when the host
    evaluator supplies a strictly higher quality_score. Without such a score,
    an already-passing baseline is preserved.
    """
    if experiment_ledger_path is not None and (not isinstance(experiment_ledger_path, str) or not experiment_ledger_path.strip()):
        raise ValueError("experiment_ledger_path must be non-empty text when provided")
    if capability_reports is not None and (
        isinstance(capability_reports, (str, bytes)) or not isinstance(capability_reports, Sequence)
    ):
        raise TypeError("capability_reports must be a sequence of benchmark report mappings")
    if (isinstance(minimum_capability_evidence, bool)
            or not isinstance(minimum_capability_evidence, int)
            or minimum_capability_evidence < 1):
        raise ValueError("minimum_capability_evidence must be a positive integer")
    capability_assessment = (
        assess_architect_capabilities(
            capability_reports, minimum_evidence=minimum_capability_evidence
        )
        if capability_reports else None
    )
    if not callable(planner) or not callable(implementer) or not callable(evaluator):
        raise TypeError("planner, implementer, and evaluator must be callable")
    if (isinstance(max_candidates, bool) or not isinstance(max_candidates, int)
            or not 1 <= max_candidates <= MAX_CANDIDATES):
        raise ValueError(f"max_candidates must be between 1 and {MAX_CANDIDATES}")
    if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 300):
        raise ValueError("timeout_seconds must be finite and between 0 and 300")

    records = validate_code_tasks([dict(task)])
    normalized_task = records[0]
    language = normalized_task["language"]
    baseline = validate_polyglot_project(language, dict(project_files))
    harness_paths = [path for path in baseline if path.startswith(TEST_PREFIX)]
    if len(harness_paths) != 1:
        raise ValueError("baseline must contain exactly one host-provided test harness")
    harness_path = harness_paths[0]
    baseline_source_sha256 = _project_hash(baseline)
    protected_harness_sha256 = _evidence_hash({harness_path: baseline[harness_path]})
    task_sha256 = _evidence_hash(normalized_task)
    baseline_result = _evaluation_summary(
        evaluator(language, dict(baseline), timeout_seconds=timeout_seconds),
        "baseline",
    )
    base_report = {
        "format": "origin-architect-improvement",
        "version": 1,
        "task_id": normalized_task["id"],
        "language": language,
        "evidence": {
            "baseline_source_sha256": baseline_source_sha256,
            "protected_harness_sha256": protected_harness_sha256,
            "task_sha256": task_sha256,
            "candidate_hash_algorithm": "sha256",
            "candidate_hash_scope": "sorted relative paths and complete UTF-8 source contents, including host test harness",
        },
        "baseline": baseline_result,
        "capability_assessment": capability_assessment,
        "plans": [],
        "candidates": [],
        "accepted": False,
        "selected_candidate": None,
        "project_files": dict(baseline),
        "limitations": [
            "Passing tests establish only the supplied evaluator's coverage.",
            "Quality-score comparisons are meaningful only when the host evaluator defines a stable, trusted metric.",
            "This cycle changes project code; it does not update model weights or prove general intelligence gains.",
        ],
    }
    if baseline_result["status"] in _INFRASTRUCTURE_STATES:
        base_report["stop_reason"] = "baseline_evaluation_unavailable"
        return base_report

    planner_context = dict(baseline_result)
    if capability_assessment is not None:
        planner_context["capability_assessment"] = capability_assessment
    plans = _validate_plans(planner(dict(normalized_task), planner_context), max_candidates)
    base_report["plans"] = [
        {"candidate_id": f"candidate-{index + 1}", **plan}
        for index, plan in enumerate(plans)
    ]
    evaluated = []
    for index, plan in enumerate(plans):
        candidate_id = f"candidate-{index + 1}"
        row: dict[str, Any] = {
            "candidate_id": candidate_id,
            "plan_title": plan["title"],
            "plan_sha256": _evidence_hash(plan),
            "baseline_source_sha256": baseline_source_sha256,
            "protected_harness_sha256": protected_harness_sha256,
        }
        try:
            proposed = implementer(
                dict(plan), dict(baseline), dict(baseline_result), index
            )
            if not isinstance(proposed, Mapping) or not proposed:
                raise ValueError("implementer must return a non-empty source-file mapping")
            if any(not isinstance(path, str) or path.startswith(TEST_PREFIX) for path in proposed):
                raise ValueError("candidate must not provide or modify protected test files")
            candidate_files = dict(proposed)
            candidate_files[harness_path] = baseline[harness_path]
            candidate_files = validate_polyglot_project(language, candidate_files)
            candidate_source_sha256 = _project_hash(candidate_files)
            row["candidate_source_sha256"] = candidate_source_sha256
            row["protected_harness_unchanged"] = (
                _evidence_hash({harness_path: candidate_files[harness_path]})
                == protected_harness_sha256
            )
            result = _evaluation_summary(
                evaluator(language, dict(candidate_files), timeout_seconds=timeout_seconds),
                candidate_id,
            )
            row["evaluation"] = result
            if result["status"] in _INFRASTRUCTURE_STATES:
                row["status"] = "evaluation_unavailable"
                base_report["candidates"].append(row)
                base_report["stop_reason"] = "candidate_evaluation_unavailable"
                break
            row["status"] = "passed" if result["passed"] else "rejected"
            if result["passed"]:
                evaluated.append((index, candidate_id, candidate_files, result))
        except (TypeError, ValueError) as error:
            row["status"] = "invalid_candidate"
            row["diagnostic"] = str(error)[:1000]
        except Exception as error:
            row["status"] = "evaluation_or_implementation_error"
            row["diagnostic"] = f"{type(error).__name__}: {error}"[:1000]
            base_report["candidates"].append(row)
            base_report["stop_reason"] = "candidate_execution_error"
            break
        base_report["candidates"].append(row)

    baseline_passed = baseline_result["passed"]
    eligible = []
    for item in evaluated:
        index, candidate_id, files, result = item
        score = result["quality_score"]
        if not baseline_passed:
            eligible.append(item)
        elif (baseline_result["quality_score"] is not None and score is not None
              and score > baseline_result["quality_score"]):
            eligible.append(item)

    if eligible:
        if baseline_passed:
            selected = max(eligible, key=lambda item: (item[3]["quality_score"], -item[0]))
        else:
            selected = max(
                eligible,
                key=lambda item: (
                    item[3]["quality_score"] if item[3]["quality_score"] is not None else -1.0,
                    -item[0],
                ),
            )
        _, candidate_id, selected_files, selected_result = selected
        base_report["accepted"] = True
        selected_row = next(
            row for row in base_report["candidates"] if row["candidate_id"] == candidate_id
        )
        base_report["selected_candidate"] = {
            "candidate_id": candidate_id,
            "candidate_source_sha256": selected_row.get("candidate_source_sha256"),
            "plan_sha256": selected_row.get("plan_sha256"),
            "baseline_source_sha256": baseline_source_sha256,
            "protected_harness_sha256": protected_harness_sha256,
            "evaluation": selected_result,
        }
        base_report["project_files"] = dict(selected_files)
        base_report["stop_reason"] = "verified_improvement_selected"
    elif base_report.get("stop_reason") is None:
        base_report["stop_reason"] = (
            "baseline_preserved_no_verified_improvement"
            if baseline_passed else "no_candidate_passed"
        )

    if experiment_ledger_path is not None:
        selected_id = (
            base_report.get("selected_candidate", {}).get("candidate_id")
            if base_report["accepted"] else None
        )
        experiment_ids = []
        for row in base_report["candidates"]:
            candidate_id = row["candidate_id"]
            evaluation = row.get("evaluation")
            was_selected = candidate_id == selected_id
            if evaluation is None:
                source = "not_run"
                passed = None
                metrics = {}
                summary = row.get("diagnostic", row.get("status", "Candidate was not evaluated."))
            else:
                source = "host_independent"
                passed = evaluation["passed"]
                metrics = (
                    {"quality_score": evaluation["quality_score"]}
                    if evaluation.get("quality_score") is not None else {}
                )
                summary = evaluation.get("diagnostic") or evaluation["status"]
            infrastructure_unavailable = (
                evaluation is not None
                and evaluation.get("status") in _INFRASTRUCTURE_STATES
            )
            status = (
                "accepted" if was_selected
                else "rejected" if source == "not_run"
                else "evaluated" if infrastructure_unavailable
                else "rejected" if passed is False
                else "evaluated"
            )
            reasons = []
            if status == "rejected":
                reasons = [str(summary)[:1000] or "Candidate did not pass host evaluation."]
            candidate_hash = row.get("candidate_source_sha256") or _evidence_hash({
                "candidate_id": candidate_id,
                "plan_sha256": row["plan_sha256"],
                "diagnostic": row.get("diagnostic", ""),
            })
            experiment = {
                "experiment_id": f"architect-{uuid.uuid4().hex}",
                "component": "architect",
                "evidence": {
                    "baseline_sha256": baseline_source_sha256,
                    "task_sha256": task_sha256,
                    "evaluation_sha256": _evidence_hash(
                        evaluation if evaluation is not None else {
                            "status": row.get("status"),
                            "diagnostic": row.get("diagnostic", ""),
                        }
                    ),
                    "candidate_sha256": candidate_hash,
                },
                "evaluation": {
                    "source": source,
                    "passed": passed,
                    "metrics": metrics,
                    "summary": str(summary)[:2000],
                },
                "status": status,
                "rejection_reasons": reasons,
                "human_review_status": "pending",
            }
            append_experiment_record(experiment_ledger_path, experiment)
            experiment_ids.append(experiment["experiment_id"])
        base_report["experiment_ledger"] = {
            "path": experiment_ledger_path,
            "records_written": len(experiment_ids),
            "experiment_ids": experiment_ids,
            "evaluation_source": "host_independent_or_not_run",
        }
    return base_report



def create_model_backed_improvement_handler(
    model,
    tokenizer,
    *,
    task_provider: Callable[..., Mapping[str, Any]],
    max_new_tokens: int = 2048,
    temperature: float = 0.2,
    top_k: int | None = 1,
    seed: int | None = 42,
    max_candidates: int = 3,
    timeout_seconds: float = 20.0,
    generator: Callable[..., str] | None = None,
    evaluator: Callable[..., Mapping[str, Any]] | None = None,
    oracle_report_provider: Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any] | None] | None = None,
    capability_reports_provider: Callable[[Mapping[str, Any], Mapping[str, Any]], Sequence[Mapping[str, Any]] | None] | None = None,
    capability_report_store_path: str | None = None,
    minimum_capability_evidence: int = 3,
) -> Callable[..., dict[str, Any]]:
    """Create an interactive model-backed Architect improvement handler.

    The task provider supplies trusted tests and may optionally supply a
    starter_files mapping. The model writes plans and source candidates only;
    the configured host evaluator remains the sole verification authority.
    """
    import json
    from math import isfinite
    from .generation import generate_text
    from .polyglot_runner import evaluate_polyglot_project_sandboxed

    if not callable(task_provider):
        raise TypeError("task_provider must be callable")
    generator = generate_text if generator is None else generator
    evaluator = evaluate_polyglot_project_sandboxed if evaluator is None else evaluator
    if not callable(generator) or not callable(evaluator):
        raise TypeError("generator and evaluator must be callable")
    if oracle_report_provider is not None and not callable(oracle_report_provider):
        raise TypeError("oracle_report_provider must be callable or None")
    if capability_reports_provider is not None and not callable(capability_reports_provider):
        raise TypeError("capability_reports_provider must be callable or None")
    if capability_report_store_path is not None and (not isinstance(capability_report_store_path, str) or not capability_report_store_path.strip()):
        raise ValueError("capability_report_store_path must be a non-empty path or None")
    if (isinstance(minimum_capability_evidence, bool)
            or not isinstance(minimum_capability_evidence, int)
            or minimum_capability_evidence < 1):
        raise ValueError("minimum_capability_evidence must be a positive integer")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 8192:
        raise ValueError("max_new_tokens must be between 1 and 8192")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be non-negative")
    if top_k is not None and (
        isinstance(top_k, bool) or not isinstance(top_k, int)
        or top_k < 1 or top_k > model.vocabulary_size
    ):
        raise ValueError("top_k must be between 1 and model vocabulary size")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an integer or None")

    def complete(prompt: str) -> str:
        if len(tokenizer.encode(prompt)) > model.context_size:
            raise ValueError("Architect improvement prompt exceeds the model context window")
        output = generator(
            model, tokenizer, prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=seed,
        )
        if not isinstance(output, str):
            raise TypeError("Architect generator must return text")
        return output[len(prompt):].strip() if output.startswith(prompt) else output.strip()

    def parse_json(raw: str, label: str) -> Any:
        value = raw.strip()
        fence = chr(96) * 3
        if value.startswith(fence) and value.endswith(fence):
            newline = value.find("\n")
            if newline < 0:
                raise ValueError(f"{label} returned an empty code fence")
            value = value[newline + 1:-len(fence)].strip()
        try:
            return json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"{label} must return valid JSON") from error

    harness_paths = {
        "python": TEST_PREFIX + "test_project.py",
        "java": TEST_PREFIX + "OriginTests.java",
        "csharp": TEST_PREFIX + "OriginTests.cs",
        "cpp": TEST_PREFIX + "origin_tests.cpp",
    }
    starter_paths = {
        "python": "main.py",
        "java": "Main.java",
        "csharp": "Program.cs",
        "cpp": "main.cpp",
    }
    skeletons = {
        "python": "def main():\n    pass\n",
        "java": "public class Main { public static void main(String[] args) {} }\n",
        "csharp": "public class Program { public static void Main() {} }\n",
        "cpp": "int main() { return 0; }\n",
    }

    def handle(message: str, *, language: str | None = None, history: list[dict[str, str]] | None = None):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be non-empty text")
        if history is None:
            history = []
        if not isinstance(history, list):
            raise TypeError("history must be a list")
        supplied = task_provider(message, language=language, history=list(history))
        if not isinstance(supplied, Mapping):
            raise TypeError("task_provider must return a task mapping")
        supplied = dict(supplied)
        supplied.setdefault("id", "interactive-architect-improvement")
        supplied.setdefault("language", language or "python")
        supplied.setdefault("prompt", message.strip())
        task = validate_code_tasks([supplied])[0]
        if language is not None and task["language"] != language:
            raise ValueError("task_provider language does not match requested language")
        language_id = task["language"]
        raw_starters = supplied.get("starter_files")
        if raw_starters is None:
            starter = task["starter_code"] or skeletons[language_id]
            raw_starters = {starter_paths[language_id]: starter}
        if not isinstance(raw_starters, Mapping) or not raw_starters:
            raise ValueError("starter_files must be a non-empty mapping")
        if any(not isinstance(path, str) or not isinstance(source, str)
               or path.startswith(TEST_PREFIX) for path, source in raw_starters.items()):
            raise ValueError("starter_files must contain source files only")
        baseline_files = dict(raw_starters)
        baseline_files[harness_paths[language_id]] = task["tests"]
        baseline_files = validate_polyglot_project(language_id, baseline_files)
        oracle_advisory = None
        if oracle_report_provider is not None:
            oracle_report = oracle_report_provider(dict(task), dict(baseline_files))
            if oracle_report is not None:
                oracle_advisory = build_oracle_improvement_advisory(oracle_report)
        capability_reports = []
        capability_trend = None
        if capability_report_store_path is not None:
            from .architect_capability_store import (
                read_host_evaluated_capability_entries,
                read_host_evaluated_capability_reports,
            )
            stored_entries = read_host_evaluated_capability_entries(capability_report_store_path)
            capability_reports.extend(entry["report"] for entry in stored_entries)
            capability_trend = analyze_architect_capability_trends(stored_entries)
        if capability_reports_provider is not None:
            supplied_reports = capability_reports_provider(dict(task), dict(baseline_files))
            if supplied_reports is not None and (
                isinstance(supplied_reports, (str, bytes))
                or not isinstance(supplied_reports, Sequence)
            ):
                raise TypeError("capability_reports_provider must return a sequence or None")
            if supplied_reports is not None:
                capability_reports.extend(supplied_reports)
        if not capability_reports:
            capability_reports = None

        def planner(normalized_task, baseline_result):
            prompt = (
                "You are ORIGIN Architect Improvement Planner. Propose distinct, testable "
                "improvements to the current project. Do not write code or claim success.\n"
                "Return ONLY a JSON array of 1 to " + str(max_candidates) +
                " objects. Every object must contain exactly these useful fields: "
                "title, hypothesis, change, expected_benefit, risk, validation_focus.\n"
                f"Language: {language_id}\nRequirements: {task['prompt']}\n"
                f"Baseline evaluation and capability diagnosis: {json.dumps(dict(baseline_result), ensure_ascii=False)}\n"
                "Use capability_assessment only as historical diagnostic context. Prioritize repeated, evidenced weaknesses; treat not_evaluated and insufficient_evidence as unknown, never as failures.\n"
                f"Verified same-task-set capability trend (diagnostic only): {json.dumps(capability_trend, ensure_ascii=False)}\n"
                "Prioritize verified regressions and recurring weaknesses; never infer progress from different benchmark sets.\n"
                f"Oracle advisory (planning hints only): {json.dumps(oracle_advisory, ensure_ascii=False)}\n"
                "Treat Oracle observations as subjective reviewer signals, not correctness labels. Do not claim they prove a change is better.\n"
                f"Current source files: {json.dumps({k:v for k,v in baseline_files.items() if not k.startswith(TEST_PREFIX)}, ensure_ascii=False)}\n"
                "Explore materially different approaches. Be conservative about risk and preserve public interfaces."
            )
            return parse_json(complete(prompt), "Improvement Planner")

        def implementer(plan, baseline, baseline_result, index):
            source = {k: v for k, v in baseline.items() if not k.startswith(TEST_PREFIX)}
            prompt = (
                "You are ORIGIN Architect Implementer. Implement exactly the supplied improvement plan.\n"
                f"Requirements: {task['prompt']}\nLanguage: {language_id}\n"
                f"Plan: {json.dumps(dict(plan), ensure_ascii=False)}\n"
                f"Baseline evaluation: {json.dumps(dict(baseline_result), ensure_ascii=False)}\n"
                f"Current source files: {json.dumps(source, ensure_ascii=False)}\n"
                "Return ONLY a JSON object mapping relative source paths to complete source text. "
                "Do not include tests, harness files, markdown, explanations, or shell commands. "
                "Preserve required public interfaces."
            )
            files = parse_json(complete(prompt), "Architect Implementer")
            if not isinstance(files, dict):
                raise ValueError("Architect Implementer must return a JSON source-file object")
            return files

        report = run_architect_improvement_cycle(
            task, baseline_files, planner=planner, implementer=implementer,
            evaluator=evaluator, max_candidates=max_candidates,
            timeout_seconds=timeout_seconds,
            capability_reports=capability_reports,
            minimum_capability_evidence=minimum_capability_evidence,
        )
        visible = {
            path: source for path, source in report["project_files"].items()
            if not path.startswith(TEST_PREFIX)
        }
        if report["accepted"]:
            answer = "Architectが複数の改善案を比較し、ホスト側の検証に合格した改善案を採用しました。"
        elif report["baseline"]["passed"]:
            answer = "既存プロジェクトは検証に合格しています。より良いと証明できる候補がなかったため、元のコードを維持しました。"
        else:
            answer = "改善案を検証しましたが、採用条件を満たす候補はありませんでした。元のコードを維持しています。"
        return {
            "answer": answer,
            "engine": "origin_architect_improvement",
            "language": language_id,
            "verified": bool(report["accepted"] or report["baseline"]["passed"]),
            "execution_status": report["stop_reason"],
            "improvement": report,
            "oracle_advisory": oracle_advisory,
            "capability_assessment": report["capability_assessment"],
            "capability_trend": capability_trend,
            "project_files": visible,
            "verification_note": "ホスト提供テストと設定済み評価器の範囲に限る結果です。一般的な正しさや安全性は保証しません。",
        }

    return handle
