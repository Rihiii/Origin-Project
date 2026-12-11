"""Human-reviewed evaluation rubric for Origin Oracle.

This module aggregates explicit reviewer scores. It does not use an AI judge
and does not infer semantic quality from response length or surface features.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ORACLE_DIMENSIONS = (
    "coherence",
    "analysis_depth",
    "faithfulness",
    "context_retention",
    "calibration",
)
ORACLE_CATEGORIES = (
    "conversation",
    "long_form",
    "deep_analysis",
    "source_synthesis",
    "multi_turn_context",
    "uncertainty",
)


def validate_oracle_review(record: Any) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise TypeError("each Oracle review must be a JSON object")
    required = ("case_id", "candidate_id", "category", "reviewer", "response", "scores")
    for key in required:
        if key not in record:
            raise ValueError(f"Oracle review is missing {key!r}")
    for key in ("case_id", "candidate_id", "reviewer"):
        if not isinstance(record[key], str) or not record[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    if record["category"] not in ORACLE_CATEGORIES:
        raise ValueError(f"category must be one of: {', '.join(ORACLE_CATEGORIES)}")
    if not isinstance(record["response"], str) or not record["response"].strip():
        raise ValueError("response must be non-empty text")
    scores = record["scores"]
    if not isinstance(scores, dict):
        raise TypeError("scores must be an object")
    if set(scores) != set(ORACLE_DIMENSIONS):
        missing = sorted(set(ORACLE_DIMENSIONS) - set(scores))
        extra = sorted(set(scores) - set(ORACLE_DIMENSIONS))
        raise ValueError(f"scores must contain exactly the five rubric dimensions; missing={missing}, extra={extra}")
    normalized_scores = {}
    for dimension in ORACLE_DIMENSIONS:
        value = scores[dimension]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{dimension} score must be numeric")
        if not math.isfinite(value) or not 1 <= value <= 5 or int(value) != value:
            raise ValueError(f"{dimension} score must be an integer from 1 to 5")
        normalized_scores[dimension] = int(value)
    notes = record.get("notes", "")
    if not isinstance(notes, str):
        raise TypeError("notes must be text")
    if len(notes.strip()) < 10:
        raise ValueError("review notes must contain at least 10 non-whitespace characters")
    normalized = dict(record)
    normalized["scores"] = normalized_scores
    normalized["response"] = record["response"].strip()
    normalized["notes"] = notes.strip()
    return normalized


def _mean(values: list[int]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def audit_oracle_reviews(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    reviews = [validate_oracle_review(item) for item in records]
    if not reviews:
        raise ValueError("at least one human-reviewed Oracle response is required")
    seen = set()
    case_categories = {}
    candidate_responses = {}
    for item in reviews:
        key = (item["case_id"], item["candidate_id"], item["reviewer"])
        if key in seen:
            raise ValueError(f"duplicate review for case/candidate/reviewer: {key}")
        seen.add(key)

        case_id = item["case_id"]
        previous_category = case_categories.setdefault(case_id, item["category"])
        if previous_category != item["category"]:
            raise ValueError(
                f"all candidates in case {case_id!r} must use the same category"
            )

        candidate_key = (case_id, item["candidate_id"])
        previous_response = candidate_responses.setdefault(
            candidate_key, item["response"]
        )
        if previous_response != item["response"]:
            raise ValueError(
                f"response must be identical across reviewers for case/candidate {candidate_key}"
            )

    # Compare candidates only on reviews paired by both case and reviewer.
    # Unpaired scores remain descriptive statistics, not relative evidence.
    paired_values = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    paired_case_keys = set()
    by_case = defaultdict(lambda: defaultdict(dict))
    for item in reviews:
        by_case[item["case_id"]][item["candidate_id"]][item["reviewer"]] = item["scores"]

    for case_id, candidates in by_case.items():
        candidate_ids = sorted(candidates)
        for left_index, candidate_a in enumerate(candidate_ids):
            for candidate_b in candidate_ids[left_index + 1:]:
                shared_reviewers = sorted(
                    set(candidates[candidate_a]) & set(candidates[candidate_b])
                )
                if not shared_reviewers:
                    continue
                pair_key = (candidate_a, candidate_b)
                paired_case_keys.add(case_id)
                for reviewer in shared_reviewers:
                    scores_a = candidates[candidate_a][reviewer]
                    scores_b = candidates[candidate_b][reviewer]
                    for dimension in ORACLE_DIMENSIONS:
                        paired_values[pair_key][case_id][dimension].append(
                            scores_a[dimension] - scores_b[dimension]
                        )
                    paired_values[pair_key][case_id]["overall"].append(
                        sum(scores_a.values()) / len(ORACLE_DIMENSIONS)
                        - sum(scores_b.values()) / len(ORACLE_DIMENSIONS)
                    )

    paired_comparisons = {}
    for (candidate_a, candidate_b), case_values in sorted(paired_values.items()):
        per_case = []
        for case_id, dimensions in sorted(case_values.items()):
            per_case.append({
                "case_id": case_id,
                "paired_review_count": len(dimensions["overall"]),
                "mean_score_delta": {
                    dimension: round(sum(values) / len(values), 4)
                    for dimension, values in dimensions.items()
                },
            })
        # Give each paired case equal weight so a case with many reviewers
        # cannot dominate the candidate comparison.
        aggregate_dimensions = {
            dimension: round(
                sum(row["mean_score_delta"][dimension] for row in per_case) / len(per_case),
                4,
            )
            for dimension in ("overall", *ORACLE_DIMENSIONS)
        }
        paired_comparisons[f"{candidate_a} vs {candidate_b}"] = {
            "candidate_a": candidate_a,
            "candidate_b": candidate_b,
            "delta_definition": "candidate_a minus candidate_b; positive favors candidate_a",
            "paired_case_count": len(per_case),
            "paired_review_count": sum(row["paired_review_count"] for row in per_case),
            "mean_score_delta": aggregate_dimensions,
            "per_case": per_case,
            "aggregation": "mean of per-case reviewer means; each case has equal weight",
        }

    dimension_values = defaultdict(list)
    category_values = defaultdict(lambda: defaultdict(list))
    candidate_values = defaultdict(lambda: defaultdict(list))
    reviewer_counts = Counter()
    case_candidates = defaultdict(set)
    for item in reviews:
        reviewer_counts[item["reviewer"]] += 1
        case_candidates[item["case_id"]].add(item["candidate_id"])
        overall = []
        for dimension, score in item["scores"].items():
            dimension_values[dimension].append(score)
            category_values[item["category"]][dimension].append(score)
            candidate_values[item["candidate_id"]][dimension].append(score)
            overall.append(score)
        dimension_values["overall"].append(sum(overall) / len(overall))
        category_values[item["category"]]["overall"].append(sum(overall) / len(overall))
        candidate_values[item["candidate_id"]]["overall"].append(sum(overall) / len(overall))

    candidate_report = {}
    for candidate, dimensions in sorted(candidate_values.items()):
        candidate_report[candidate] = {
            "reviews": sum(1 for item in reviews if item["candidate_id"] == candidate),
            "case_count": len({item["case_id"] for item in reviews if item["candidate_id"] == candidate}),
            "mean_scores": {dimension: _mean(values) for dimension, values in dimensions.items()},
        }
    category_report = {
        category: {dimension: _mean(values) for dimension, values in dimensions.items()}
        for category, dimensions in sorted(category_values.items())
    }
    return {
        "format": "origin-oracle-human-evaluation",
        "version": 1,
        "evaluation_method": "human_review_only",
        "summary": {
            "reviews": len(reviews),
            "unique_cases": len({item["case_id"] for item in reviews}),
            "candidates": len(candidate_report),
            "reviewers": len(reviewer_counts),
            "paired_case_count": len(paired_case_keys),
            "paired_review_count": sum(item["paired_review_count"] for item in paired_comparisons.values()),
            "mean_scores": {dimension: _mean(values) for dimension, values in dimension_values.items()},
        },
        "candidates": candidate_report,
        "categories": category_report,
        "reviewer_counts": dict(sorted(reviewer_counts.items())),
        "paired_case_count": len(paired_case_keys),
        "paired_comparisons": paired_comparisons,
        "rubric": {
            "scale": "1=poor, 2=weak, 3=adequate, 4=strong, 5=excellent",
            "dimensions": {
                "coherence": "Logical flow, consistency, clarity, and organization.",
                "analysis_depth": "Reasoning depth, relevant distinctions, and completeness.",
                "faithfulness": "Accurately follows the prompt and supplied source material without inventing support.",
                "context_retention": "Retains relevant details and constraints across the conversation.",
                "calibration": "Expresses uncertainty appropriately and avoids unsupported certainty.",
            },
        },
        "limitations": [
            "Scores are subjective human judgments and require reviewer calibration.",
            "A high average can hide weak cases; inspect category and per-case results.",
            "Candidate deltas use only same-case, same-reviewer paired scores; unpaired ratings are excluded from relative comparisons.",
            "This report does not prove factual correctness, safety, or general intelligence.",
            "Do not use private conversations, personal data, or copyrighted material without an appropriate basis and permission.",
            "This evaluator does not mean an Origin Oracle checkpoint has been trained or deployed.",
        ],
    }


def load_oracle_reviews(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on line {line_number}: {error}") from error
    return records


def write_oracle_report(report: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate human-reviewed Origin Oracle evaluations.")
    parser.add_argument("--reviews", required=True, help="JSONL human review records")
    parser.add_argument("--output", default="-", help="Report JSON path, or - for stdout")
    args = parser.parse_args(argv)
    try:
        report = audit_oracle_reviews(load_oracle_reviews(args.reviews))
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output == "-":
        print(rendered)
    else:
        write_oracle_report(report, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
