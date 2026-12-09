"""Static quality auditing and explicit human review for Architect proposals."""
from __future__ import annotations

import ast
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on line {line_number}") from error
            if not isinstance(item, dict):
                raise ValueError(f"line {line_number} must contain a JSON object")
            records.append(item)
    if not records:
        raise ValueError("proposal file is empty")
    return records


def audit_architect_proposals(path: str | Path) -> dict[str, Any]:
    """Measure basic structure and test strength; never auto-approve a proposal."""
    records = _read_jsonl(path)
    ids = [str(item.get("id", "")) for item in records]
    prompt_keys: dict[str, list[str]] = {}
    solution_keys: dict[str, list[str]] = {}
    category_counts: Counter[str] = Counter()
    results = []
    for item in records:
        task_id = str(item.get("id", "<missing-id>"))
        prompt = item.get("prompt", "")
        tests = item.get("tests", "")
        solution = item.get("reference_solution", "")
        warnings = []
        if not isinstance(prompt, str) or len(prompt.strip()) < 60:
            warnings.append("prompt_too_short_or_missing")
        if isinstance(prompt, str):
            normalized_prompt = " ".join(prompt.casefold().split())
            prompt_keys.setdefault(normalized_prompt, []).append(task_id)
        if isinstance(solution, str):
            try:
                solution_tree = ast.parse(solution)
                solution_lines = len(solution.splitlines())
            except SyntaxError:
                solution_tree = None
                solution_lines = 0
                warnings.append("reference_solution_syntax_error")
            solution_key = " ".join(solution.split())
            solution_keys.setdefault(solution_key, []).append(task_id)
        else:
            solution_tree = None
            solution_lines = 0
            warnings.append("reference_solution_missing")
        test_methods = 0
        assertion_calls = 0
        try:
            test_tree = ast.parse(tests) if isinstance(tests, str) else None
            if test_tree is None:
                raise SyntaxError("tests are not text")
            test_methods = sum(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name.startswith("test_")
                for node in ast.walk(test_tree)
            )
            assertion_calls = sum(
                isinstance(node, ast.Call)
                and (
                    (isinstance(node.func, ast.Attribute) and node.func.attr.startswith("assert"))
                    or (isinstance(node.func, ast.Name) and node.func.id.startswith("assert"))
                )
                for node in ast.walk(test_tree)
            )
        except SyntaxError:
            warnings.append("test_source_syntax_error")
        if test_methods < 2:
            warnings.append("fewer_than_two_test_methods")
        if assertion_calls < 3:
            warnings.append("fewer_than_three_assertion_calls")
        provenance = item.get("provenance", {})
        if not isinstance(provenance, dict) or provenance.get("review_status") != "draft":
            warnings.append("proposal_not_in_draft_state")
        category_counts[str(item.get("category", "unknown"))] += 1
        results.append({
            "id": task_id,
            "prompt_characters": len(prompt) if isinstance(prompt, str) else 0,
            "test_methods": int(test_methods),
            "assertion_calls": int(assertion_calls),
            "reference_solution_lines": solution_lines,
            "warnings": warnings,
            "static_checks_passed": not warnings,
        })

    duplicates = {
        "duplicate_ids": sorted({item for item in ids if ids.count(item) > 1}),
        "duplicate_prompts": {
            key: value for key, value in prompt_keys.items() if len(value) > 1
        },
        "duplicate_reference_solutions": {
            key: value for key, value in solution_keys.items() if len(value) > 1
        },
    }
    for item in results:
        if item["id"] in duplicates["duplicate_ids"]:
            item["warnings"].append("duplicate_task_id")
            item["static_checks_passed"] = False
        for group in duplicates["duplicate_prompts"].values():
            if item["id"] in group:
                item["warnings"].append("duplicate_prompt")
                item["static_checks_passed"] = False
        for group in duplicates["duplicate_reference_solutions"].values():
            if item["id"] in group:
                item["warnings"].append("duplicate_reference_solution")
                item["static_checks_passed"] = False

    passed = sum(item["static_checks_passed"] for item in results)
    return {
        "format": "origin-architect-proposal-quality-audit",
        "version": 1,
        "source": str(path),
        "summary": {
            "proposals": len(results),
            "static_checks_passed": passed,
            "static_checks_with_warnings": len(results) - passed,
            "all_static_checks_passed": passed == len(results),
        },
        "category_counts": dict(sorted(category_counts.items())),
        "duplicates": duplicates,
        "results": results,
        "automatic_approval": False,
        "warning": (
            "Static structure checks cannot establish task correctness, test completeness, "
            "license compatibility, or training suitability. Human review remains mandatory."
        ),
    }


def review_architect_proposal(
    path: str | Path,
    task_id: str,
    *,
    decision: str,
    reviewer: str,
    rationale: str,
) -> dict[str, Any]:
    """Record an explicit human decision for one draft proposal, atomically."""
    if decision not in {"approve", "reject"}:
        raise ValueError("decision must be 'approve' or 'reject'")
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task_id must not be empty")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("reviewer must not be empty")
    if not isinstance(rationale, str) or len(rationale.strip()) < 10:
        raise ValueError("rationale must contain at least 10 non-whitespace characters")

    source = Path(path)
    records = _read_jsonl(source)
    matches = [item for item in records if item.get("id") == task_id]
    if len(matches) != 1:
        raise KeyError(f"expected exactly one proposal with id {task_id!r}; found {len(matches)}")
    target = matches[0]
    provenance = target.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("proposal provenance must be an object")
    if provenance.get("review_status") != "draft":
        raise ValueError("only draft proposals can be reviewed; current state is not draft")

    reviewed_at = datetime.now(timezone.utc).isoformat()
    new_status = "reviewed" if decision == "approve" else "rejected"
    target["provenance"]["review_status"] = new_status
    target["review"] = {
        "decision": decision,
        "reviewer": reviewer.strip(),
        "rationale": rationale.strip(),
        "reviewed_at_utc": reviewed_at,
    }
    temporary = source.with_suffix(source.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in records),
        encoding="utf-8",
    )
    temporary.replace(source)

    log_path = source.with_suffix(source.suffix + ".review-log.jsonl")
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "task_id": task_id,
            "decision": decision,
            "reviewer": reviewer.strip(),
            "rationale": rationale.strip(),
            "reviewed_at_utc": reviewed_at,
        }, ensure_ascii=False, sort_keys=True) + "\n")
    return {
        "task_id": task_id,
        "decision": decision,
        "review_status": new_status,
        "reviewer": reviewer.strip(),
        "review_log": str(log_path),
        "training_note": "Approval records human review only; it does not replace independent evaluation or dataset audit.",
    }
