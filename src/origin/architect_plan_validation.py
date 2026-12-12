"""Validation for the structured implementation plan produced by Architect."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

PLAN_LIST_LIMITS = {
    "constraints": (0, 40),
    "unknowns": (0, 30),
    "acceptance_criteria": (1, 40),
    "steps": (1, 40),
    "hypotheses": (0, 20),
    "counterexamples": (0, 20),
    "verification_steps": (0, 20),
}
OPTIONAL_PLAN_FIELDS = {"hypotheses", "counterexamples", "verification_steps"}


def validate_architect_reasoning_plan(value: Mapping[str, Any]) -> dict[str, Any]:
    """Reject incomplete or unbounded plans before they reach code generation."""
    if not isinstance(value, Mapping):
        raise TypeError("Architect plan must be a mapping")
    objective = value.get("objective")
    if not isinstance(objective, str) or not objective.strip() or len(objective) > 2000:
        raise ValueError("Architect plan objective must be non-empty text up to 2000 characters")
    normalized: dict[str, Any] = {"objective": objective.strip()}
    for field, (minimum, maximum) in PLAN_LIST_LIMITS.items():
        items = value.get(field, []) if field in OPTIONAL_PLAN_FIELDS else value.get(field)
        if not isinstance(items, list) or not minimum <= len(items) <= maximum:
            raise ValueError(f"Architect plan {field} must contain {minimum} to {maximum} items")
        if any(not isinstance(item, str) or not item.strip() or len(item) > 2000 for item in items):
            raise ValueError(f"Architect plan {field} items must be non-empty text up to 2000 characters")
        normalized[field] = [item.strip() for item in items]
    return normalized
