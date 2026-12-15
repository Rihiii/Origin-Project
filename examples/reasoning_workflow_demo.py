"""Deterministic smoke demo for the Level 3 reasoning workflow."""
from __future__ import annotations

import json

from src.origin.reasoning_workflow import ReasoningWorkflowEngine


PLAN = {
    "objective": "Produce a verified implementation plan",
    "steps": [
        {"id": "requirements", "description": "Extract requirements and constraints",
         "depends_on": [], "acceptance_criteria": ["Requirements and constraints are listed"]},
        {"id": "architecture", "description": "Create an architecture",
         "depends_on": ["requirements"],
         "acceptance_criteria": ["Every component has a responsibility"]},
        {"id": "risks", "description": "Review architecture risks independently",
         "depends_on": ["requirements"],
         "acceptance_criteria": ["Risks and mitigations are recorded"]},
        {"id": "final_plan", "description": "Synthesize verified architecture and risk review",
         "depends_on": ["architecture", "risks"],
         "acceptance_criteria": ["Recommendations trace to verified work"]},
    ],
}


def execute(step, dependencies):
    names = ", ".join(sorted(dependencies)) or "none"
    return {"result": (
        f"Completed {step['id']} after dependencies: {names}. "
        f"Criteria: {'; '.join(step['acceptance_criteria'])}"
    )}


def verify(step, result, dependencies):
    passed = result.startswith(f"Completed {step['id']}")
    return {
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "evidence": [f"smoke check passed for {step['id']}"] if passed else [],
        "issues": [] if passed else ["Step output did not match its contract"],
    }


def main():
    report = ReasoningWorkflowEngine(execute, verify).run(PLAN)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "completed":
        raise SystemExit("Level 3 workflow smoke demo did not complete")


if __name__ == "__main__":
    main()
