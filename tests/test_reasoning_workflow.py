import unittest

from src.origin.reasoning_workflow import (
    ReasoningWorkflowEngine,
    topological_reasoning_step_order,
    validate_reasoning_workflow_plan,
)


def plan():
    return {
        "objective": "Prepare a verified research summary",
        "steps": [
            {"id": "collect", "description": "Collect facts", "depends_on": [],
             "acceptance_criteria": ["Every fact has a source label"]},
            {"id": "calculate", "description": "Calculate derived values", "depends_on": ["collect"],
             "acceptance_criteria": ["Calculations are reproducible"]},
            {"id": "check", "description": "Check limitations", "depends_on": ["collect"],
             "acceptance_criteria": ["Limitations are stated"]},
            {"id": "synthesize", "description": "Combine verified findings",
             "depends_on": ["calculate", "check"],
             "acceptance_criteria": ["Conclusions trace to verified inputs"]},
        ],
    }


class ReasoningWorkflowTests(unittest.TestCase):
    def test_stable_topological_order(self):
        validated = validate_reasoning_workflow_plan(plan())
        expected = ["collect", "calculate", "check", "synthesize"]
        self.assertEqual(validated["execution_order"], expected)
        self.assertEqual(topological_reasoning_step_order(plan()), expected)

    def test_only_verified_dependencies_are_passed_forward(self):
        seen = []

        def executor(step, dependencies):
            seen.append((step["id"], sorted(dependencies)))
            return {"result": f"verified output for {step['id']}"}

        engine = ReasoningWorkflowEngine(
            executor,
            lambda step, result, dependencies: {
                "passed": True, "score": 1.0, "evidence": [f"check:{step['id']}"]
            },
        )
        result = engine.run(plan())
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["summary"]["verified"], 4)
        self.assertEqual(seen, [
            ("collect", []), ("calculate", ["collect"]),
            ("check", ["collect"]), ("synthesize", ["calculate", "check"]),
        ])

    def test_failed_branch_does_not_stop_independent_branch(self):
        executed = []

        def executor(step, dependencies):
            executed.append(step["id"])
            return {"result": step["id"]}

        def verifier(step, result, dependencies):
            passed = step["id"] != "calculate"
            return {"passed": passed, "score": 1.0 if passed else 0.2,
                    "evidence": ["independent check"],
                    "issues": [] if passed else ["calculation mismatch"]}

        result = ReasoningWorkflowEngine(executor, verifier).run(plan())
        by_id = {item["step_id"]: item for item in result["steps"]}
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(by_id["calculate"]["status"], "rejected")
        self.assertEqual(by_id["check"]["status"], "verified")
        self.assertEqual(by_id["synthesize"]["status"], "blocked")
        self.assertNotIn("synthesize", executed)
        self.assertEqual(by_id["synthesize"]["blocked_by"], ["calculate"])

    def test_executor_exception_is_quarantined_and_dependents_blocked(self):
        executed = []

        def executor(step, dependencies):
            executed.append(step["id"])
            if step["id"] == "collect":
                raise RuntimeError("private internal detail")
            return {"result": step["id"]}

        result = ReasoningWorkflowEngine(
            executor, lambda *args: {"passed": True, "score": 1.0}
        ).run(plan())
        by_id = {item["step_id"]: item for item in result["steps"]}
        self.assertEqual(by_id["collect"]["status"], "execution_error")
        self.assertEqual(by_id["calculate"]["status"], "blocked")
        self.assertEqual(by_id["check"]["status"], "blocked")
        self.assertEqual(by_id["synthesize"]["status"], "blocked")
        self.assertNotIn("private internal detail", repr(result))
        self.assertEqual(executed, ["collect"])

    def test_verifier_exception_fails_closed(self):
        def broken_verifier(*args):
            raise ConnectionError("secret endpoint")

        result = ReasoningWorkflowEngine(
            lambda step, deps: {"result": "candidate"}, broken_verifier
        ).run(plan())
        self.assertEqual(result["steps"][0]["status"], "verification_unavailable")
        self.assertNotIn("secret endpoint", repr(result))
        self.assertEqual(result["summary"]["verification_errors"], 1)
        self.assertEqual(result["steps"][1]["status"], "blocked")

    def test_invalid_verifier_contract_fails_closed(self):
        result = ReasoningWorkflowEngine(
            lambda step, deps: {"result": "candidate"},
            lambda *args: {"passed": "yes", "score": 1.0},
        ).run(plan())
        self.assertEqual(result["steps"][0]["status"], "verification_contract_error")
        self.assertEqual(result["steps"][1]["status"], "blocked")

    def test_below_threshold_is_not_verified(self):
        result = ReasoningWorkflowEngine(
            lambda step, deps: {"result": "candidate"},
            lambda *args: {"passed": True, "score": 0.74},
            minimum_score=0.75,
        ).run(plan())
        self.assertEqual(result["steps"][0]["status"], "rejected")
        self.assertIn("below the required threshold", result["steps"][0]["issues"][0])
        self.assertEqual(result["steps"][1]["status"], "blocked")

    def test_invalid_plan_shapes_are_rejected(self):
        invalid_plans = [
            {}, {"objective": "x", "steps": []},
            {"objective": "x", "steps": ["not a mapping"]},
            {"objective": "x", "steps": [{"id": "x", "description": "d"}]},
            {"objective": "x", "steps": [
                {"id": "x", "description": "d", "acceptance_criteria": ["c"]},
                {"id": "x", "description": "d", "acceptance_criteria": ["c"]},
            ]},
        ]
        for invalid in invalid_plans:
            with self.subTest(invalid=invalid), self.assertRaises((TypeError, ValueError)):
                validate_reasoning_workflow_plan(invalid)

    def test_unknown_dependency_is_rejected(self):
        invalid = {"objective": "x", "steps": [{
            "id": "first", "description": "d", "depends_on": ["missing"],
            "acceptance_criteria": ["c"],
        }]}
        with self.assertRaisesRegex(ValueError, "unknown dependency"):
            validate_reasoning_workflow_plan(invalid)

    def test_dependency_cycle_is_rejected(self):
        invalid = {"objective": "x", "steps": [
            {"id": "a", "description": "A", "depends_on": ["b"], "acceptance_criteria": ["c"]},
            {"id": "b", "description": "B", "depends_on": ["a"], "acceptance_criteria": ["c"]},
        ]}
        with self.assertRaisesRegex(ValueError, "cycle"):
            validate_reasoning_workflow_plan(invalid)

    def test_self_dependency_is_rejected(self):
        invalid = {"objective": "x", "steps": [{
            "id": "a", "description": "A", "depends_on": ["a"],
            "acceptance_criteria": ["c"],
        }]}
        with self.assertRaisesRegex(ValueError, "cannot depend on itself"):
            validate_reasoning_workflow_plan(invalid)

    def test_duplicate_dependencies_are_rejected(self):
        invalid = {"objective": "x", "steps": [
            {"id": "a", "description": "A", "depends_on": ["b", "b"], "acceptance_criteria": ["c"]},
            {"id": "b", "description": "B", "acceptance_criteria": ["c"]},
        ]}
        with self.assertRaisesRegex(ValueError, "duplicates"):
            validate_reasoning_workflow_plan(invalid)

    def test_step_count_is_bounded(self):
        many = {"objective": "x", "steps": [
            {"id": f"s{i}", "description": "d", "acceptance_criteria": ["c"]}
            for i in range(3)
        ]}
        with self.assertRaisesRegex(ValueError, "1..2"):
            validate_reasoning_workflow_plan(many, max_steps=2)

    def test_executor_must_return_bounded_non_empty_text(self):
        for bad_result in ("", "x" * 20, None):
            with self.subTest(bad_result=bad_result):
                result = ReasoningWorkflowEngine(
                    lambda *args: {"result": bad_result},
                    lambda *args: {"passed": True, "score": 1.0},
                    max_result_chars=10,
                ).run(plan())
                self.assertEqual(result["steps"][0]["status"], "execution_contract_error")
                self.assertEqual(result["steps"][1]["status"], "blocked")

    def test_invalid_callbacks_and_limits_are_rejected(self):
        with self.assertRaises(TypeError):
            ReasoningWorkflowEngine(None, lambda *args: {})
        with self.assertRaises(ValueError):
            ReasoningWorkflowEngine(lambda *args: {}, lambda *args: {}, minimum_score=2)
        with self.assertRaises(ValueError):
            ReasoningWorkflowEngine(lambda *args: {}, lambda *args: {}, max_steps=0)
        with self.assertRaises(ValueError):
            ReasoningWorkflowEngine(lambda *args: {}, lambda *args: {}, max_result_chars=0)

    def test_workflow_fingerprint_is_stable_and_content_sensitive(self):
        first = validate_reasoning_workflow_plan(plan())["workflow_id"]
        second = validate_reasoning_workflow_plan(plan())["workflow_id"]
        changed = plan()
        changed["objective"] = "Different objective"
        third = validate_reasoning_workflow_plan(changed)["workflow_id"]
        self.assertEqual(first, second)
        self.assertNotEqual(first, third)
        self.assertEqual(len(first), 64)

    def test_verifier_evidence_and_issues_are_bounded(self):
        result = ReasoningWorkflowEngine(
            lambda *args: {"result": "candidate"},
            lambda *args: {"passed": False, "score": 0.1, "evidence": ["x" * 501]},
        ).run(plan())
        self.assertEqual(result["steps"][0]["status"], "verification_contract_error")

    def test_completed_requires_every_step_to_be_verified(self):
        result = ReasoningWorkflowEngine(
            lambda step, deps: {"result": step["id"]},
            lambda step, answer, deps: {"passed": True, "score": 1.0},
        ).run(plan())
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["summary"]["total_steps"], 4)
        self.assertEqual(result["summary"]["verified"], 4)

    def test_executor_mutations_do_not_reach_verifier(self):
        verifier_inputs = []

        def executor(step, dependencies):
            step["id"] = "tampered"
            step["description"] = "tampered description"
            step["acceptance_criteria"].append("tampered criterion")
            dependencies["tamper"] = {"result": "injected"}
            return {"result": "candidate"}

        def verifier(step, result, dependencies):
            verifier_inputs.append((
                step["id"], step["description"],
                list(step["acceptance_criteria"]), sorted(dependencies),
            ))
            return {"passed": True, "score": 1.0}

        report = ReasoningWorkflowEngine(executor, verifier).run(plan())
        self.assertEqual(report["status"], "completed")
        self.assertEqual(verifier_inputs[0], (
            "collect", "Collect facts",
            ["Every fact has a source label"], [],
        ))
        self.assertEqual(verifier_inputs[1], (
            "calculate", "Calculate derived values",
            ["Calculations are reproducible"], ["collect"],
        ))
        self.assertTrue(all("tampered" not in str(item) for item in verifier_inputs))

    def test_extremely_large_integer_scores_fail_closed(self):
        huge = 10 ** 10000
        with self.assertRaises(ValueError):
            ReasoningWorkflowEngine(
                lambda *args: {}, lambda *args: {}, minimum_score=huge
            )
        report = ReasoningWorkflowEngine(
            lambda *args: {"result": "candidate"},
            lambda *args: {"passed": True, "score": huge},
        ).run(plan())
        self.assertEqual(report["steps"][0]["status"], "verification_contract_error")
        self.assertEqual(report["steps"][1]["status"], "blocked")


if __name__ == "__main__":
    unittest.main()
