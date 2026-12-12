"""Tests for safe, cost-aware Architect hypothesis check planning."""
import unittest

from src.origin.architect_hypothesis_planning import plan_discriminating_checks


class ArchitectHypothesisPlanningTests(unittest.TestCase):
    def setUp(self):
        self.analysis = {"hypotheses": [
            {"hypothesis_id": "h1"}, {"hypothesis_id": "h2"}, {"hypothesis_id": "h3"}
        ]}

    def test_selects_check_with_best_pair_separation_per_cost(self):
        checks = [
            {"check_id": "expensive", "description": "Broad integration check", "estimated_cost": 10,
             "expected_outcomes": {"h1": "pass", "h2": "fail", "h3": "fail"}},
            {"check_id": "cheap", "description": "Focused interface check", "estimated_cost": 1,
             "expected_outcomes": {"h1": "pass", "h2": "fail"}},
            {"check_id": "second", "description": "Boundary check", "estimated_cost": 1,
             "expected_outcomes": {"h2": "pass", "h3": "fail"}},
        ]
        result = plan_discriminating_checks(self.analysis, checks, max_plan_size=2)
        self.assertEqual([item["check_id"] for item in result["selected_checks"]], ["cheap", "second"])
        self.assertEqual(result["separable_pair_count"], 2)
        self.assertEqual(result["planning_state"], "plan_only")
        self.assertFalse(result["execution_authorized"])
        self.assertFalse(result["cause_proven"])

    def test_ties_are_deterministic_by_check_id(self):
        checks = [
            {"check_id": "z", "description": "Check Z", "estimated_cost": 1, "expected_outcomes": {"h1": "a", "h2": "b"}},
            {"check_id": "a", "description": "Check A", "estimated_cost": 1, "expected_outcomes": {"h1": "a", "h2": "b"}},
        ]
        result = plan_discriminating_checks({"hypotheses": [{"hypothesis_id": "h1"}, {"hypothesis_id": "h2"}]}, checks)
        self.assertEqual(result["selected_checks"][0]["check_id"], "a")

    def test_rejects_unknown_ids_duplicate_checks_and_invalid_cost(self):
        base = {"check_id": "x", "description": "Check", "estimated_cost": 1, "expected_outcomes": {"h1": "a", "h2": "b"}}
        with self.assertRaisesRegex(ValueError, "unknown hypothesis"):
            plan_discriminating_checks(self.analysis, [{**base, "expected_outcomes": {"h1": "a", "unknown": "b"}}])
        with self.assertRaisesRegex(ValueError, "duplicate check_id"):
            plan_discriminating_checks(self.analysis, [base, base])
        with self.assertRaisesRegex(ValueError, "estimated_cost"):
            plan_discriminating_checks(self.analysis, [{**base, "estimated_cost": float("nan")}])

    def test_no_discriminating_checks_returns_insufficient_evidence(self):
        result = plan_discriminating_checks(self.analysis, [])
        self.assertEqual(result["planning_state"], "insufficient_evidence")
        self.assertEqual(result["selected_checks"], [])
        self.assertFalse(result["execution_authorized"])

    def test_enforces_plan_size_and_input_bounds(self):
        with self.assertRaisesRegex(ValueError, "max_plan_size"):
            plan_discriminating_checks(self.analysis, [], max_plan_size=11)
        with self.assertRaisesRegex(ValueError, "at most 100"):
            plan_discriminating_checks(self.analysis, [{}] * 101)


if __name__ == "__main__":
    unittest.main()
