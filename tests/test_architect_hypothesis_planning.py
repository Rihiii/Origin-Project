"""Tests for safe, cost-aware Architect hypothesis check planning and evaluation."""
import unittest

from src.origin.architect_hypothesis_planning import (
    decide_hypothesis_investigation_next_step,
    evaluate_discriminating_check_results,
    plan_discriminating_checks,
)


class ArchitectHypothesisPlanningTests(unittest.TestCase):
    def setUp(self):
        self.analysis = {"format": "origin-architect-failure-analysis", "hypotheses": [
            {"hypothesis_id": "h1"}, {"hypothesis_id": "h2"}, {"hypothesis_id": "h3"}
        ]}
        self.checks = [
            {"check_id": "cheap", "description": "Focused interface check", "estimated_cost": 1,
             "expected_outcomes": {"h1": "pass", "h2": "fail"}},
            {"check_id": "second", "description": "Boundary check", "estimated_cost": 1,
             "expected_outcomes": {"h2": "pass", "h3": "fail"}},
        ]

    def test_selects_cost_effective_checks_and_reports_coverage(self):
        checks = self.checks + [
            {"check_id": "expensive", "description": "Broad integration check", "estimated_cost": 10,
             "expected_outcomes": {"h1": "pass", "h2": "fail", "h3": "fail"}}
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
        with self.assertRaisesRegex(ValueError, "estimated_cost"):
            plan_discriminating_checks(self.analysis, [{**base, "estimated_cost": 10 ** 1000}])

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

    def test_evaluates_reported_results_against_predictions(self):
        plan = plan_discriminating_checks(self.analysis, self.checks)
        result = evaluate_discriminating_check_results(self.analysis, plan, [
            {"check_id": "cheap", "actual_outcome": "pass", "evidence_ref": "run-001"}
        ])
        self.assertEqual(result["result_summary"]["predictions_matched"], 1)
        self.assertEqual(result["result_summary"]["predictions_mismatched"], 1)
        self.assertEqual(result["result_summary"]["not_reported_check_ids"], ["second"])
        self.assertFalse(result["cause_proven"])
        self.assertFalse(result["repair_authorized"])
        self.assertEqual(result["evidence_authority"], "caller_reported_results_not_authenticated")
        self.assertTrue(result["human_review_required"])
        self.assertFalse(result["trusted_evidence_verified"])

    def test_unknown_or_duplicate_result_is_rejected(self):
        plan = plan_discriminating_checks(self.analysis, self.checks)
        with self.assertRaisesRegex(ValueError, "unknown or unplanned"):
            evaluate_discriminating_check_results(self.analysis, plan, [
                {"check_id": "not-planned", "actual_outcome": "pass", "evidence_ref": "r1"}
            ])
        row = {"check_id": "cheap", "actual_outcome": "pass", "evidence_ref": "r1"}
        with self.assertRaisesRegex(ValueError, "duplicate check result"):
            evaluate_discriminating_check_results(self.analysis, plan, [row, row])

    def test_inconclusive_result_does_not_rank_hypotheses(self):
        plan = plan_discriminating_checks(self.analysis, self.checks)
        result = evaluate_discriminating_check_results(self.analysis, plan, [
            {"check_id": "cheap", "actual_outcome": "inconclusive", "evidence_ref": "r1"}
        ])
        self.assertEqual(result["result_summary"]["inconclusive_checks"], 1)
        self.assertEqual(result["evaluation_state"], "insufficient_evidence")

    def test_rejects_unrecognized_actual_outcome_instead_of_treating_typo_as_counterexample(self):
        plan = plan_discriminating_checks(self.analysis, self.checks)
        with self.assertRaisesRegex(ValueError, "match a predicted outcome"):
            evaluate_discriminating_check_results(self.analysis, plan, [
                {"check_id": "cheap", "actual_outcome": "pas", "evidence_ref": "r1"}
            ])

    def test_decision_continues_when_planned_checks_remain(self):
        plan = plan_discriminating_checks(self.analysis, self.checks)
        evaluation = evaluate_discriminating_check_results(self.analysis, plan, [])
        decision = decide_hypothesis_investigation_next_step(self.analysis, plan, evaluation)
        self.assertEqual(decision["decision"], "continue_investigation")
        self.assertFalse(decision["cause_proven"])
        self.assertFalse(decision["repair_authorized"])

    def test_decision_requests_replanning_after_weak_reported_results(self):
        plan = plan_discriminating_checks(self.analysis, self.checks)
        results = [
            {"check_id": item["check_id"], "actual_outcome": "inconclusive", "evidence_ref": f"r-{item['check_id']}"}
            for item in plan["selected_checks"]
        ]
        evaluation = evaluate_discriminating_check_results(self.analysis, plan, results)
        decision = decide_hypothesis_investigation_next_step(self.analysis, plan, evaluation)
        self.assertEqual(decision["decision"], "replan_required")
        self.assertFalse(decision["execution_authorized"])

    def test_decision_keeps_caller_reported_evidence_provisional(self):
        plan = plan_discriminating_checks(self.analysis, self.checks)
        results = [
            {"check_id": item["check_id"], "actual_outcome": next(iter(item["expected_outcomes"].values())),
             "evidence_ref": f"r-{item['check_id']}"}
            for item in plan["selected_checks"]
        ]
        evaluation = evaluate_discriminating_check_results(self.analysis, plan, results)
        decision = decide_hypothesis_investigation_next_step(
            self.analysis, plan, evaluation, minimum_support=1, minimum_margin=0, minimum_pair_coverage=0
        )
        self.assertEqual(decision["decision"], "provisional_candidate_for_human_review")
        self.assertTrue(decision["human_review_required"])
        self.assertFalse(decision["cause_proven"])
        self.assertFalse(decision["repair_authorized"])

    def test_trusted_host_verifier_can_complete_review_without_human(self):
        plan = plan_discriminating_checks(self.analysis, self.checks)
        results = [
            {"check_id": item["check_id"], "actual_outcome": next(iter(item["expected_outcomes"].values())),
             "evidence_ref": f"trusted-run-{item['check_id']}"}
            for item in plan["selected_checks"]
        ]
        evaluation = evaluate_discriminating_check_results(self.analysis, plan, results)
        decision = decide_hypothesis_investigation_next_step(
            self.analysis, plan, evaluation,
            minimum_support=1, minimum_margin=0, minimum_pair_coverage=0,
            trusted_evidence_verifier=lambda _evaluation, _plan: True,
        )
        self.assertEqual(decision["decision"], "autonomous_review_complete")
        self.assertTrue(decision["trusted_evidence_verified"])
        self.assertFalse(decision["human_review_required"])
        self.assertFalse(decision["cause_proven"])
        self.assertFalse(decision["repair_authorized"])
        self.assertFalse(decision["execution_authorized"])

    def test_trusted_verifier_failure_keeps_human_review_required(self):
        plan = plan_discriminating_checks(self.analysis, self.checks)
        results = [
            {"check_id": item["check_id"], "actual_outcome": next(iter(item["expected_outcomes"].values())),
             "evidence_ref": f"run-{item['check_id']}"}
            for item in plan["selected_checks"]
        ]
        evaluation = evaluate_discriminating_check_results(self.analysis, plan, results)
        decision = decide_hypothesis_investigation_next_step(
            self.analysis, plan, evaluation,
            minimum_support=1, minimum_margin=0, minimum_pair_coverage=0,
            trusted_evidence_verifier=lambda _evaluation, _plan: False,
        )
        self.assertEqual(decision["decision"], "provisional_candidate_for_human_review")
        self.assertTrue(decision["human_review_required"])
        self.assertFalse(decision["trusted_evidence_verified"])

    def test_trusted_verifier_exception_fails_closed(self):
        plan = plan_discriminating_checks(self.analysis, self.checks)
        results = [
            {"check_id": item["check_id"], "actual_outcome": next(iter(item["expected_outcomes"].values())),
             "evidence_ref": f"run-{item['check_id']}"}
            for item in plan["selected_checks"]
        ]
        evaluation = evaluate_discriminating_check_results(self.analysis, plan, results)
        def broken_verifier(_evaluation, _plan):
            raise RuntimeError("verifier unavailable")
        decision = decide_hypothesis_investigation_next_step(
            self.analysis, plan, evaluation,
            minimum_support=1, minimum_margin=0, minimum_pair_coverage=0,
            trusted_evidence_verifier=broken_verifier,
        )
        self.assertTrue(decision["human_review_required"])
        self.assertFalse(decision["trusted_evidence_verified"])

    def test_decision_rejects_invalid_thresholds(self):
        plan = plan_discriminating_checks(self.analysis, self.checks)
        evaluation = evaluate_discriminating_check_results(self.analysis, plan, [])
        with self.assertRaisesRegex(ValueError, "minimum_support"):
            decide_hypothesis_investigation_next_step(self.analysis, plan, evaluation, minimum_support=0)
        with self.assertRaisesRegex(ValueError, "minimum_pair_coverage"):
            decide_hypothesis_investigation_next_step(self.analysis, plan, evaluation, minimum_pair_coverage=float("nan"))

    def test_result_requires_valid_plan(self):
        with self.assertRaisesRegex(ValueError, "plan_only"):
            evaluate_discriminating_check_results(self.analysis, {}, [])


if __name__ == "__main__":
    unittest.main()
