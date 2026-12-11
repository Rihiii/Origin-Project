"""Tests for evidence-based Architect capability diagnostics."""
import unittest

from src.origin.architect_capability import assess_architect_capabilities


def python_report(rows, *, complete=True):
    return {
        "format": "origin-architect-benchmark",
        "version": 1,
        "evaluation_split": "validation",
        "task_set_sha256": "a" * 64,
        "summary": {"complete": complete},
        "results": rows,
    }


def polyglot_report(rows, *, complete=True):
    return {
        "format": "origin-architect-polyglot-evaluation",
        "version": 1,
        "summary": {"complete": complete},
        "results": rows,
    }


class ArchitectCapabilityAssessmentTests(unittest.TestCase):
    def test_reports_language_rates_and_prioritized_failure_actions(self):
        report = python_report([
            {"id": "py-1", "category": "algorithms", "difficulty": "easy",
             "task_type": "implementation", "passed": False, "status": "failed"},
            {"id": "py-2", "category": "algorithms", "difficulty": "medium",
             "task_type": "debugging", "passed": False, "status": "failed"},
            {"id": "py-3", "category": "fundamentals", "difficulty": "easy",
             "task_type": "implementation", "passed": True, "status": "passed"},
            {"id": "py-4", "category": "fundamentals", "difficulty": "hard",
             "task_type": "implementation", "passed": True, "status": "passed"},
        ])
        result = assess_architect_capabilities([report])
        python = result["languages"]["python"]
        self.assertEqual(python["status"], "assessed")
        self.assertEqual(python["pass_rate"], 0.5)
        self.assertEqual(python["breakdown"]["category"]["algorithms"]["failed"], 2)
        self.assertEqual(result["prioritized_improvement_plans"][0]["severity"], "moderate")
        self.assertEqual(
            result["prioritized_improvement_plans"][0]["evidence_task_ids"],
            ["py-1", "py-2"],
        )
        self.assertEqual(result["languages"]["java"]["status"], "not_evaluated")

    def test_polyglot_evidence_is_separated_by_language(self):
        rows = []
        for language in ("java", "csharp", "cpp"):
            for index in range(3):
                rows.append({
                    "id": f"{language}-{index}", "language": language,
                    "category": "fundamentals", "difficulty": "easy",
                    "task_type": "implementation", "passed": index != 0,
                    "status": "passed" if index else "compile_or_test_failed",
                })
        result = assess_architect_capabilities([polyglot_report(rows)])
        self.assertEqual(result["languages"]["java"]["tasks"], 3)
        self.assertEqual(result["languages"]["csharp"]["pass_rate"], 2 / 3)
        self.assertEqual(result["languages"]["cpp"]["status"], "assessed")
        self.assertEqual(result["languages"]["python"]["status"], "not_evaluated")
        self.assertEqual(len(result["prioritized_improvement_plans"]), 3)

    def test_small_samples_are_insufficient_not_negative(self):
        report = python_report([
            {"id": "one", "passed": False, "status": "failed"},
            {"id": "two", "passed": False, "status": "failed"},
        ])
        result = assess_architect_capabilities([report])
        self.assertEqual(result["languages"]["python"]["status"], "insufficient_evidence")
        self.assertEqual(result["prioritized_improvement_plans"], [])
        self.assertEqual(result["languages"]["python"]["pass_rate"], 0.0)

    def test_incomplete_reports_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "complete"):
            assess_architect_capabilities([python_report([], complete=False)])

    def test_invalid_language_and_non_boolean_result_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported language"):
            assess_architect_capabilities([polyglot_report([
                {"id": "x", "language": "rust", "passed": True, "status": "passed"},
            ])])
        with self.assertRaisesRegex(ValueError, "boolean passed"):
            assess_architect_capabilities([python_report([
                {"id": "x", "passed": 1, "status": "passed"},
            ])])

    def test_duplicate_task_ids_across_reports_are_rejected(self):
        report = python_report([
            {"id": "same", "passed": True, "status": "passed"},
        ])
        with self.assertRaisesRegex(ValueError, "unique across"):
            assess_architect_capabilities([report, report])

    def test_no_score_is_fabricated_and_evidence_is_fingerprinted(self):
        report = python_report([
            {"id": f"task-{index}", "passed": True, "status": "passed"}
            for index in range(3)
        ])
        result = assess_architect_capabilities([report])
        self.assertNotIn("iq", result)
        self.assertNotIn("intelligence_score", result)
        self.assertEqual(len(result["evidence"]["report_fingerprints_sha256"][0]), 64)
        self.assertEqual(result["evidence_source"], "host_evaluated_benchmark_reports")

    def test_minimum_evidence_must_be_positive_integer(self):
        report = python_report([
            {"id": f"task-{index}", "passed": True, "status": "passed"}
            for index in range(3)
        ])
        for invalid in (0, -1, True, 1.5):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    assess_architect_capabilities([report], minimum_evidence=invalid)


if __name__ == "__main__":
    unittest.main()
