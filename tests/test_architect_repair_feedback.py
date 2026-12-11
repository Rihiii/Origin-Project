"""Unit tests for bounded, evidence-based Architect repair feedback."""
import unittest

from src.origin.architect_reasoning import _format_execution_feedback


class ArchitectRepairFeedbackTests(unittest.TestCase):
    def test_compiler_and_test_output_are_both_preserved_for_repair(self):
        result = _format_execution_feedback({
            "status": "compile_or_test_failed",
            "return_code": 1,
            "stdout": "FAIL: test_boundary\nAssertionError: expected 4",
            "stderr": "Syntax error CS0103: The name 'value' does not exist",
        })
        self.assertEqual(result["failure_class"], "syntax")
        self.assertIn("FAIL: test_boundary", result["feedback"])
        self.assertIn("error CS0103", result["feedback"])
        self.assertIn("do not weaken or replace", result["feedback"])
        self.assertLessEqual(len(result["feedback"]), 4600)

    def test_behavior_failure_is_classified_from_stdout_when_stderr_is_empty(self):
        result = _format_execution_feedback({
            "status": "compile_or_test_failed",
            "return_code": 1,
            "stdout": "AssertionError: expected 10, actual 9",
            "stderr": "",
        })
        self.assertEqual(result["failure_class"], "behavior_mismatch")
        self.assertTrue(result["issues"])

    def test_infrastructure_failure_is_not_misclassified_as_code_bug(self):
        result = _format_execution_feedback({
            "status": "sandbox_unavailable",
            "return_code": None,
            "stdout": "",
            "stderr": "Docker daemon is unavailable",
        })
        self.assertEqual(result["failure_class"], "infrastructure_unavailable")
        self.assertIn("sandbox_unavailable", result["diagnostic"])

    def test_oversized_logs_are_bounded_and_keep_their_tails(self):
        result = _format_execution_feedback({
            "status": "compile_or_test_failed",
            "return_code": 1,
            "stdout": "x" * 5000 + "LAST_STDOUT",
            "stderr": "y" * 5000 + "LAST_STDERR",
        })
        self.assertLessEqual(len(result["diagnostic"]), 4200)
        self.assertLessEqual(len(result["feedback"]), 4600)
        self.assertIn("LAST_STDERR", result["feedback"])


if __name__ == "__main__":
    unittest.main()
