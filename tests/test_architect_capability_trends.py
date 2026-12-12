"""Tests for evidence-gated Architect capability trend analysis."""
import hashlib
import json
import unittest

from src.origin.architect_capability_trends import analyze_architect_capability_trends


def make_entry(task_set, run, outcomes, *, split="test", language="python"):
    rows = [{
        "id": f"task-{index}", "language": language,
        "category": "reasoning" if index < 3 else "coding",
        "difficulty": "normal", "task_type": "implementation",
        "passed": bool(passed), "status": "passed" if passed else "failed",
    } for index, passed in enumerate(outcomes)]
    report = {
        "format": "origin-architect-polyglot-evaluation", "version": 1,
        "summary": {"complete": True, "benchmark_run": run}, "evaluation_split": split,
        "task_set_sha256": task_set, "results": rows,
    }
    canonical = json.dumps(report, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False)
    return {
        "format": "origin-architect-capability-store-entry", "version": 1,
        "evaluation_source": "host_independent", "evaluator_id": f"host-{run}",
        "report_id": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "report": report,
    }


class ArchitectCapabilityTrendTests(unittest.TestCase):
    def test_detects_improvement_on_identical_task_set(self):
        entries = [
            make_entry("a" * 64, 1, [False, False, False, False]),
            make_entry("a" * 64, 2, [True, True, True, False]),
        ]
        result = analyze_architect_capability_trends(entries)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["counts"]["improved"], 3)
        language = next(row for row in result["comparisons"]
                        if row["dimension"] == "language")
        self.assertEqual(language["status"], "improved")
        self.assertEqual(language["pass_rate_delta"], 0.75)
        self.assertEqual(len(language["previous_report_id"]), 64)

    def test_detects_regression_and_stability(self):
        result = analyze_architect_capability_trends([
            make_entry("b" * 64, 1, [True, True, True, True]),
            make_entry("b" * 64, 2, [False, False, False, False]),
        ])
        self.assertEqual(result["counts"]["regressed"], 3)
        self.assertEqual(result["counts"]["insufficient_evidence"], 1)
        self.assertEqual(sum(row["status"] == "regressed" for row in result["comparisons"]), 3)

        stable = analyze_architect_capability_trends([
            make_entry("c" * 64, 1, [True, False, True, False]),
            make_entry("c" * 64, 2, [True, False, True, False]),
        ])
        self.assertEqual(stable["counts"]["stable"], 3)

    def test_different_task_sets_are_never_compared(self):
        result = analyze_architect_capability_trends([
            make_entry("d" * 64, 1, [False, False, False]),
            make_entry("e" * 64, 2, [True, True, True]),
        ])
        self.assertEqual(result["status"], "insufficient_history")
        self.assertEqual(result["comparison_count"], 0)
        self.assertEqual(len(result["insufficient_comparisons"]), 2)

    def test_small_samples_are_insufficient_not_failure(self):
        result = analyze_architect_capability_trends([
            make_entry("f" * 64, 1, [False, False]),
            make_entry("f" * 64, 2, [True, False]),
        ])
        self.assertEqual(result["counts"]["insufficient_evidence"], 3)
        self.assertTrue(all(row["pass_rate_delta"] is None
                            for row in result["comparisons"]))

    def test_task_metadata_change_blocks_comparison(self):
        first = make_entry("1" * 64, 1, [False, False, False])
        second = make_entry("1" * 64, 2, [True, True, True])
        second["report"]["results"][0]["category"] = "different"
        canonical = json.dumps(second["report"], ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"), allow_nan=False)
        second["report_id"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        result = analyze_architect_capability_trends([first, second])
        self.assertEqual(result["comparison_count"], 0)
        self.assertEqual(result["insufficient_comparisons"][0]["reason"],
                         "task_metadata_changed")

    def test_rejects_tampered_report_hash_and_non_host_entries(self):
        entry = make_entry("2" * 64, 1, [True, True, True])
        entry["report"]["results"][0]["passed"] = False
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            analyze_architect_capability_trends([entry])
        entry = make_entry("3" * 64, 1, [True, True, True])
        entry["evaluation_source"] = "model_self_report"
        with self.assertRaisesRegex(ValueError, "host-evaluated"):
            analyze_architect_capability_trends([entry])

    def test_no_task_set_identity_is_excluded(self):
        entry = make_entry("4" * 64, 1, [True, True, True])
        entry["report"].pop("task_set_sha256")
        canonical = json.dumps(entry["report"], ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"), allow_nan=False)
        entry["report_id"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        result = analyze_architect_capability_trends([entry])
        self.assertEqual(result["excluded_reports_without_comparable_identity"], 1)
        self.assertEqual(result["status"], "insufficient_history")


if __name__ == "__main__":
    unittest.main()
