"""Tests for Origin Oracle's human evaluation rubric."""
import tempfile
import unittest
from pathlib import Path

from src.origin.oracle_evaluation import (
    ORACLE_DIMENSIONS,
    audit_oracle_reviews,
    load_oracle_reviews,
    validate_oracle_review,
    write_oracle_report,
)


def review(case="case-1", candidate="oracle-a", reviewer="reviewer-1", category="deep_analysis", offset=0):
    return {
        "case_id": case,
        "candidate_id": candidate,
        "category": category,
        "reviewer": reviewer,
        "response": "A detailed response grounded in the provided context.",
        "scores": {dimension: 3 + offset for dimension in ORACLE_DIMENSIONS},
        "notes": "The answer is coherent and the reasoning is adequately supported.",
    }


class OracleEvaluationTests(unittest.TestCase):
    def test_valid_review(self):
        result = validate_oracle_review(review())
        self.assertEqual(result["scores"]["coherence"], 3)

    def test_requires_all_five_dimensions(self):
        item = review()
        del item["scores"]["faithfulness"]
        with self.assertRaises(ValueError):
            validate_oracle_review(item)

    def test_rejects_out_of_range_and_boolean_scores(self):
        for score in (0, 6, True, 3.5):
            item = review()
            item["scores"]["coherence"] = score
            with self.subTest(score=score), self.assertRaises((ValueError, TypeError)):
                validate_oracle_review(item)

    def test_requires_meaningful_reviewer_notes(self):
        item = review()
        item["notes"] = "ok"
        with self.assertRaises(ValueError):
            validate_oracle_review(item)

    def test_rejects_unknown_category(self):
        item = review()
        item["category"] = "general"
        with self.assertRaises(ValueError):
            validate_oracle_review(item)

    def test_aggregates_by_candidate_category_and_dimension(self):
        report = audit_oracle_reviews([
            review(case="case-1", candidate="oracle-a", offset=0),
            review(case="case-2", candidate="oracle-a", offset=1),
            review(case="case-1", candidate="oracle-b", offset=1),
        ])
        self.assertEqual(report["summary"]["reviews"], 3)
        self.assertEqual(report["summary"]["unique_cases"], 2)
        self.assertEqual(report["summary"]["candidates"], 2)
        self.assertEqual(report["summary"]["paired_case_count"], 1)
        self.assertEqual(report["candidates"]["oracle-a"]["mean_scores"]["overall"], 3.5)
        self.assertEqual(report["candidates"]["oracle-b"]["mean_scores"]["faithfulness"], 4.0)

    def test_paired_comparison_uses_only_shared_reviewers(self):
        report = audit_oracle_reviews([
            review(case="case-paired", candidate="oracle-a", reviewer="reviewer-1", offset=1),
            review(case="case-paired", candidate="oracle-b", reviewer="reviewer-1", offset=0),
            review(case="case-paired", candidate="oracle-a", reviewer="reviewer-2", offset=1),
            review(case="case-paired", candidate="oracle-b", reviewer="reviewer-3", offset=0),
        ])
        comparison = report["paired_comparisons"]["oracle-a vs oracle-b"]
        self.assertEqual(comparison["paired_review_count"], 1)
        self.assertEqual(comparison["mean_score_delta"]["overall"], 1.0)
        self.assertEqual(report["summary"]["paired_case_count"], 1)
        self.assertEqual(report["summary"]["paired_review_count"], 1)

    def test_paired_comparison_weights_cases_equally(self):
        rows = []
        for reviewer in ("reviewer-1", "reviewer-2", "reviewer-3"):
            rows.append(review(case="case-one", candidate="oracle-a", reviewer=reviewer, offset=1))
            rows.append(review(case="case-one", candidate="oracle-b", reviewer=reviewer, offset=0))
        rows.extend([
            review(case="case-two", candidate="oracle-a", reviewer="reviewer-4", offset=2),
            review(case="case-two", candidate="oracle-b", reviewer="reviewer-4", offset=0),
        ])
        report = audit_oracle_reviews(rows)
        comparison = report["paired_comparisons"]["oracle-a vs oracle-b"]
        # Case one delta=1, case two delta=2: equal-case mean is 1.5.
        self.assertEqual(comparison["mean_score_delta"]["overall"], 1.5)
        self.assertEqual(comparison["paired_case_count"], 2)
        self.assertEqual(comparison["paired_review_count"], 4)
        self.assertEqual(len(comparison["per_case"]), 2)

    def test_disjoint_reviewers_do_not_create_paired_comparison(self):
        report = audit_oracle_reviews([
            review(case="case-unpaired", candidate="oracle-a", reviewer="reviewer-1"),
            review(case="case-unpaired", candidate="oracle-b", reviewer="reviewer-2"),
        ])
        self.assertEqual(report["paired_case_count"], 0)
        self.assertEqual(report["paired_comparisons"], {})
        self.assertEqual(report["summary"]["paired_review_count"], 0)

    def test_rejects_category_mismatch_within_case(self):
        first = review(case="case-shared", candidate="oracle-a", category="deep_analysis")
        second = review(case="case-shared", candidate="oracle-b", category="conversation")
        with self.assertRaisesRegex(ValueError, "same category"):
            audit_oracle_reviews([first, second])

    def test_rejects_different_candidate_response_across_reviewers(self):
        first = review(case="case-shared", candidate="oracle-a", reviewer="reviewer-1")
        second = review(case="case-shared", candidate="oracle-a", reviewer="reviewer-2")
        second["response"] = "A different response from the same candidate."
        with self.assertRaisesRegex(ValueError, "identical across reviewers"):
            audit_oracle_reviews([first, second])

    def test_normalizes_response_outer_whitespace(self):
        first = review(case="case-shared", candidate="oracle-a", reviewer="reviewer-1")
        second = review(case="case-shared", candidate="oracle-a", reviewer="reviewer-2")
        second["response"] = "  " + second["response"] + "  "
        report = audit_oracle_reviews([first, second])
        self.assertEqual(report["summary"]["reviews"], 2)

    def test_rejects_duplicate_review_from_same_reviewer(self):
        item = review()
        with self.assertRaises(ValueError):
            audit_oracle_reviews([item, item])

    def test_requires_at_least_one_review(self):
        with self.assertRaises(ValueError):
            audit_oracle_reviews([])

    def test_loads_jsonl_and_writes_report(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "reviews.jsonl"
            output = Path(folder) / "reports" / "oracle.json"
            import json
            source.write_text(json.dumps(review(), ensure_ascii=False) + "\n", encoding="utf-8")
            report = audit_oracle_reviews(load_oracle_reviews(source))
            write_oracle_report(report, output)
            self.assertTrue(output.is_file())
            self.assertEqual(report["summary"]["reviews"], 1)


if __name__ == "__main__":
    unittest.main()
