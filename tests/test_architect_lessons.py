"""Tests for evidence-gated Architect repair lessons."""
import json
import tempfile
import unittest
from pathlib import Path

from src.origin.architect_lessons import (ArchitectLessonStore, analyze_failure_evidence, classify_failure, diagnose_failure, evaluate_failure_hypothesis_evidence)


class ArchitectLessonStoreTests(unittest.TestCase):
    def test_only_passing_evaluator_results_can_be_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArchitectLessonStore(Path(directory) / "lessons.json")
            with self.assertRaisesRegex(ValueError, "only evaluator-passing"):
                store.add_verified_lesson(
                    language="python", category="fundamentals",
                    diagnostic="SyntaxError: invalid syntax",
                    evaluator_result={"passed": False, "status": "compile_or_test_failed"},
                )
            self.assertFalse(store.path.exists())

    def test_verified_lesson_is_retrieved_for_same_language_and_failure_class(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArchitectLessonStore(Path(directory) / "lessons.json")
            lesson = store.add_verified_lesson(
                language="python", category="fundamentals",
                diagnostic="solution.py:12: SyntaxError: invalid syntax",
                evaluator_result={"passed": True, "status": "passed", "return_code": 0},
            )
            self.assertTrue(lesson["verified"])
            found = store.retrieve(
                language="python", category="fundamentals",
                diagnostic="SyntaxError: invalid syntax near token",
            )
            self.assertEqual(len(found), 1)
            self.assertIn("smallest syntax correction", found[0]["repair_strategy"])
            self.assertEqual(store.retrieve(
                language="java", category="fundamentals",
                diagnostic="SyntaxError: invalid syntax",
            ), [])

    def test_store_never_persists_source_code_or_raw_test_content(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArchitectLessonStore(Path(directory) / "lessons.json")
            store.add_verified_lesson(
                language="cpp", category="fundamentals",
                diagnostic="solution.cpp:1: assertion failed SECRET_ASSERTION",
                evaluator_result={"passed": True, "status": "passed", "return_code": 0},
            )
            raw = store.path.read_text(encoding="utf-8")
            self.assertNotIn("SECRET_ASSERTION", raw)
            self.assertNotIn("solution.cpp", raw)
            self.assertNotIn("int add", raw)

    def test_duplicate_lesson_is_deduplicated(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArchitectLessonStore(Path(directory) / "lessons.json")
            args = dict(
                language="java", category="fundamentals",
                diagnostic="cannot find symbol method calculate",
                evaluator_result={"passed": True, "status": "passed", "return_code": 0},
            )
            store.add_verified_lesson(**args)
            store.add_verified_lesson(**args)
            payload = json.loads(store.path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["lessons"]), 1)

    def test_repeated_verified_successes_accumulate_approach_history(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArchitectLessonStore(Path(directory) / "lessons.json")
            common = dict(
                language="python", category="fundamentals",
                diagnostic="AssertionError: expected 4 actual 5",
                evaluator_result={"passed": True, "status": "passed", "return_code": 0},
            )
            store.add_verified_lesson(**common, approach="direct implementation")
            store.add_verified_lesson(**common, approach="boundary-first implementation")
            store.add_verified_lesson(**common, approach="direct implementation")

            found = store.retrieve_for_task(
                language="python", category="fundamentals"
            )
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["success_count"], 3)
            self.assertEqual(
                found[0]["successful_approaches"],
                ["direct implementation", "boundary-first implementation"],
            )
            self.assertEqual(found[0]["verification"]["status"], "passed")

    def test_store_rejects_malformed_approach_history(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lessons.json"
            store = ArchitectLessonStore(path)
            store.add_verified_lesson(
                language="python", category="fundamentals",
                diagnostic="SyntaxError: invalid syntax",
                evaluator_result={"passed": True, "status": "passed"},
                approach="direct",
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["lessons"][0]["success_count"] = 100001
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid success history"):
                store.retrieve_for_task(language="python", category="fundamentals")

    def test_task_retrieval_prefers_exact_category_and_only_verified_lessons(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArchitectLessonStore(Path(directory) / "lessons.json")
            store.add_verified_lesson(
                language="python", category="fundamentals",
                diagnostic="SyntaxError: invalid syntax",
                evaluator_result={"passed": True, "status": "passed", "return_code": 0},
            )
            store.add_verified_lesson(
                language="python", category="algorithms",
                diagnostic="AssertionError: expected 4 actual 5",
                evaluator_result={"passed": True, "status": "passed", "return_code": 0},
            )
            found = store.retrieve_for_task(
                language="python", category="fundamentals", limit=5
            )
            self.assertEqual(len(found), 2)
            self.assertTrue(found[0]["category_match"])
            self.assertFalse(found[1]["category_match"])
            self.assertTrue(all("repair_strategy" in item for item in found))
            self.assertEqual(store.retrieve_for_task(
                language="java", category="fundamentals"
            ), [])


    def test_stale_legacy_lesson_is_reported_without_refreshing_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lessons.json"
            store = ArchitectLessonStore(path)
            store.add_verified_lesson(
                language="python", category="fundamentals",
                diagnostic="AssertionError: expected 4 actual 5",
                evaluator_result={"passed": True, "status": "passed", "return_code": 0},
                approach="boundary checks",
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["lessons"][0].pop("verified_at")
            path.write_text(json.dumps(payload), encoding="utf-8")
            audit = store.audit_knowledge()
            self.assertEqual(len(audit["stale_lessons"]), 1)
            self.assertEqual(audit["stale_lessons"][0]["reason"], "missing_verification_timestamp")
            self.assertEqual(store.retrieve_for_task(language="python", category="fundamentals"), [])

    def test_contradictory_lessons_are_quarantined_from_retrieval(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lessons.json"
            store = ArchitectLessonStore(path)
            store.add_verified_lesson(
                language="python", category="fundamentals",
                diagnostic="AssertionError: expected 4 actual 5",
                evaluator_result={"passed": True, "status": "passed", "return_code": 0},
                approach="boundary checks",
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            duplicate = dict(payload["lessons"][0])
            duplicate["repair_strategy"] = "Conflicting repair strategy"
            payload["lessons"].append(duplicate)
            path.write_text(json.dumps(payload), encoding="utf-8")
            audit = store.audit_knowledge()
            self.assertEqual(len(audit["contradictions"]), 1)
            self.assertEqual(audit["contradictions"][0]["status"], "quarantined_until_reverified")
            self.assertEqual(store.retrieve_for_task(language="python", category="fundamentals"), [])
            self.assertEqual(store.retrieve_transfer_hints_for_task(language="java", category="fundamentals"), [])

    def test_cross_language_hints_are_explicitly_unverified_for_target(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArchitectLessonStore(Path(directory) / "lessons.json")
            store.add_verified_lesson(
                language="java", category="fundamentals",
                diagnostic="AssertionError: expected 4 actual 5",
                evaluator_result={"passed": True, "status": "passed", "return_code": 0},
                approach="java-specific repair label",
            )
            hints = store.retrieve_transfer_hints_for_task(
                language="python", category="fundamentals"
            )
            self.assertEqual(len(hints), 1)
            self.assertEqual(hints[0]["failure_class"], "behavior_mismatch")
            self.assertEqual(hints[0]["source_languages"], ["java"])
            self.assertEqual(hints[0]["target_language"], "python")
            self.assertEqual(hints[0]["evidence_status"], "verified_in_source_language_only")
            self.assertFalse(hints[0]["target_language_verified"])
            self.assertEqual(
                hints[0]["use_as"],
                "hypothesis_only_retest_with_target_language_host_evaluator",
            )
            self.assertNotIn("java-specific repair label", str(hints[0]))
            self.assertEqual(
                store.retrieve_transfer_hints_for_task(
                    language="java", category="fundamentals"
                ),
                [],
            )

    def test_failure_diagnosis_is_a_hypothesis_not_proof(self):
        diagnosis = diagnose_failure(
            "AssertionError: expected 4 actual 5; test failed",
            status="compile_or_test_failed",
        )
        self.assertEqual(diagnosis["failure_class"], "behavior_mismatch")
        self.assertEqual(diagnosis["confidence"], "medium")
        self.assertTrue(diagnosis["supporting_signals"])
        self.assertTrue(diagnosis["recommended_checks"])
        self.assertFalse(diagnosis["is_proven"])

    def test_infrastructure_status_overrides_textual_guess(self):
        diagnosis = diagnose_failure(
            "SyntaxError in generated output", status="sandbox_unavailable"
        )
        self.assertEqual(diagnosis["failure_class"], "infrastructure_unavailable")
        self.assertEqual(diagnosis["confidence"], "low")

    def test_failure_classifier_covers_common_classes(self):
        self.assertEqual(classify_failure("SyntaxError: invalid syntax"), "syntax")
        self.assertEqual(classify_failure("cannot find symbol"), "missing_symbol")
        self.assertEqual(classify_failure("TypeError: incompatible types"), "type_mismatch")
        self.assertEqual(classify_failure("AssertionError: expected 4 actual 5"), "behavior_mismatch")
        self.assertEqual(classify_failure("IndexError: out of range"), "runtime_error")


    def test_revalidation_tasks_propose_stale_lesson_checks_without_promoting_them(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lessons.json"
            store = ArchitectLessonStore(path)
            store.add_verified_lesson(
                language="python", category="fundamentals",
                diagnostic="AssertionError: expected 4 actual 5",
                evaluator_result={"passed": True, "status": "passed", "return_code": 0},
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["lessons"][0].pop("verified_at")
            path.write_text(json.dumps(payload), encoding="utf-8")

            tasks = store.propose_revalidation_tasks()
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0]["task_type"], "revalidate_stale_lesson")
            self.assertEqual(tasks[0]["target_language"], "python")
            self.assertEqual(tasks[0]["proposal_status"], "proposed_unverified")
            self.assertTrue(tasks[0]["counterexample_hypothesis"])
            self.assertIn("trusted host evaluator", " ".join(tasks[0]["verification_requirements"]))
            self.assertEqual(store.retrieve_for_task(language="python", category="fundamentals"), [])
            audit = store.audit_knowledge()
            self.assertEqual(len(audit["stale_lessons"]), 1)

    def test_revalidation_tasks_prioritize_conflicts_and_keep_them_quarantined(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lessons.json"
            store = ArchitectLessonStore(path)
            store.add_verified_lesson(
                language="java", category="fundamentals",
                diagnostic="AssertionError: expected 4 actual 5",
                evaluator_result={"passed": True, "status": "passed", "return_code": 0},
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            duplicate = dict(payload["lessons"][0])
            duplicate["id"] = "conflict-copy"
            duplicate["repair_strategy"] = "Contradictory strategy"
            payload["lessons"].append(duplicate)
            path.write_text(json.dumps(payload), encoding="utf-8")

            tasks = store.propose_revalidation_tasks()
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0]["task_type"], "resolve_contradictory_lessons")
            self.assertEqual(tasks[0]["target_language"], "java")
            self.assertEqual(len(tasks[0]["source_lesson_ids"]), 2)
            self.assertEqual(tasks[0]["evidence_status"], "contradictory_evidence_requires_resolution")
            self.assertEqual(store.retrieve_for_task(language="java", category="fundamentals"), [])

    def test_revalidation_task_limits_and_timezone_are_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArchitectLessonStore(Path(directory) / "lessons.json")
            with self.assertRaisesRegex(ValueError, "max_tasks"):
                store.propose_revalidation_tasks(max_tasks=0)
            with self.assertRaisesRegex(ValueError, "max_age_days"):
                store.propose_revalidation_tasks(max_age_days=0)
            from datetime import datetime
            with self.assertRaisesRegex(ValueError, "timezone-aware"):
                store.propose_revalidation_tasks(now=datetime(2026, 1, 1))




    def test_principle_hypotheses_require_multi_language_fresh_evidence_and_stay_unverified(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArchitectLessonStore(Path(directory) / "lessons.json")
            common = {"category": "fundamentals", "evaluator_result": {"passed": True, "status": "passed", "return_code": 0}}
            store.add_verified_lesson(language="python", diagnostic="AssertionError: expected 4 actual 5", **common)
            store.add_verified_lesson(language="java", diagnostic="AssertionError: expected 4 actual 5", **common)
            store.add_verified_lesson(language="csharp", diagnostic="AssertionError: expected 4 actual 5", **common)
            candidates = store.propose_principle_hypotheses()
            self.assertEqual(len(candidates), 1)
            candidate = candidates[0]
            self.assertEqual(candidate["failure_class"], "behavior_mismatch")
            self.assertEqual(candidate["source_languages"], ["csharp", "java", "python"])
            self.assertEqual(candidate["successful_evaluation_count"], 3)
            self.assertEqual(candidate["hypothesis_status"], "proposed_unverified")
            self.assertFalse(candidate["is_verified_principle"])
            self.assertTrue(candidate["counterexample_hypothesis"])
            self.assertTrue(any("counterexample" in item for item in candidate["verification_requirements"]))

    def test_principle_hypotheses_exclude_stale_and_conflicting_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lessons.json"
            store = ArchitectLessonStore(path)
            common = {"category": "fundamentals", "evaluator_result": {"passed": True, "status": "passed", "return_code": 0}}
            store.add_verified_lesson(language="python", diagnostic="AssertionError: expected 4 actual 5", **common)
            store.add_verified_lesson(language="java", diagnostic="AssertionError: expected 4 actual 5", **common)
            store.add_verified_lesson(language="csharp", diagnostic="AssertionError: expected 4 actual 5", **common)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["lessons"][0].pop("verified_at")
            payload["lessons"][1]["repair_strategy"] = "Conflicting strategy"
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(store.propose_principle_hypotheses(), [])

    def test_principle_challenges_generate_falsifiable_cases_without_verifying_hypothesis(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArchitectLessonStore(Path(directory) / "lessons.json")
            common = {"category": "fundamentals", "evaluator_result": {"passed": True, "status": "passed", "return_code": 0}}
            for language in ("python", "java", "csharp"):
                store.add_verified_lesson(
                    language=language,
                    diagnostic="AssertionError: expected 4 actual 5",
                    **common,
                )
            tasks = store.propose_principle_challenges()
            self.assertEqual(len(tasks), 1)
            task = tasks[0]
            self.assertEqual(task["task_type"], "falsify_principle_hypothesis")
            self.assertEqual(task["failure_class"], "behavior_mismatch")
            self.assertEqual(task["target_languages"], ["csharp", "java", "python"])
            self.assertGreaterEqual(len(task["challenge_cases"]), 2)
            self.assertTrue(any(case["case_id"] == "near_miss_counterexample" for case in task["challenge_cases"]))
            self.assertEqual(task["proposal_status"], "proposed_unverified")
            self.assertFalse(task["is_verified"])
            self.assertFalse(task["automatic_execution"])
            self.assertTrue(any("counterexample" in item for item in task["required_evaluation"]))

    def test_principle_challenge_task_limit_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArchitectLessonStore(Path(directory) / "lessons.json")
            with self.assertRaisesRegex(ValueError, "max_tasks"):
                store.propose_principle_challenges(max_tasks=0)

    def test_principle_hypothesis_thresholds_are_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArchitectLessonStore(Path(directory) / "lessons.json")
            with self.assertRaisesRegex(ValueError, "min_distinct_languages"):
                store.propose_principle_hypotheses(min_distinct_languages=1)
            with self.assertRaisesRegex(ValueError, "min_successes"):
                store.propose_principle_hypotheses(min_successes=1)
            with self.assertRaisesRegex(ValueError, "max_hypotheses"):
                store.propose_principle_hypotheses(max_hypotheses=0)



    def test_failure_analysis_separates_observations_from_unproven_hypotheses(self):
        report = analyze_failure_evidence(
            "solution.py:12: TypeError: incompatible types in assignment",
            status="compile_or_test_failed",
            language="python",
        )
        self.assertEqual(report["analysis_state"], "hypotheses_only")
        self.assertFalse(report["cause_proven"])
        self.assertFalse(report["repair_authorized"])
        self.assertEqual(report["observed_facts"]["language"], "python")
        self.assertGreaterEqual(len(report["hypotheses"]), 2)
        self.assertTrue(all(item["is_proven"] is False for item in report["hypotheses"]))
        self.assertTrue(report["hypotheses"][0]["supporting_observations"])

    def test_failure_analysis_bounds_hypotheses_and_rejects_invalid_limits(self):
        report = analyze_failure_evidence("AssertionError: expected 2 actual 3", max_hypotheses=1)
        self.assertEqual(len(report["hypotheses"]), 1)
        with self.assertRaisesRegex(ValueError, "max_hypotheses"):
            analyze_failure_evidence("failure", max_hypotheses=0)
        with self.assertRaises(TypeError):
            analyze_failure_evidence(123)


    def test_hypothesis_evidence_ranks_but_never_proves_a_cause(self):
        analysis = analyze_failure_evidence("TypeError: incompatible types", language="python")
        first, second = analysis["hypotheses"][:2]
        result = evaluate_failure_hypothesis_evidence(analysis, [
            {"hypothesis_id": first["hypothesis_id"], "outcome": "supports", "evidence_ref": "host-check-1"},
            {"hypothesis_id": second["hypothesis_id"], "outcome": "contradicts", "evidence_ref": "host-check-2"},
        ])
        self.assertEqual(result["leading_hypothesis_id"], first["hypothesis_id"])
        self.assertFalse(result["cause_proven"])
        self.assertFalse(result["repair_authorized"])
        self.assertEqual(result["evidence_authority"], "caller_asserted_not_authenticated")
        self.assertEqual(result["ranked_hypotheses"][0]["evidence_state"], "supported_by_observations")

    def test_conflicting_hypothesis_observations_remain_mixed(self):
        analysis = analyze_failure_evidence("AssertionError: expected 1 actual 2")
        target = analysis["hypotheses"][0]["hypothesis_id"]
        result = evaluate_failure_hypothesis_evidence(analysis, [
            {"hypothesis_id": target, "outcome": "supports", "evidence_ref": "check-a"},
            {"hypothesis_id": target, "outcome": "contradicts", "evidence_ref": "check-b"},
        ])
        row = next(item for item in result["ranked_hypotheses"] if item["hypothesis_id"] == target)
        self.assertEqual(row["evidence_state"], "mixed_evidence")
        self.assertFalse(result["cause_proven"])

    def test_hypothesis_evidence_requires_known_ids_and_unique_references(self):
        analysis = analyze_failure_evidence("SyntaxError: invalid syntax")
        target = analysis["hypotheses"][0]["hypothesis_id"]
        with self.assertRaisesRegex(ValueError, "unknown hypothesis"):
            evaluate_failure_hypothesis_evidence(analysis, [
                {"hypothesis_id": "unknown", "outcome": "supports", "evidence_ref": "e1"}
            ])
        with self.assertRaisesRegex(ValueError, "duplicate evidence_ref"):
            evaluate_failure_hypothesis_evidence(analysis, [
                {"hypothesis_id": target, "outcome": "supports", "evidence_ref": "e1"},
                {"hypothesis_id": target, "outcome": "contradicts", "evidence_ref": "e1"},
            ])
        self.assertEqual(
            evaluate_failure_hypothesis_evidence(analysis, [])["evaluation_state"],
            "insufficient_evidence",
        )

if __name__ == "__main__":
    unittest.main()
