"""Tests for evidence-gated Architect repair lessons."""
import json
import tempfile
import unittest
from pathlib import Path

from src.origin.architect_lessons import ArchitectLessonStore, classify_failure, diagnose_failure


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
            self.assertEqual(len(store.retrieve_for_task(language="python", category="fundamentals")), 1)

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


if __name__ == "__main__":
    unittest.main()
