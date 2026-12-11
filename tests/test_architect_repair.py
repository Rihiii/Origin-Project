"""Tests for the bounded multilingual Architect repair loop."""
import json
import unittest

from src.origin.architect_lessons import ArchitectLessonStore
from src.origin.architect_repair import (
    build_architect_repair_prompt,
    repair_architect_project,
)


class ArchitectRepairTests(unittest.TestCase):
    def task(self):
        return {
            "id": "cpp-add",
            "language": "cpp",
            "category": "fundamentals",
            "difficulty": "easy",
            "task_type": "implementation",
            "prompt": "Implement add(a, b) and return the sum.",
            "starter_code": "int add(int a, int b);",
            "tests": (
                '#include <cassert>\n'
                'int main() { assert(add(1, 2) == 3); '
                '/* SECRET_TEST_DETAILS */ return 0; }\n'
            ),
        }

    def files(self):
        return {
            "solution.cpp": "int add(int a, int b) { return 0; }\n",
            "__origin_tests__/origin_tests.cpp": self.task()["tests"],
        }

    def test_repair_prompt_never_includes_test_harness_or_test_source(self):
        prompt = build_architect_repair_prompt(
            self.task(),
            self.files(),
            {
                "status": "compile_or_test_failed",
                "return_code": 1,
                "stderr": "solution.cpp:1: error: missing implementation\n"
                "__origin_tests__/origin_tests.cpp:2: SECRET_TEST_DETAILS\n"
                "hidden assertion source continuation\n",
                "stdout": "must not be included",
            },
            attempt=1,
        )
        self.assertIn("solution.cpp", prompt)
        self.assertIn("missing implementation", prompt)
        self.assertIn("Static project architecture", prompt)
        self.assertIn("dependency_graph", prompt)
        self.assertNotIn("SECRET_TEST_DETAILS", prompt)
        self.assertNotIn("hidden assertion source continuation", prompt)
        self.assertNotIn("must not be included", prompt)
        self.assertNotIn("origin_tests.cpp", prompt)

    def test_failed_project_is_repaired_and_retested_without_changing_harness(self):
        evaluations = [
            {
                "passed": False, "status": "compile_or_test_failed",
                "return_code": 1, "stderr": "solution.cpp:1: error: return value is wrong",
            },
            {
                "passed": True, "status": "passed",
                "return_code": 0, "stderr": "",
            },
        ]
        prompts = []
        def generate(prompt):
            prompts.append(prompt)
            return json.dumps({
                "solution.cpp": "int add(int a, int b) { return a + b; }\n"
            })
        def evaluate(language, files, **kwargs):
            self.assertEqual(language, "cpp")
            self.assertEqual(files["__origin_tests__/origin_tests.cpp"], self.task()["tests"])
            return evaluations.pop(0)

        report = repair_architect_project(
            self.task(), self.files(), generate=generate, evaluate=evaluate,
            max_attempts=2,
        )
        self.assertTrue(report["passed"])
        self.assertEqual(report["repair_attempts"], 1)
        self.assertEqual(report["stop_reason"], "repaired_and_passed")
        self.assertEqual(len(prompts), 1)
        self.assertIn("return value is wrong", prompts[0])
        self.assertNotIn("SECRET_TEST_DETAILS", prompts[0])
        self.assertIn("return a + b", report["project_files"]["solution.cpp"])

    def test_sandbox_unavailable_stops_without_requesting_a_repair(self):
        calls = []
        report = repair_architect_project(
            self.task(), self.files(),
            generate=lambda prompt: calls.append(prompt) or "{}",
            evaluate=lambda *args, **kwargs: {
                "passed": False, "status": "sandbox_unavailable",
                "return_code": None, "stderr": "Docker is unavailable",
            },
            max_attempts=3,
        )
        self.assertFalse(report["passed"])
        self.assertEqual(report["stop_reason"], "sandbox_unavailable")
        self.assertEqual(calls, [])
        self.assertEqual(report["repair_attempts"], 0)

    def test_invalid_repair_output_is_bounded_and_recorded(self):
        report = repair_architect_project(
            self.task(), self.files(),
            generate=lambda prompt: "not-json",
            evaluate=lambda *args, **kwargs: {
                "passed": False, "status": "compile_or_test_failed",
                "return_code": 1, "stderr": "compile error",
            },
            max_attempts=1,
        )
        self.assertFalse(report["passed"])
        self.assertEqual(report["stop_reason"], "invalid_repair_output")
        self.assertEqual(report["attempts"][-1]["result"]["status"], "invalid_repair_output")


    def test_verified_lesson_is_saved_and_reused_on_next_repair(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            store = ArchitectLessonStore(Path(directory) / "lessons.json")
            calls = []
            def evaluate(language, files, **kwargs):
                calls.append(dict(files))
                if len(calls) in (1, 3):
                    return {
                        "passed": False, "status": "compile_or_test_failed",
                        "return_code": 1, "stderr": "solution.cpp:1: syntax error",
                    }
                return {"passed": True, "status": "passed", "return_code": 0, "stderr": ""}

            prompts = []
            def generate(prompt):
                prompts.append(prompt)
                return json.dumps({"solution.cpp": "int add(int a, int b) { return a + b; }"})

            first = repair_architect_project(
                self.task(), self.files(), generate=generate, evaluate=evaluate,
                max_attempts=1, lesson_store=store,
            )
            second = repair_architect_project(
                self.task(), self.files(), generate=generate, evaluate=evaluate,
                max_attempts=1, lesson_store=store,
            )
            self.assertTrue(first["passed"])
            self.assertTrue(second["passed"])
            self.assertEqual(len(store.retrieve(
                language="cpp", category="fundamentals", diagnostic="syntax error"
            )), 1)
            self.assertIn("Verified reusable repair lessons", prompts[1])
            self.assertIn("smallest syntax correction", prompts[1])


    def test_lesson_store_failure_does_not_undo_verified_repair(self):
        class BrokenStore:
            def retrieve(self, **kwargs):
                return []
            def add_verified_lesson(self, **kwargs):
                raise OSError("disk is read-only")
        evaluations = [
            {"passed": False, "status": "compile_or_test_failed", "stderr": "syntax error"},
            {"passed": True, "status": "passed", "return_code": 0},
        ]
        report = repair_architect_project(
            self.task(), self.files(),
            generate=lambda prompt: json.dumps({
                "solution.cpp": "int add(int a, int b) { return a + b; }"
            }),
            evaluate=lambda *args, **kwargs: evaluations.pop(0),
            max_attempts=1,
            lesson_store=BrokenStore(),
        )
        self.assertTrue(report["passed"])
        self.assertEqual(report["stop_reason"], "repaired_and_passed")
        self.assertIn("disk is read-only", report["lesson_memory_warning"])

    def test_repair_attempt_limit_is_enforced(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 3"):
            repair_architect_project(
                self.task(), self.files(), generate=lambda prompt: "{}",
                evaluate=lambda *args, **kwargs: {"passed": False, "status": "compile_or_test_failed"},
                max_attempts=4,
            )


if __name__ == "__main__":
    unittest.main()
