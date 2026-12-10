"""Tests for multi-language project validation and Docker execution."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.origin.polyglot_runner import (
    LANGUAGE_IMAGES,
    evaluate_polyglot_project_sandboxed,
    evaluate_polyglot_tasks,
    validate_polyglot_project,
)


class PolyglotProjectTests(unittest.TestCase):
    def fixtures(self):
        return {
            "python": {
                "app.py": "def add(a, b): return a + b\n",
                "__origin_tests__/test_project.py": "import unittest\nfrom app import add\nclass T(unittest.TestCase):\n def test_add(self): self.assertEqual(add(2, 3), 5)\n",
            },
            "java": {
                "Calculator.java": "public class Calculator { public static int add(int a, int b) { return a + b; } }\n",
                "__origin_tests__/OriginTests.java": "public class OriginTests { public static void main(String[] args) { if (Calculator.add(2, 3) != 5) throw new AssertionError(); } }\n",
            },
            "csharp": {
                "Calculator.cs": "public static class Calculator { public static int Add(int a, int b) => a + b; }\n",
                "__origin_tests__/OriginTests.cs": "public class OriginTests { public static void Main() { if (Calculator.Add(2, 3) != 5) throw new System.Exception(); } }\n",
            },
            "cpp": {
                "calculator.hpp": "#pragma once\nint add(int a, int b);\n",
                "calculator.cpp": '#include "calculator.hpp"\nint add(int a, int b) { return a + b; }\n',
                "__origin_tests__/origin_tests.cpp": '#include "calculator.hpp"\nint main() { return add(2, 3) == 5 ? 0 : 1; }\n',
            },
        }

    def test_all_four_languages_validate_with_their_test_contract(self):
        for language, files in self.fixtures().items():
            with self.subTest(language=language):
                normalized = validate_polyglot_project(language, files)
                self.assertEqual(set(normalized), set(files))
                self.assertIn(language, LANGUAGE_IMAGES)

    def test_accepts_csharp_and_cpp_aliases(self):
        fixtures = self.fixtures()
        self.assertIn("Calculator.cs", validate_polyglot_project("C#", fixtures["csharp"]))
        self.assertIn("calculator.cpp", validate_polyglot_project("C++", fixtures["cpp"]))

    def test_rejects_unsafe_paths_and_missing_harness(self):
        with self.assertRaisesRegex(ValueError, "escapes"):
            validate_polyglot_project("java", {
                "../Escape.java": "class Escape {}",
                "__origin_tests__/OriginTests.java": "class OriginTests {}",
            })
        with self.assertRaisesRegex(ValueError, "must include its test harness"):
            validate_polyglot_project("cpp", {"main.cpp": "int main() { return 0; }"})

    def test_rejects_wrong_extensions_and_unknown_languages(self):
        with self.assertRaisesRegex(ValueError, "extension"):
            validate_polyglot_project("java", {
                "app.py": "pass",
                "__origin_tests__/OriginTests.java": "class OriginTests {}",
            })
        with self.assertRaisesRegex(ValueError, "unsupported language"):
            validate_polyglot_project("rust", {"main.rs": "fn main() {}"})

    def test_docker_runner_uses_language_image_and_isolation(self):
        files = self.fixtures()["cpp"]
        with patch("src.origin.polyglot_runner.shutil.which", return_value="/usr/bin/docker"):
            with patch(
                "src.origin.polyglot_runner.subprocess.run",
                return_value=SimpleNamespace(returncode=0),
            ) as run:
                result = evaluate_polyglot_project_sandboxed("cpp", files)
        self.assertTrue(result["passed"])
        self.assertEqual(result["language"], "cpp")
        command = run.call_args.args[0]
        self.assertIn(LANGUAGE_IMAGES["cpp"], command)
        self.assertIn("--network=none", command)
        self.assertIn("--read-only", command)
        self.assertIn("--cap-drop=ALL", command)
        self.assertIn("--memory=2048m", command)
        self.assertTrue(any(item.startswith("--tmpfs=/tmp:rw,exec,") for item in command))
        self.assertNotIn("--mount", command)
        self.assertIn("g++", run.call_args.args[0][-1])

    def test_aliases_are_normalized_before_selecting_docker_images(self):
        fixtures = self.fixtures()
        for label, canonical in (("C#", "csharp"), ("C++", "cpp")):
            with self.subTest(label=label):
                with patch("src.origin.polyglot_runner.shutil.which", return_value="/usr/bin/docker"):
                    with patch(
                        "src.origin.polyglot_runner.subprocess.run",
                        return_value=SimpleNamespace(returncode=0),
                    ) as run:
                        result = evaluate_polyglot_project_sandboxed(label, fixtures[canonical])
                self.assertTrue(result["passed"])
                self.assertEqual(result["language"], canonical)
                self.assertEqual(result["image"], LANGUAGE_IMAGES[canonical])
                self.assertIn(LANGUAGE_IMAGES[canonical], run.call_args.args[0])

    def test_runner_scripts_use_fixed_compiler_commands_for_each_language(self):
        from src.origin.polyglot_runner import _runner_script
        expected = {
            "python": "unittest.defaultTestLoader.discover",
            "java": "javac",
            "csharp": "dotnet",
            "cpp": "g++",
        }
        for language, command in expected.items():
            with self.subTest(language=language):
                self.assertIn(command, _runner_script(language))
        csharp_script = _runner_script("csharp")
        self.assertIn("XDG_RUNTIME_DIR", csharp_script)
        self.assertIn("DOTNET_CLI_HOME", csharp_script)

    def test_missing_docker_is_reported_without_claiming_execution(self):
        with patch("src.origin.polyglot_runner.shutil.which", return_value=None):
            result = evaluate_polyglot_project_sandboxed("java", self.fixtures()["java"])
        self.assertEqual(result["status"], "sandbox_unavailable")
        self.assertFalse(result["passed"])

    def test_task_report_breaks_down_by_language(self):
        tasks = []
        solutions = {}
        for language, files in self.fixtures().items():
            task_id = "task-" + language
            tasks.append({
                "id": task_id, "language": language, "prompt": "Implement add.",
                "starter_code": "", "tests": "language-specific test source",
                "category": "fundamentals", "difficulty": "easy",
                "task_type": "implementation",
            })
            solutions[task_id] = files
        def fake(language, files, **kwargs):
            return {"passed": language != "java", "status": "passed" if language != "java" else "compile_or_test_failed",
                    "return_code": 0 if language != "java" else 1, "duration_seconds": 0.1,
                    "stdout": "", "stderr": "", "language": language}
        report = evaluate_polyglot_tasks(tasks, solutions, evaluator=fake)
        self.assertEqual(report["summary"]["tasks"], 4)
        self.assertEqual(report["summary"]["passed"], 3)
        self.assertEqual(set(report["breakdown"]["language"]), set(self.fixtures()))


if __name__ == "__main__":
    unittest.main()
