"""Tests for reproducible Architect benchmarks and regression comparisons."""
import json
import tempfile
import unittest
from pathlib import Path

from src.origin.architect_benchmark import (
    compare_architect_benchmarks,
    load_benchmark_report,
    run_architect_benchmark,
    write_benchmark_report,
)


def fake_evaluator(passing_ids):
    def evaluate(code, tests, *, timeout_seconds):
        task_id = code.split(":", 1)[0]
        passed = task_id in passing_ids
        return {
            "passed": passed,
            "status": "passed" if passed else "failed",
            "return_code": 0 if passed else 1,
            "duration_seconds": 0.01,
            "stdout": "",
            "stderr": "",
        }
    return evaluate


class ArchitectBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [
            {
                "id": "task-a", "prompt": "Implement task A.",
                "tests": "class T(unittest.TestCase):\n def test_a(self): self.assertTrue(True)",
                "category": "fundamentals", "difficulty": "easy",
                "task_type": "implementation",
            },
            {
                "id": "task-b", "prompt": "Implement task B.",
                "tests": "class T(unittest.TestCase):\n def test_b(self): self.assertTrue(True)",
                "category": "algorithms", "difficulty": "medium",
                "task_type": "debugging",
            },
        ]

    def test_run_records_hashes_breakdowns_and_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "architect.pt"
            checkpoint.write_bytes(b"checkpoint-v1")
            report = run_architect_benchmark(
                self.tasks, {"task-a": "task-a: pass", "task-b": "task-b: pass"},
                evaluation_split="validation",
                checkpoint_path=checkpoint,
                evaluator=fake_evaluator({"task-a"}),
            )
        self.assertEqual(report["summary"]["passed"], 1)
        self.assertEqual(report["summary"]["pass_rate"], 0.5)
        self.assertEqual(report["evaluation_split"], "validation")
        self.assertEqual(len(report["task_set_sha256"]), 64)
        self.assertEqual(len(report["checkpoint"]["sha256"]), 64)
        self.assertEqual(report["breakdown"]["difficulty"]["easy"]["passed"], 1)
        self.assertTrue(report["summary"]["complete"])

    def test_rejects_unknown_solution_ids(self):
        with self.assertRaisesRegex(ValueError, "unknown task IDs"):
            run_architect_benchmark(
                self.tasks, {"not-a-task": "pass"},
                evaluation_split="test", evaluator=fake_evaluator(set()),
            )

    def test_timeout_must_be_finite_and_bounded(self):
        for timeout in (0, -1, 31, float("inf")):
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    run_architect_benchmark(
                        self.tasks, {}, evaluation_split="test",
                        timeout_seconds=timeout, evaluator=fake_evaluator(set()),
                    )

    def test_test_split_must_be_explicitly_declared(self):
        with self.assertRaises(ValueError):
            run_architect_benchmark(
                self.tasks, {}, evaluation_split="train",
                evaluator=fake_evaluator(set()),
            )

    def test_missing_solution_makes_run_incomplete(self):
        report = run_architect_benchmark(
            self.tasks, {"task-a": "task-a: pass"},
            evaluation_split="test", evaluator=fake_evaluator({"task-a"}),
        )
        self.assertFalse(report["summary"]["complete"])
        self.assertEqual(report["results"][1]["status"], "missing_solution")

    def test_sandbox_unavailable_is_not_counted_as_valid_benchmark(self):
        def unavailable(code, tests, *, timeout_seconds):
            return {
                "passed": False, "status": "sandbox_unavailable",
                "return_code": None, "duration_seconds": 0.0,
                "stdout": "", "stderr": "Docker missing",
            }
        report = run_architect_benchmark(
            self.tasks, {"task-a": "a", "task-b": "b"},
            evaluation_split="test", evaluator=unavailable,
        )
        self.assertFalse(report["sandbox"]["available"])
        self.assertFalse(report["summary"]["complete"])

    def test_task_manifest_hash_changes_when_tests_change(self):
        first = run_architect_benchmark(
            self.tasks, {}, evaluation_split="validation",
            evaluator=fake_evaluator(set()),
        )
        changed = [dict(item) for item in self.tasks]
        changed[0]["tests"] += "\n# additional hidden assertion"
        second = run_architect_benchmark(
            changed, {}, evaluation_split="validation",
            evaluator=fake_evaluator(set()),
        )
        self.assertNotEqual(first["task_set_sha256"], second["task_set_sha256"])

    def test_comparison_reports_improvements_and_regressions(self):
        baseline = run_architect_benchmark(
            self.tasks, {"task-a": "task-a: pass", "task-b": "task-b: pass"},
            evaluation_split="test", evaluator=fake_evaluator({"task-a"}),
        )
        candidate = run_architect_benchmark(
            self.tasks, {"task-a": "task-a: pass", "task-b": "task-b: pass"},
            evaluation_split="test", evaluator=fake_evaluator({"task-b"}),
        )
        comparison = compare_architect_benchmarks(baseline, candidate)
        self.assertEqual(comparison["improved_tasks"], ["task-b"])
        self.assertEqual(comparison["regressed_tasks"], ["task-a"])
        self.assertEqual(comparison["pass_rate_delta"], 0.0)
        self.assertFalse(comparison["regression_free"])
        self.assertEqual(comparison["decision"], "no_net_change")

    def test_comparison_rejects_different_task_manifests(self):
        baseline = run_architect_benchmark(
            self.tasks, {"task-a": "a", "task-b": "b"},
            evaluation_split="test", evaluator=fake_evaluator({"task-a"}),
        )
        changed = [dict(item) for item in self.tasks]
        changed[0]["prompt"] = "A materially different prompt."
        candidate = run_architect_benchmark(
            changed, {"task-a": "a", "task-b": "b"},
            evaluation_split="test", evaluator=fake_evaluator({"task-a"}),
        )
        with self.assertRaisesRegex(ValueError, "task sets differ"):
            compare_architect_benchmarks(baseline, candidate)

    def test_comparison_rejects_validation_test_mix(self):
        validation = run_architect_benchmark(
            self.tasks, {"task-a": "a", "task-b": "b"},
            evaluation_split="validation", evaluator=fake_evaluator({"task-a"}),
        )
        test = run_architect_benchmark(
            self.tasks, {"task-a": "a", "task-b": "b"},
            evaluation_split="test", evaluator=fake_evaluator({"task-a"}),
        )
        with self.assertRaisesRegex(ValueError, "splits differ"):
            compare_architect_benchmarks(validation, test)

    def test_report_write_and_load_round_trip(self):
        report = run_architect_benchmark(
            self.tasks, {"task-a": "a", "task-b": "b"},
            evaluation_split="test", evaluator=fake_evaluator({"task-a"}),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = write_benchmark_report(report, Path(directory) / "nested" / "run.json")
            loaded = load_benchmark_report(path)
        self.assertEqual(loaded["task_set_sha256"], report["task_set_sha256"])

    def test_load_rejects_unrelated_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.json"
            path.write_text(json.dumps({"format": "other"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_benchmark_report(path)


    def test_promotion_requires_validation_gain_without_regressions(self):
        from src.origin.architect_benchmark import promote_architect_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline_checkpoint = root / "baseline.pt"
            candidate_checkpoint = root / "candidate.pt"
            destination = root / "promoted" / "architect.pt"
            baseline_checkpoint.write_bytes(b"baseline-weights")
            candidate_checkpoint.write_bytes(b"candidate-weights")
            baseline = run_architect_benchmark(
                self.tasks, {"task-a": "task-a: pass", "task-b": "task-b: pass"},
                evaluation_split="validation", checkpoint_path=baseline_checkpoint,
                evaluator=fake_evaluator({"task-a"}),
            )
            candidate = run_architect_benchmark(
                self.tasks, {"task-a": "task-a: pass", "task-b": "task-b: pass"},
                evaluation_split="validation", checkpoint_path=candidate_checkpoint,
                evaluator=fake_evaluator({"task-a", "task-b"}),
            )
            result = promote_architect_checkpoint(
                baseline_checkpoint, candidate_checkpoint,
                baseline, candidate, destination,
            )
            self.assertTrue(result["promoted"])
            self.assertEqual(destination.read_bytes(), b"candidate-weights")
            self.assertFalse(result["final_test_used_for_promotion"])

    def test_promotion_blocks_any_task_regression(self):
        from src.origin.architect_benchmark import promote_architect_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline_checkpoint = root / "baseline.pt"
            candidate_checkpoint = root / "candidate.pt"
            baseline_checkpoint.write_bytes(b"baseline")
            candidate_checkpoint.write_bytes(b"candidate")
            baseline = run_architect_benchmark(
                self.tasks, {"task-a": "task-a: pass", "task-b": "task-b: pass"},
                evaluation_split="validation", checkpoint_path=baseline_checkpoint,
                evaluator=fake_evaluator({"task-a"}),
            )
            candidate = run_architect_benchmark(
                self.tasks, {"task-a": "task-a: pass", "task-b": "task-b: pass"},
                evaluation_split="validation", checkpoint_path=candidate_checkpoint,
                evaluator=fake_evaluator({"task-b"}),
            )
            with self.assertRaisesRegex(ValueError, "without regressing"):
                promote_architect_checkpoint(
                    baseline_checkpoint, candidate_checkpoint,
                    baseline, candidate, root / "promoted.pt",
                )

    def test_promotion_forbids_final_test_split(self):
        from src.origin.architect_benchmark import promote_architect_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline_checkpoint = root / "baseline.pt"
            candidate_checkpoint = root / "candidate.pt"
            baseline_checkpoint.write_bytes(b"baseline")
            candidate_checkpoint.write_bytes(b"candidate")
            baseline = run_architect_benchmark(
                self.tasks, {"task-a": "task-a: pass", "task-b": "task-b: pass"},
                evaluation_split="test", checkpoint_path=baseline_checkpoint,
                evaluator=fake_evaluator({"task-a"}),
            )
            candidate = run_architect_benchmark(
                self.tasks, {"task-a": "task-a: pass", "task-b": "task-b: pass"},
                evaluation_split="test", checkpoint_path=candidate_checkpoint,
                evaluator=fake_evaluator({"task-a", "task-b"}),
            )
            with self.assertRaisesRegex(ValueError, "validation-split"):
                promote_architect_checkpoint(
                    baseline_checkpoint, candidate_checkpoint,
                    baseline, candidate, root / "promoted.pt",
                )

    def test_extract_python_code_prefers_fenced_block(self):
        from src.origin.architect_benchmark import extract_python_code
        response = "Explanation first.\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
        self.assertEqual(
            extract_python_code(response),
            "def add(a, b):\n    return a + b",
        )

    def test_extracts_language_labelled_java_csharp_and_cpp_fences(self):
        from src.origin.architect_benchmark import extract_python_code
        fence = chr(96) * 3
        samples = {
            "java": fence + "java\npublic class A {}\n" + fence,
            "csharp": fence + "csharp\npublic class A {}\n" + fence,
            "cpp": fence + "cpp\nint main() { return 0; }\n" + fence,
        }
        for language, response in samples.items():
            with self.subTest(language=language):
                self.assertNotIn(fence, extract_python_code(response))

    def test_generate_solutions_uses_deterministic_settings_and_records_empty(self):
        from src.origin.architect_benchmark import generate_architect_solutions
        self.tasks[0]["starter_code"] = "def add(a, b):\\n    pass\\n"
        calls = []
        def generator(prompt, **settings):
            calls.append((prompt, settings))
            if len(calls) == 1:
                return "```python\ndef solve():\n    return 42\n```"
            return ""
        solutions, report = generate_architect_solutions(
            self.tasks, generator, max_new_tokens=80, seed=11
        )
        self.assertIn("task-a", solutions)
        self.assertNotIn("task-b", solutions)
        self.assertEqual(report["tasks_with_source"], 1)
        self.assertEqual(report["tasks_without_source"], 1)
        self.assertEqual(calls[0][1]["temperature"], 0.0)
        self.assertEqual(calls[0][1]["top_k"], 1)
        self.assertEqual(calls[1][1]["seed"], 12)
        self.assertIn("Origin Architect", calls[0][0])
        self.assertIn("def add(a, b):", calls[0][0])
        self.assertIn("Category: fundamentals", calls[0][0])
        self.assertIn("Difficulty: easy", calls[0][0])
        self.assertIn("Task type: implementation", calls[0][0])
        self.assertIn("Starter code", calls[0][0])

    def test_architect_prompt_requires_starter_code_and_python(self):
        from src.origin.architect_benchmark import build_architect_task_prompt
        task = {
            "id": "starter-task",
            "language": "python",
            "category": "debugging",
            "difficulty": "medium",
            "task_type": "debugging",
            "prompt": "Fix the off-by-one bug.",
            "starter_code": "def solve():\n    return 0\n",
        }
        prompt = build_architect_task_prompt(task)
        self.assertIn("Fix the off-by-one bug.", prompt)
        self.assertIn("def solve():", prompt)
        self.assertIn("Category: debugging", prompt)
        with self.assertRaisesRegex(ValueError, "missing fields"):
            build_architect_task_prompt({"id": "incomplete"})
        task["language"] = "javascript"
        with self.assertRaisesRegex(ValueError, "unsupported"):
            build_architect_task_prompt(task)

    def test_architect_prompts_support_all_four_languages(self):
        from src.origin.architect_benchmark import build_architect_task_prompt
        snippets = {
            "python": "def add(a, b): return a + b",
            "java": "public class Calculator { }",
            "csharp": "public static class Calculator { }",
            "cpp": "int add(int a, int b);",
        }
        for language, starter in snippets.items():
            with self.subTest(language=language):
                prompt = build_architect_task_prompt({
                    "id": "language-" + language, "language": language,
                    "category": "fundamentals", "difficulty": "easy",
                    "task_type": "implementation", "prompt": "Implement addition.",
                    "starter_code": starter,
                })
                self.assertIn("Language:", prompt)
                self.assertIn(starter, prompt)

    def test_multi_file_project_json_is_parsed_and_tests_are_injected(self):
        from src.origin.architect_benchmark import _architect_project_files, build_architect_task_prompt
        task = {
            "id": "multi", "language": "cpp", "category": "multi_file",
            "difficulty": "hard", "task_type": "implementation",
            "prompt": "Build a calculator library.",
            "starter_code": "calculator.hpp and calculator.cpp",
            "tests": "int main() { return add(1, 2) == 3 ? 0 : 1; }",
        }
        prompt = build_architect_task_prompt(task)
        self.assertIn("JSON object mapping safe relative source file paths", prompt)
        generated = '{"calculator.hpp":"int add(int a, int b);","calculator.cpp":"int add(int a, int b) { return a + b; }"}'
        files = _architect_project_files(task, generated)
        self.assertIn("calculator.hpp", files)
        self.assertEqual(files["__origin_tests__/origin_tests.cpp"], task["tests"])
        with self.assertRaisesRegex(ValueError, "JSON"):
            _architect_project_files(task, "not-json")

    def test_torch_checkpoint_pipeline_dispatches_java_to_compiler_evaluator(self):
        from unittest.mock import patch
        from src.origin.architect_benchmark import run_architect_torch_checkpoint_benchmark
        from src.origin import torch_backend
        class FakeTokenizer:
            pass
        class FakeModel:
            pass
        task = {
            "id": "java-add", "language": "java",
            "prompt": "Implement Calculator.add.", "starter_code": "public class Calculator { }",
            "tests": "public class OriginTests { public static void main(String[] args) { if (Calculator.add(1, 2) != 3) throw new AssertionError(); } }",
            "category": "fundamentals", "difficulty": "easy", "task_type": "implementation",
        }
        seen = {}
        def fake_polyglot(language, files, **kwargs):
            seen["language"] = language
            seen["files"] = files
            return {"passed": True, "status": "passed", "return_code": 0,
                    "duration_seconds": 0.01, "stdout": "", "stderr": "", "language": language}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            checkpoint.write_bytes(b"test checkpoint")
            with patch.object(torch_backend, "load_torch_checkpoint", return_value=(FakeModel(), FakeTokenizer())):
                with patch.object(torch_backend, "iter_generate_torch_text", side_effect=lambda *args, **kwargs: iter(["public class Calculator { public static int add(int a, int b) { return a + b; } }"])):
                    report = run_architect_torch_checkpoint_benchmark(
                        [task], checkpoint, evaluation_split="validation",
                        max_new_tokens=64, polyglot_evaluator=fake_polyglot,
                    )
        self.assertEqual(seen["language"], "java")
        self.assertIn("Calculator.java", seen["files"])
        self.assertIn("__origin_tests__/OriginTests.java", seen["files"])
        self.assertEqual(report["summary"]["passed"], 1)
        self.assertEqual(report["generation"]["backend"], "origin_pytorch")

    def test_torch_checkpoint_pipeline_generates_and_evaluates(self):
        from unittest.mock import patch
        from src.origin.architect_benchmark import run_architect_torch_checkpoint_benchmark
        from src.origin import torch_backend
        class FakeTokenizer:
            pass
        class FakeModel:
            pass
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            checkpoint.write_bytes(b"test checkpoint")
            with patch.object(torch_backend, "load_torch_checkpoint", return_value=(FakeModel(), FakeTokenizer())):
                with patch.object(torch_backend, "iter_generate_torch_text", side_effect=lambda model, tokenizer, prompt, **kwargs: iter(["task-a: pass" if "task A" in prompt else "task-b: pass"])):
                    report = run_architect_torch_checkpoint_benchmark(
                        self.tasks,
                        checkpoint,
                        evaluation_split="validation",
                        max_new_tokens=32,
                        evaluator=fake_evaluator({"task-a", "task-b"}),
                    )
        self.assertEqual(report["generation"]["backend"], "origin_pytorch")
        self.assertEqual(report["generation"]["tasks_with_source"], 2)
        self.assertEqual(report["summary"]["passed"], 2)
        self.assertEqual(report["checkpoint"]["sha256"], report["generation"]["checkpoint_sha256"])
        self.assertIn("generated_solutions", report)


    def test_generation_system_prompt_does_not_force_python_for_java(self):
        from src.origin.architect_benchmark import generate_architect_solutions

        java_task = {
            "id": "java-calculator",
            "language": "java",
            "category": "fundamentals",
            "difficulty": "easy",
            "task_type": "implementation",
            "prompt": "Implement Calculator.add(int, int).",
            "starter_code": "public class Calculator { }",
            "tests": "public class OriginTests { public static void main(String[] args) { if (Calculator.add(2, 3) != 5) throw new AssertionError(); } }",
        }
        prompts = []

        def generator(prompt, **settings):
            prompts.append(prompt)
            return """```java
public class Calculator { public static int add(int a, int b) { return a + b; } }
```"""

        solutions, report = generate_architect_solutions([java_task], generator)
        self.assertIn("java-calculator", solutions)
        self.assertIn("Language: Java", prompts[0])
        self.assertIn("programming specialist for Python, Java, C#, and C++", prompts[0])
        self.assertNotIn("Python source file only", prompts[0])
        self.assertEqual(report["tasks_with_source"], 1)


if __name__ == "__main__":
    unittest.main()
