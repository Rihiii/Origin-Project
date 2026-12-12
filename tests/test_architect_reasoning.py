import json
import tempfile
import unittest
from pathlib import Path

from src.origin import CharacterTokenizer, TransformerLanguageModel
from src.origin.architect_reasoning import create_reasoning_architect_handler
from src.origin.architect_lessons import ArchitectLessonStore


class ReasoningArchitectIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer(["seed text"])
        self.model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=4096,
            model_dimension=4, num_heads=2, seed=13,
        )

    def test_plans_compares_candidates_and_returns_verified_project(self):
        generated_prompts = []
        evaluations = []

        def fake_generator(model, tokenizer, prompt, **settings):
            generated_prompts.append(prompt)
            if "Adversarial Reviewer" in prompt:
                response = {
                    "strengths": ["Clear function boundary"],
                    "concerns": ["Check negative and zero inputs"],
                    "assumptions": ["Inputs are integers"],
                    "suggested_checks": ["Test zero and negative operands"],
                }
            elif "Reasoning Planner" in prompt:
                response = {
                    "objective": "Implement add",
                    "constraints": ["Keep function signature"],
                    "unknowns": [],
                    "acceptance_criteria": ["Trusted tests pass"],
                    "steps": ["Inspect", "Implement", "Test"],
                }
            else:
                candidate_index = prompt.split("candidate: ")[1].split("\n")[0]
                response = {"main.py": "def add(a, b):\n    return a + b\n"}
                if candidate_index == "1":
                    response = {"main.py": "def add(a, b):\n    return a - b\n"}
            return prompt + json.dumps(response)

        def task_provider(message, *, language, history):
            return {
                "id": "add-task", "language": language or "python",
                "prompt": message, "tests": "trusted tests",
            }

        def evaluator(language, files, *, timeout_seconds):
            evaluations.append(files["main.py"])
            return {
                "passed": "a + b" in files["main.py"],
                "status": "passed" if "a + b" in files["main.py"] else "compile_or_test_failed",
                "return_code": 0 if "a + b" in files["main.py"] else 1,
                "stderr": "" if "a + b" in files["main.py"] else "assertion failed",
            }

        handler = create_reasoning_architect_handler(
            self.model, self.tokenizer, task_provider=task_provider,
            generator=fake_generator, evaluator=evaluator,
        )
        result = handler("Pythonで加算関数を作って", language="python", history=[])

        self.assertTrue(result["verified"])
        self.assertEqual(result["engine"], "origin_architect_reasoning")
        self.assertEqual(len(evaluations), 2)
        self.assertEqual(result["execution_status"], "passed")
        self.assertIn("main.py", result["project_files"])
        self.assertEqual(result["reasoning"]["selected_candidate"]["approach"],
                         "modular implementation emphasizing edge cases and maintainability")
        self.assertTrue(any("Reasoning Planner" in p for p in generated_prompts))
        self.assertTrue(any("Python" in p and "unittest" in p for p in generated_prompts))
        self.assertTrue(any("Python" in p and "type hints" in p for p in generated_prompts))

    def test_verified_repair_is_saved_and_reused_on_next_task(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArchitectLessonStore(Path(directory) / "lessons.json")
            prompts = []
            run_number = {"value": 1}

            def fake_generator(model, tokenizer, prompt, **settings):
                prompts.append(prompt)
                if "Adversarial Reviewer" in prompt:
                    return prompt + json.dumps({
                        "strengths": ["Small change"],
                        "concerns": [],
                        "assumptions": [],
                        "suggested_checks": ["Run the trusted tests"],
                    })
                if "Reasoning Planner" in prompt:
                    return prompt + json.dumps({
                        "objective": "Implement addition",
                        "constraints": [],
                        "unknowns": [],
                        "acceptance_criteria": ["Trusted tests pass"],
                        "steps": ["Implement", "Verify"],
                    })
                candidate_index = prompt.split("candidate: ")[1].split("\n")[0]
                if run_number["value"] == 1 and candidate_index == "1":
                    source = "def add(a, b): return a - b\n"
                else:
                    source = "def add(a, b): return a + b\n"
                return prompt + json.dumps({"main.py": source})

            def task_provider(message, *, language, history):
                return {
                    "id": "lesson-add", "language": language or "python",
                    "category": "fundamentals", "prompt": message,
                    "tests": "trusted host tests",
                }

            def evaluator(language, files, *, timeout_seconds):
                passed = "a + b" in files["main.py"]
                return {
                    "passed": passed,
                    "status": "passed" if passed else "failed",
                    "return_code": 0 if passed else 1,
                    "stderr": "" if passed else "AssertionError: expected 5 actual 3",
                }

            handler = create_reasoning_architect_handler(
                self.model, self.tokenizer, task_provider=task_provider,
                generator=fake_generator, evaluator=evaluator,
                candidate_count=2, max_attempts=2, lesson_store=store,
            )
            first = handler("加算関数を作って", language="python", history=[])
            self.assertTrue(first["verified"])
            lessons = store.retrieve_for_task(
                language="python", category="fundamentals"
            )
            self.assertEqual(len(lessons), 1)
            self.assertEqual(lessons[0]["failure_class"], "behavior_mismatch")

            run_number["value"] = 2
            second = handler("別の加算関数を作って", language="python", history=[])
            self.assertTrue(second["verified"])
            planner_prompts = [p for p in prompts if "Reasoning Planner" in p]
            self.assertEqual(len(planner_prompts), 2)
            self.assertIn("Verified historical repair lessons", planner_prompts[1])
            self.assertIn("Re-derive the required behavior", planner_prompts[1])

    def test_untrusted_model_test_files_are_rejected(self):
        def fake_generator(model, tokenizer, prompt, **settings):
            if "Adversarial Reviewer" in prompt:
                return prompt + json.dumps({
                    "strengths": ["Simple output"],
                    "concerns": ["No independent evidence"],
                    "assumptions": [],
                    "suggested_checks": ["Run trusted harness"],
                })
            if "Reasoning Planner" in prompt:
                return prompt + json.dumps({
                    "objective": "x", "constraints": [], "unknowns": [],
                    "acceptance_criteria": ["pass"], "steps": ["implement"],
                })
            return prompt + json.dumps({
                "__origin_tests__/test_project.py": "print('fake')",
                "main.py": "print('hello')",
            })

        handler = create_reasoning_architect_handler(
            self.model, self.tokenizer,
            task_provider=lambda message, *, language, history: {
                "id": "safe", "language": "python", "prompt": message,
                "tests": "trusted tests",
            },
            generator=fake_generator,
            evaluator=lambda *a, **k: {"passed": True, "status": "passed"},
        )
        result = handler("Pythonでコードを作って", language="python", history=[])
        self.assertFalse(result["verified"])
        self.assertEqual(result["execution_status"], "invalid_candidate")

    def test_sandbox_unavailable_stops_additional_candidate_generation(self):
        generated = []

        def fake_generator(model, tokenizer, prompt, **settings):
            generated.append(prompt)
            if "Adversarial Reviewer" in prompt:
                return prompt + json.dumps({
                    "strengths": ["Candidate is concise"],
                    "concerns": ["Correctness is not proven"],
                    "assumptions": [],
                    "suggested_checks": ["Run trusted tests"],
                })
            if "Reasoning Planner" in prompt:
                return prompt + json.dumps({
                    "objective": "x", "constraints": [], "unknowns": [],
                    "acceptance_criteria": ["pass"], "steps": ["implement"],
                })
            return prompt + json.dumps({"main.py": "print('x')"})

        handler = create_reasoning_architect_handler(
            self.model, self.tokenizer,
            task_provider=lambda message, *, language, history: {
                "id": "offline", "language": "python", "prompt": message,
                "tests": "trusted tests",
            },
            generator=fake_generator,
            evaluator=lambda *a, **k: {
                "passed": False, "status": "sandbox_unavailable",
                "return_code": None, "stderr": "Docker not available",
            },
            candidate_count=3, max_attempts=3,
        )
        result = handler("Pythonでコードを作って", language="python", history=[])
        self.assertFalse(result["verified"])
        self.assertEqual(result["execution_status"], "sandbox_unavailable")
        self.assertEqual(len(generated), 3)  # plan + candidate + advisory review


    def test_failed_execution_output_guides_next_repair_without_revealing_test_source(self):
        prompts = []
        candidate_number = {"value": 0}

        def fake_generator(model, tokenizer, prompt, **settings):
            prompts.append(prompt)
            if "Reasoning Planner" in prompt:
                response = {
                    "objective": "Implement add", "constraints": [],
                    "unknowns": [], "acceptance_criteria": ["pass trusted tests"],
                    "steps": ["implement", "verify"],
                }
            elif "Adversarial Reviewer" in prompt:
                response = {
                    "strengths": [], "concerns": [], "assumptions": [],
                    "suggested_checks": [],
                }
            else:
                candidate_number["value"] += 1
                response = {"main.py": "def add(a, b): return a + b"}
            return prompt + json.dumps(response)

        def evaluator(language, files, *, timeout_seconds):
            if candidate_number["value"] == 1:
                return {
                    "passed": False, "status": "compile_or_test_failed",
                    "return_code": 1,
                    "stdout": "FAIL: test_add\nAssertionError: expected 5, actual 3",
                    "stderr": "compiler diagnostic: unresolved symbol",
                }
            return {"passed": True, "status": "passed", "return_code": 0}

        handler = create_reasoning_architect_handler(
            self.model, self.tokenizer,
            task_provider=lambda message, *, language, history: {
                "id": "repair-loop", "language": "python", "prompt": message,
                "tests": "PRIVATE_TRUSTED_HARNESS_SENTINEL",
            },
            generator=fake_generator, evaluator=evaluator,
            candidate_count=1, max_attempts=2,
        )
        result = handler("加算関数を作って", language="python", history=[])
        candidate_prompts = [
            prompt for prompt in prompts
            if "Approach to explore:" in prompt
        ]
        self.assertTrue(result["verified"])
        self.assertEqual(len(candidate_prompts), 2)
        self.assertIn("FAIL: test_add", candidate_prompts[1])
        self.assertIn("unresolved symbol", candidate_prompts[1])
        self.assertNotIn("PRIVATE_TRUSTED_HARNESS_SENTINEL", candidate_prompts[1])
        self.assertEqual(result["reasoning"]["attempts_used"], 2)



    def test_opt_in_revision_generation_stays_unverified_and_is_not_executed(self):
        prompts = []
        revision_candidate = {
            "candidate_id": "revision-1",
            "is_verified": False,
            "automatic_execution": False,
            "automatic_knowledge_promotion": False,
            "proposal_status": "proposed_unverified",
            "hypothesis": "Clarify boundary behavior",
            "validation_cases": [{
                "language": "python",
                "case_id": "case-1",
                "evaluation_split": "principle_revision_validation",
            }],
        }

        def fake_generator(model, tokenizer, prompt, **settings):
            prompts.append(prompt)
            if "Reasoning Planner" in prompt:
                response = {
                    "objective": "Implement a small function",
                    "constraints": [], "unknowns": [],
                    "acceptance_criteria": ["trusted tests pass"],
                    "steps": ["implement", "verify"],
                }
            elif "Adversarial Reviewer" in prompt:
                response = {
                    "strengths": [], "concerns": [],
                    "assumptions": [], "suggested_checks": [],
                }
            elif "ORIGIN ARCHITECT REVISION SPECIFICATION" in prompt:
                response = {
                    "candidate_id": "revision-1", "language": "python",
                    "objective": ["Clarify boundary behavior"],
                    "affected_files": ["main.py"], "target_symbols": ["solve"],
                    "preconditions": ["Input is provided"],
                    "postconditions": ["Output is deterministic"],
                    "constraints": ["Preserve the public interface"],
                    "validation_case_ids": ["case-1"],
                    "unresolved_assumptions": [],
                }
            elif "ORIGIN ARCHITECT IMPLEMENTATION GENERATION" in prompt:
                response = {"files": {"main.py": "def solve(value):\\n    return value\\n"}}
            else:
                response = {"main.py": "def solve(value): return value"}
            return prompt + json.dumps(response)

        evaluator_calls = []
        def evaluator(language, files, *, timeout_seconds):
            evaluator_calls.append(dict(files))
            return {
                "passed": False, "status": "compile_or_test_failed",
                "return_code": 1, "stderr": "expected different output",
            }

        handler = create_reasoning_architect_handler(
            self.model, self.tokenizer,
            task_provider=lambda message, *, language, history: {
                "id": "revision-hook", "language": language or "python",
                "prompt": message, "tests": "trusted tests",
            },
            generator=fake_generator, evaluator=evaluator,
            candidate_count=1, max_attempts=1,
            revision_candidate_provider=lambda message, **context: revision_candidate,
        )
        result = handler("改善案を作って", language="python", history=[])

        self.assertFalse(result["verified"])
        self.assertEqual(result["revision_generation"]["pipeline_status"], "generated_unverified")
        self.assertFalse(result["revision_generation"]["execution_authorized"])
        self.assertFalse(result["revision_generation"]["automatic_knowledge_promotion"])
        self.assertEqual(result["revision_generation"]["artifact"]["artifact_status"], "generated_unverified")
        self.assertEqual(len(evaluator_calls), 1)
        self.assertFalse(any("ORIGIN ARCHITECT IMPLEMENTATION GENERATION" in prompt for prompt in prompts[:2]))
        self.assertTrue(any("ORIGIN ARCHITECT IMPLEMENTATION GENERATION" in prompt for prompt in prompts))
        self.assertIsNone(result["revision_generation_error"])


if __name__ == "__main__":
    unittest.main()
