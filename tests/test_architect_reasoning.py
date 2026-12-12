import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.origin import CharacterTokenizer, TransformerLanguageModel
from src.origin.architect_reasoning import create_reasoning_architect_handler
from src.origin.architect_lessons import ArchitectLessonStore
from src.origin.architect_principle_review import ArchitectPrincipleReviewStore


class ReasoningArchitectIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer(["seed text"])
        self.model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=4096,
            model_dimension=4, num_heads=2, seed=13,
        )

    def test_rejects_non_finite_temperature_and_timeout(self):
        for value in (float("nan"), float("inf"), float("-inf"), True):
            with self.subTest(temperature=value), self.assertRaises(ValueError):
                create_reasoning_architect_handler(
                    self.model, self.tokenizer,
                    task_provider=lambda *args, **kwargs: {},
                    temperature=value,
                )
        for value in (float("nan"), float("inf"), float("-inf"), True):
            with self.subTest(timeout_seconds=value), self.assertRaises(ValueError):
                create_reasoning_architect_handler(
                    self.model, self.tokenizer,
                    task_provider=lambda *args, **kwargs: {},
                    timeout_seconds=value,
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
                    "hypotheses": ["Inputs are integers"],
                    "counterexamples": ["Zero and negative operands"],
                    "verification_steps": ["Test positive, zero, negative values"],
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
        self.assertEqual(result["reasoning"]["plan"]["hypotheses"], ["Inputs are integers"])
        self.assertEqual(result["reasoning"]["plan"]["counterexamples"], ["Zero and negative operands"])
        self.assertEqual(result["reasoning"]["plan"]["verification_steps"], ["Test positive, zero, negative values"])
        self.assertEqual(result["engine"], "origin_architect_reasoning")
        self.assertEqual(len(evaluations), 2)
        self.assertEqual(result["execution_status"], "passed")
        self.assertIsNone(result["reasoning"]["evaluation"]["diagnosis"])
        self.assertIn("main.py", result["project_files"])
        self.assertEqual(result["reasoning"]["selected_candidate"]["approach"],
                         "modular implementation: separate responsibilities and make validation and edge cases explicit")
        self.assertTrue(any("Reasoning Planner" in p for p in generated_prompts))
        self.assertTrue(any("Python" in p and "unittest" in p for p in generated_prompts))
        self.assertTrue(any("Python" in p and "type hints" in p for p in generated_prompts))
        candidate_prompts = [p for p in generated_prompts if "Approach to explore:" in p]
        self.assertEqual(len(candidate_prompts), 2)
        self.assertTrue(all("Counterexample-driven checks" in p for p in candidate_prompts))
        self.assertTrue(all("Failure-causality discipline" in p for p in candidate_prompts))
        self.assertTrue(all("Zero and negative operands" in p for p in candidate_prompts))
        self.assertTrue(all("Test positive, zero, negative values" in p for p in candidate_prompts))
        self.assertTrue(all("never infer causation from log order alone" in p for p in candidate_prompts))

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
            self.assertEqual(lessons[0]["success_count"], 1)
            self.assertIn(
                "modular implementation: separate responsibilities and make validation and edge cases explicit",
                lessons[0]["successful_approaches"],
            )

            store.add_verified_lesson(
                language="java", category="fundamentals",
                diagnostic="AssertionError: expected 4 actual 5",
                evaluator_result={"passed": True, "status": "passed", "return_code": 0},
                approach="java-only approach",
            )
            run_number["value"] = 2
            second = handler("別の加算関数を作って", language="python", history=[])
            self.assertTrue(second["verified"])
            planner_prompts = [p for p in prompts if "Reasoning Planner" in p]
            self.assertEqual(len(planner_prompts), 2)
            self.assertIn("Verified historical repair lessons", planner_prompts[1])
            self.assertIn("Re-derive the required behavior", planner_prompts[1])
            self.assertIn("successful approaches observed", planner_prompts[1])
            self.assertIn("modular implementation", planner_prompts[1])
            self.assertIn("Cross-language principles", planner_prompts[1])
            self.assertIn("java", planner_prompts[1])
            self.assertIn("NOT verified for target language", planner_prompts[1])
            self.assertNotIn("java-only approach", planner_prompts[1])

    def test_planner_receives_multi_language_principle_candidates_as_unverified_hypotheses(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArchitectLessonStore(Path(directory) / "lessons.json")
            common = {
                "category": "fundamentals",
                "diagnostic": "AssertionError: expected 4 actual 5",
                "evaluator_result": {"passed": True, "status": "passed", "return_code": 0},
            }
            for language in ("python", "java", "csharp"):
                store.add_verified_lesson(language=language, **common)
            prompts = []

            def fake_generator(model, tokenizer, prompt, **settings):
                prompts.append(prompt)
                if "Reasoning Planner" in prompt:
                    response = {
                        "objective": "Implement addition", "constraints": [],
                        "unknowns": [], "acceptance_criteria": ["trusted tests pass"],
                        "steps": ["implement", "verify"],
                    }
                elif "Adversarial Reviewer" in prompt:
                    response = {"strengths": [], "concerns": [], "assumptions": [], "suggested_checks": []}
                else:
                    response = {"main.py": "def add(a, b): return a + b"}
                return prompt + json.dumps(response)

            handler = create_reasoning_architect_handler(
                self.model, self.tokenizer,
                task_provider=lambda message, *, language, history: {
                    "id": "principle-task", "language": "python", "category": "fundamentals",
                    "prompt": message, "tests": "trusted tests",
                },
                generator=fake_generator,
                evaluator=lambda *args, **kwargs: {
                    "passed": True, "status": "passed", "return_code": 0,
                },
                lesson_store=store,
            )
            result = handler("加算関数を作って", language="python", history=[])
            self.assertTrue(result["verified"])
            planner_prompt = next(prompt for prompt in prompts if "Reasoning Planner" in prompt)
            self.assertIn("Multi-language principle candidates", planner_prompt)
            self.assertIn("behavior_mismatch", planner_prompt)
            self.assertIn("csharp, java, python", planner_prompt)
            self.assertIn("PROPOSED HYPOTHESIS ONLY", planner_prompt)
            self.assertIn("counterexample", planner_prompt)

    def test_challenged_principle_is_excluded_from_planner(self):
        with tempfile.TemporaryDirectory() as directory:
            lessons = ArchitectLessonStore(Path(directory) / "lessons.json")
            common = {"category": "fundamentals", "diagnostic": "AssertionError: expected 4 actual 5",
                "evaluator_result": {"passed": True, "status": "passed", "return_code": 0}}
            for language in ("python", "java", "csharp"):
                lessons.add_verified_lesson(language=language, **common)
            review = ArchitectPrincipleReviewStore(Path(directory) / "reviews.jsonl", lessons)
            challenge = lessons.propose_principle_challenges()[0]
            review.record_evaluation({
                "evaluation_source": "host_independent", "challenge_id": challenge["challenge_id"],
                "hypothesis_id": challenge["hypothesis_id"], "language": challenge["target_languages"][0],
                "case_id": challenge["challenge_cases"][0]["case_id"], "evaluator_id": "trusted-adapter-A",
                "status": "counterexample_found", "task_set_sha256": hashlib.sha256(b"fixed-task-set").hexdigest(),
                "result_digest": hashlib.sha256(b"reproduced-counterexample").hexdigest(),
                "evaluated_at": "2026-12-12T10:00:00+09:00"})
            prompts = []
            def fake_generator(model, tokenizer, prompt, **settings):
                prompts.append(prompt)
                if "Reasoning Planner" in prompt:
                    response = {"objective": "Implement addition", "constraints": [], "unknowns": [],
                        "acceptance_criteria": ["trusted tests pass"], "steps": ["implement", "verify"]}
                elif "Adversarial Reviewer" in prompt:
                    response = {"strengths": [], "concerns": [], "assumptions": [], "suggested_checks": []}
                else:
                    response = {"main.py": "def add(a, b): return a + b"}
                return prompt + json.dumps(response)
            handler = create_reasoning_architect_handler(
                self.model, self.tokenizer,
                task_provider=lambda message, *, language, history: {"id": "challenged", "language": "python",
                    "category": "fundamentals", "prompt": message, "tests": "trusted tests"},
                generator=fake_generator,
                evaluator=lambda *args, **kwargs: {"passed": True, "status": "passed", "return_code": 0},
                lesson_store=lessons, principle_review_store=review)
            result = handler("加算関数を作って", language="python", history=[])
            planner_prompt = next(item for item in prompts if "Reasoning Planner" in item)
            self.assertTrue(result["verified"])
            self.assertIn('"decision": "challenged"', planner_prompt)
            self.assertIn("No eligible multi-language principle hypotheses", planner_prompt)
            self.assertNotIn("STATUS: PROPOSED HYPOTHESIS ONLY", planner_prompt)

    def test_revision_pipeline_auto_discovers_challenged_principles(self):
        with tempfile.TemporaryDirectory() as directory:
            lessons = ArchitectLessonStore(Path(directory) / "lessons.json")
            common = {
                "category": "fundamentals",
                "diagnostic": "AssertionError: expected 4 actual 5",
                "evaluator_result": {"passed": True, "status": "passed", "return_code": 0},
            }
            for language in ("python", "java", "csharp"):
                lessons.add_verified_lesson(language=language, **common)
            review = ArchitectPrincipleReviewStore(Path(directory) / "reviews.jsonl", lessons)
            challenge = lessons.propose_principle_challenges()[0]
            review.record_evaluation({
                "evaluation_source": "host_independent",
                "challenge_id": challenge["challenge_id"],
                "hypothesis_id": challenge["hypothesis_id"],
                "language": challenge["target_languages"][0],
                "case_id": challenge["challenge_cases"][0]["case_id"],
                "evaluator_id": "trusted-adapter-A",
                "status": "counterexample_found",
                "task_set_sha256": hashlib.sha256(b"fixed-task-set").hexdigest(),
                "result_digest": hashlib.sha256(b"reproduced-counterexample").hexdigest(),
                "evaluated_at": "2026-12-12T10:00:00+09:00",
            })

            def fake_generator(model, tokenizer, prompt, **settings):
                if "Reasoning Planner" in prompt:
                    response = {
                        "objective": "Implement addition", "constraints": [],
                        "unknowns": [], "acceptance_criteria": ["trusted tests pass"],
                        "steps": ["implement", "verify"],
                    }
                elif "Adversarial Reviewer" in prompt:
                    response = {"strengths": [], "concerns": [], "assumptions": [],
                        "suggested_checks": []}
                else:
                    response = {"main.py": "def add(a, b): return a + b"}
                return prompt + json.dumps(response)

            generated = []
            def pipeline(candidate, language):
                generated.append((candidate["candidate_id"], language))
                return {
                    "pipeline_status": "generated_unverified",
                    "execution_authorized": False,
                    "automatic_knowledge_promotion": False,
                }

            handler = create_reasoning_architect_handler(
                self.model, self.tokenizer,
                task_provider=lambda message, *, language, history: {
                    "id": "auto-revision", "language": "python",
                    "category": "fundamentals", "prompt": message, "tests": "trusted tests",
                },
                generator=fake_generator,
                evaluator=lambda *args, **kwargs: {
                    "passed": True, "status": "passed", "return_code": 0,
                },
                lesson_store=lessons,
                principle_review_store=review,
                revision_generation_pipeline=pipeline,
            )
            result = handler("加算関数を作って", language="python", history=[])
            self.assertTrue(result["verified"])
            self.assertEqual(result["revision_generation"]["status"], "generated_unverified")
            self.assertEqual(result["revision_generation"]["candidate_count"], 3)
            self.assertEqual(len(generated), 9)
            self.assertEqual({language for _, language in generated}, {"python", "java", "csharp"})
            self.assertFalse(result["revision_generation"]["execution_authorized"])
            self.assertFalse(result["revision_generation"]["automatic_knowledge_promotion"])

    def test_corrupt_principle_review_history_fails_closed_in_planner(self):
        with tempfile.TemporaryDirectory() as directory:
            lessons = ArchitectLessonStore(Path(directory) / "lessons.json")
            common = {"category": "fundamentals", "diagnostic": "AssertionError: expected 4 actual 5",
                "evaluator_result": {"passed": True, "status": "passed", "return_code": 0}}
            for language in ("python", "java", "csharp"):
                lessons.add_verified_lesson(language=language, **common)
            review_path = Path(directory) / "reviews.jsonl"
            review_path.write_text("{broken-json", encoding="utf-8")
            review = ArchitectPrincipleReviewStore(review_path, lessons)
            prompts = []
            def fake_generator(model, tokenizer, prompt, **settings):
                prompts.append(prompt)
                if "Reasoning Planner" in prompt:
                    response = {"objective": "Implement addition", "constraints": [], "unknowns": [],
                        "acceptance_criteria": ["trusted tests pass"], "steps": ["implement", "verify"]}
                elif "Adversarial Reviewer" in prompt:
                    response = {"strengths": [], "concerns": [], "assumptions": [], "suggested_checks": []}
                else:
                    response = {"main.py": "def add(a, b): return a + b"}
                return prompt + json.dumps(response)
            handler = create_reasoning_architect_handler(
                self.model, self.tokenizer,
                task_provider=lambda message, *, language, history: {"id": "corrupt-review", "language": "python",
                    "category": "fundamentals", "prompt": message, "tests": "trusted tests"},
                generator=fake_generator,
                evaluator=lambda *args, **kwargs: {"passed": True, "status": "passed", "return_code": 0},
                lesson_store=lessons, principle_review_store=review)
            result = handler("加算関数を作って", language="python", history=[])
            planner_prompt = next(item for item in prompts if "Reasoning Planner" in item)
            self.assertTrue(result["verified"])
            self.assertIn('"decision": "review_unavailable"', planner_prompt)
            self.assertIn("No eligible multi-language principle hypotheses", planner_prompt)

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



    def test_revision_generation_pipeline_is_opt_in_and_bound_to_architect_result(self):
        with self.assertRaises(ValueError):
            create_reasoning_architect_handler(
                self.model, self.tokenizer,
                task_provider=lambda *args, **kwargs: {},
                revision_generation_pipeline=lambda candidate, language: {},
            )

        pipeline_calls = []
        provider_calls = []

        def fake_generator(model, tokenizer, prompt, **settings):
            if "Reasoning Planner" in prompt:
                response = {"objective": "Implement addition", "constraints": [],
                    "unknowns": [], "acceptance_criteria": ["pass"],
                    "steps": ["implement", "verify"]}
            elif "Adversarial Reviewer" in prompt:
                response = {"strengths": [], "concerns": [], "assumptions": [],
                    "suggested_checks": []}
            else:
                response = {"main.py": "def add(a, b): return a + b"}
            return prompt + json.dumps(response)

        def provider(task, reasoning_result):
            provider_calls.append((task["id"], reasoning_result["status"]))
            return [{
                "candidate_id": "revision-1",
                "is_verified": False,
                "automatic_execution": False,
                "validation_cases": [{"language": "python", "case_id": "case-1"}],
            }]

        def pipeline(candidate, language):
            pipeline_calls.append((candidate["candidate_id"], language))
            return {
                "pipeline_status": "generated_unverified",
                "execution_authorized": False,
                "automatic_knowledge_promotion": False,
                "artifact_sha256": "a" * 64,
            }

        handler = create_reasoning_architect_handler(
            self.model, self.tokenizer,
            task_provider=lambda message, *, language, history: {
                "id": "revision-integration", "language": "python",
                "category": "fundamentals", "prompt": message, "tests": "trusted tests",
            },
            generator=fake_generator,
            evaluator=lambda *args, **kwargs: {
                "passed": True, "status": "passed", "return_code": 0,
            },
            revision_candidate_provider=provider,
            revision_generation_pipeline=pipeline,
        )
        result = handler("加算関数を作って", language="python", history=[])
        self.assertEqual(provider_calls, [("revision-integration", "accepted")])
        self.assertEqual(pipeline_calls, [("revision-1", "python")])
        self.assertEqual(result["revision_generation"]["status"], "generated_unverified")
        self.assertFalse(result["revision_generation"]["execution_authorized"])
        self.assertFalse(result["revision_generation"]["automatic_knowledge_promotion"])
        self.assertEqual(len(result["revision_generation"]["artifacts"]), 1)

if __name__ == "__main__":
    unittest.main()
