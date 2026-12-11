"""Tests for the top-level ORIGIN conversation/Architect dispatcher."""
import tempfile
import unittest
from pathlib import Path

from src.origin import (
    CharacterTokenizer,
    ConversationSession,
    OriginAssistant,
    create_architect_handler,
    create_verified_architect_handler,
    create_improving_verified_architect_handler,
    ArchitectLessonStore,
    TransformerLanguageModel,
)


class OriginAssistantTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        corpus = [
            "### 指示:\n会話の流れを踏まえて、ユーザーの最新の発言に返答してください。"
            "\n### 入力:\n### システム指示:\nあなたはORIGINです。"
            "\n### ユーザー:\nこんにちは\n### ORIGIN:\nこんにちは。"
            "\n### 回答:\n",
            "Pythonで関数を作って",
            "Architect generated source",
        ]
        self.tokenizer = CharacterTokenizer(corpus)
        self.model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=256,
            model_dimension=4, num_heads=2, seed=17,
        )
        self.session = ConversationSession(
            self.model, self.tokenizer,
            history_path=Path(self.temp.name) / "history.json",
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_programming_request_calls_architect_and_shares_history(self):
        calls = []

        def architect(message, *, language, history):
            calls.append((message, language, history))
            return {"answer": "def add(a, b): return a + b", "engine": "test-architect"}

        assistant = OriginAssistant(self.session, architect_handler=architect)
        result = assistant.handle("Pythonで関数を作って")

        self.assertEqual(result["mode"], "architect")
        self.assertEqual(result["engine"], "test-architect")
        self.assertEqual(calls[0][1], "python")
        self.assertEqual(calls[0][2], [])
        self.assertEqual([turn["role"] for turn in self.session.turns], ["user", "assistant"])
        self.assertEqual(self.session.turns[-1]["content"], "def add(a, b): return a + b")

        # The shared exchange is available to the next Architect invocation.
        assistant.handle("Javaでクラスを作って")
        self.assertEqual(len(calls[1][2]), 2)
        self.assertEqual(calls[1][2][-1]["content"], "def add(a, b): return a + b")

    def test_programming_request_without_handler_is_not_fabricated(self):
        assistant = OriginAssistant(self.session)
        result = assistant.handle("C++でプログラムを作って")
        self.assertEqual(result["status"], "architect_unavailable")
        self.assertIsNone(result["answer"])
        self.assertEqual(self.session.turns, [])

    def test_conversation_request_uses_conversation_session(self):
        assistant = OriginAssistant(self.session)
        result = assistant.handle(
            "こんにちは", max_new_tokens=1, temperature=0, seed=4,
            stop_sequences=(),
        )
        self.assertEqual(result["mode"], "conversation")
        self.assertEqual(result["status"], "completed")
        self.assertEqual([turn["role"] for turn in self.session.turns], ["user", "assistant"])

    def test_architect_handler_must_return_nonempty_answer(self):
        assistant = OriginAssistant(self.session, architect_handler=lambda *a, **k: "")
        with self.assertRaises(ValueError):
            assistant.handle("Pythonで関数を作って")
        self.assertEqual(self.session.turns, [])

    def test_conversation_options_are_not_forwarded_to_architect(self):
        assistant = OriginAssistant(self.session, architect_handler=lambda *a, **k: "done")
        with self.assertRaises(TypeError):
            assistant.handle("Pythonで関数を作って", max_new_tokens=10)
        self.assertEqual(self.session.turns, [])

    def test_verified_architect_rejects_non_finite_generation_and_timeout_limits(self):
        task_provider = lambda *args, **kwargs: {}
        for value in (float("nan"), float("inf"), float("-inf"), True):
            with self.subTest(temperature=value), self.assertRaises(ValueError):
                create_verified_architect_handler(
                    self.model, self.tokenizer, task_provider=task_provider,
                    temperature=value,
                )
        for value in (float("nan"), float("inf"), float("-inf"), True):
            with self.subTest(timeout_seconds=value), self.assertRaises(ValueError):
                create_verified_architect_handler(
                    self.model, self.tokenizer, task_provider=task_provider,
                    timeout_seconds=value,
                )

    def test_model_backed_architect_factory_generates_in_requested_language(self):
        seen = {}

        def fake_generator(model, tokenizer, prompt, **settings):
            seen["prompt"] = prompt
            seen["settings"] = settings
            return prompt + "public class Demo {}"

        handler = create_architect_handler(
            self.model, self.tokenizer, generator=fake_generator,
            max_new_tokens=24, temperature=0.0, top_k=1, seed=9,
        )
        assistant = OriginAssistant(self.session, architect_handler=handler)
        result = assistant.handle("C#でクラスを作って")

        self.assertEqual(result["mode"], "architect")
        self.assertEqual(result["language"], "csharp")
        self.assertEqual(result["execution_status"], "not_run")
        self.assertIn("C#", seen["prompt"])
        self.assertEqual(seen["settings"]["max_new_tokens"], 24)
        self.assertIn("自動コンパイル・実行・テストされていません", result["verification_note"])

    def test_basic_architect_rejects_non_finite_temperature(self):
        for value in (float("nan"), float("inf"), float("-inf"), True):
            with self.subTest(temperature=value), self.assertRaises(ValueError):
                create_architect_handler(
                    self.model, self.tokenizer, temperature=value
                )

    def test_model_backed_architect_factory_validates_generation_limits(self):
        with self.assertRaises(ValueError):
            create_architect_handler(self.model, self.tokenizer, max_new_tokens=0)

    def test_invalid_constructor_arguments_are_rejected(self):
        with self.assertRaises(TypeError):
            OriginAssistant(object())
        with self.assertRaises(TypeError):
            OriginAssistant(self.session, architect_handler="not callable")



    def test_improving_verified_architect_is_connected_to_origin_assistant(self):
        generation_prompts = []
        evaluations = []

        def fake_generator(model, tokenizer, prompt, **settings):
            generation_prompts.append(prompt)
            if "Improvement Planner" in prompt:
                import json
                plans = [{
                    "title": "Correct addition", "hypothesis": "The current implementation subtracts",
                    "change": "Replace subtraction with addition", "expected_benefit": "Pass addition behavior",
                    "risk": "Low", "validation_focus": "Positive and negative integer inputs",
                }]
                return prompt + json.dumps(plans)
            if "Improvement Implementer" in prompt:
                import json
                return prompt + json.dumps({"main.py": "def add(a, b): return a + b\n"})
            import json
            return prompt + json.dumps({"main.py": "def add(a, b): return a - b\n"})

        def task_provider(message, *, language, history):
            return {
                "id": "integrated-add", "language": language or "python",
                "prompt": message,
                "category": "fundamentals",
                "tests": "import unittest\nfrom candidate import add\nclass T(unittest.TestCase):\n def test_add(self): self.assertEqual(add(2, 3), 5)\n",
            }

        def evaluator(language, files, *, timeout_seconds):
            evaluations.append(files["main.py"])
            passed = "a + b" in files["main.py"]
            return {
                "passed": passed,
                "status": "passed" if passed else "compile_or_test_failed",
                "return_code": 0 if passed else 1,
                "stderr": "" if passed else "AssertionError: expected 5 actual -1",
            }

        lessons = ArchitectLessonStore(Path(self.temp.name) / "architect-lessons.json")
        handler = create_improving_verified_architect_handler(
            self.model, self.tokenizer,
            task_provider=task_provider,
            generator=fake_generator,
            evaluator=evaluator,
            lesson_store=lessons,
            max_candidates=1,
        )
        assistant = OriginAssistant(self.session, architect_handler=handler)
        result = assistant.handle("Pythonで加算関数を作って")

        self.assertEqual(result["mode"], "architect")
        self.assertTrue(result["verified"])
        self.assertTrue(result["improvement_enabled"])
        self.assertTrue(result["improvement_report"]["accepted"])
        self.assertIn("a + b", result["project_files"]["main.py"])
        self.assertEqual(len(generation_prompts), 3)
        self.assertEqual(len(evaluations), 3)
        remembered = lessons.retrieve(
            language="python", category="fundamentals",
            diagnostic="AssertionError: expected 5 actual -1",
        )
        self.assertEqual(len(remembered), 1)

    def test_verified_architect_generates_and_checks_multifile_project(self):
        generated = []

        def fake_generator(model, tokenizer, prompt, **settings):
            generated.append(prompt)
            return prompt + '{"main.py": "def add(a, b):\\n    return a + b\\n", "math_utils.py": "def twice(x):\\n    return x * 2\\n"}'

        def task_provider(message, *, language, history):
            return {
                "id": "trusted-add",
                "language": language or "python",
                "prompt": message,
                "tests": "import unittest\\nfrom candidate import add\\nclass AddTests(unittest.TestCase):\\n    def test_add(self): self.assertEqual(add(2, 3), 5)\\n",
            }

        def evaluator(language, files, *, timeout_seconds):
            self.assertEqual(language, "python")
            self.assertIn("__origin_tests__/test_project.py", files)
            self.assertIn("math_utils.py", files)
            return {"passed": True, "status": "passed", "return_code": 0, "stdout": "OK", "stderr": ""}

        handler = create_verified_architect_handler(
            self.model, self.tokenizer, task_provider=task_provider,
            generator=fake_generator, evaluator=evaluator,
        )
        assistant = OriginAssistant(self.session, architect_handler=handler)
        result = assistant.handle("Pythonで加算モジュールを作って")

        self.assertTrue(result["verified"])
        self.assertEqual(result["execution_status"], "passed")
        self.assertEqual(result["engine"], "origin_architect_verified")
        self.assertIn("main.py", result["project_files"])
        self.assertNotIn("__origin_tests__/test_project.py", result["project_files"])
        self.assertEqual(len(generated), 1)

    def test_verified_architect_repairs_compile_or_test_failure(self):
        generation_count = []
        evaluations = []

        def fake_generator(model, tokenizer, prompt, **settings):
            generation_count.append(prompt)
            if len(generation_count) == 1:
                files = {"main.py": "def add(a, b): return a - b\\n"}
            else:
                files = {"main.py": "def add(a, b): return a + b\\n"}
            import json
            return prompt + json.dumps(files)

        def task_provider(message, *, language, history):
            return {
                "id": "repair-add", "language": "python", "prompt": message,
                "tests": "import unittest\\nfrom candidate import add\\nclass AddTests(unittest.TestCase):\\n    def test_add(self): self.assertEqual(add(2, 3), 5)\\n",
            }

        def evaluator(language, files, *, timeout_seconds):
            evaluations.append(files["main.py"])
            if len(evaluations) == 1:
                return {"passed": False, "status": "compile_or_test_failed", "return_code": 1, "stderr": "AssertionError"}
            return {"passed": True, "status": "passed", "return_code": 0, "stderr": ""}

        handler = create_verified_architect_handler(
            self.model, self.tokenizer, task_provider=task_provider,
            generator=fake_generator, evaluator=evaluator, max_repair_attempts=1,
        )
        result = handler("Pythonで加算関数を作って", language="python", history=[])

        self.assertTrue(result["verified"])
        self.assertEqual(result["repair_attempts"], 1)
        self.assertEqual(len(evaluations), 2)
        self.assertIn("a + b", result["project_files"]["main.py"])

    def test_verified_architect_does_not_repair_when_sandbox_unavailable(self):
        calls = []

        def fake_generator(model, tokenizer, prompt, **settings):
            calls.append(prompt)
            return prompt + '{"main.py": "print(1)\\n"}'

        def task_provider(message, *, language, history):
            return {
                "id": "sandbox-check", "language": "python", "prompt": message,
                "tests": "import unittest\\nclass SmokeTests(unittest.TestCase):\\n    def test_ok(self): self.assertTrue(True)\\n",
            }

        def evaluator(language, files, *, timeout_seconds):
            return {"passed": False, "status": "sandbox_unavailable", "return_code": None, "stderr": "Docker unavailable"}

        handler = create_verified_architect_handler(
            self.model, self.tokenizer, task_provider=task_provider,
            generator=fake_generator, evaluator=evaluator, max_repair_attempts=2,
        )
        result = handler("Pythonで簡単なプログラムを作って", language="python", history=[])

        self.assertFalse(result["verified"])
        self.assertEqual(result["execution_status"], "sandbox_unavailable")
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["repair_attempts"], 0)

    def test_verified_architect_requires_host_supplied_test_harness(self):
        handler = create_verified_architect_handler(
            self.model, self.tokenizer,
            task_provider=lambda message, *, language, history: {
                "id": "missing-tests", "language": "python", "prompt": message,
            },
            generator=lambda *args, **kwargs: "{}",
            evaluator=lambda *args, **kwargs: {"passed": True, "status": "passed"},
        )
        with self.assertRaises(ValueError):
            handler("Pythonで関数を作って", language="python", history=[])


if __name__ == "__main__":
    unittest.main()
