import json
import tempfile
import unittest
from pathlib import Path

from src.origin import (
    CharacterTokenizer,
    ConversationSession,
    MemoryStore,
    TransformerLanguageModel,
    create_reasoning_origin_assistant,
)


class ReasoningIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tokenizer = CharacterTokenizer([
            "ORIGIN reasoning planner implement code Python add function",
            "こんにちは Pythonで加算関数を作って",
        ])
        self.model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size,
            context_size=8192,
            model_dimension=4,
            num_heads=2,
            seed=23,
        )
        self.session = ConversationSession(
            self.model,
            self.tokenizer,
            history_path=Path(self.temp.name) / "history.json",
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_factory_routes_programming_through_reasoning_architect(self):
        prompts = []
        evaluations = []

        def generator(model, tokenizer, prompt, **settings):
            prompts.append(prompt)
            if "Adversarial Reviewer" in prompt:
                response = {
                    "strengths": ["Readable implementation"],
                    "concerns": ["Check edge cases"],
                    "assumptions": ["Inputs are integers"],
                    "suggested_checks": ["Test negative values"],
                }
            elif "Reasoning Planner" in prompt:
                response = {
                    "objective": "Implement integer addition",
                    "constraints": ["Keep the add(a, b) interface"],
                    "unknowns": [],
                    "acceptance_criteria": ["Trusted tests pass"],
                    "steps": ["Inspect", "Implement", "Verify"],
                }
            else:
                candidate = prompt.split("candidate: ", 1)[1].splitlines()[0]
                source = "def add(a, b): return a - b"
                if candidate != "1":
                    source = "def add(a, b): return a + b"
                response = {"main.py": source}
            return prompt + json.dumps(response)

        def task_provider(message, *, language, history):
            return {
                "id": "integration-add",
                "language": language or "python",
                "prompt": message,
                "tests": "trusted host test harness",
            }

        def evaluator(language, files, *, timeout_seconds):
            source = files["main.py"]
            evaluations.append(source)
            passed = "a + b" in source
            return {
                "passed": passed,
                "status": "passed" if passed else "compile_or_test_failed",
                "return_code": 0 if passed else 1,
                "stderr": "" if passed else "addition behavior is incorrect",
            }

        persistent_memory = MemoryStore(Path(self.temp.name) / "origin-memory.json")
        assistant = create_reasoning_origin_assistant(
            self.session,
            self.model,
            self.tokenizer,
            task_provider=task_provider,
            generator=generator,
            evaluator=evaluator,
            memory_store=persistent_memory,
            candidate_count=2,
            max_attempts=2,
        )
        result = assistant.handle("Pythonで加算関数を作って")

        self.assertEqual(result["mode"], "architect")
        self.assertEqual(result["engine"], "origin_architect_reasoning")
        self.assertTrue(result["verified"])
        self.assertEqual(result["reasoning"]["status"], "accepted")
        self.assertTrue(result["reasoning"]["memory"]["saved_verified_experience"])
        self.assertEqual(len(persistent_memory.list_memories(category="reasoning_verified")), 1)
        self.assertEqual(len(evaluations), 2)
        self.assertIn("main.py", result["project_files"])
        self.assertTrue(any("Reasoning Planner" in prompt for prompt in prompts))
        self.assertEqual([turn["role"] for turn in self.session.turns], ["user", "assistant"])

    def test_factory_rejects_missing_task_provider(self):
        with self.assertRaises(TypeError):
            create_reasoning_origin_assistant(
                self.session,
                self.model,
                self.tokenizer,
                task_provider=None,
            )


if __name__ == "__main__":
    unittest.main()
