"""Tests for the top-level ORIGIN conversation/Architect dispatcher."""
import tempfile
import unittest
from pathlib import Path

from src.origin import (
    CharacterTokenizer,
    ConversationSession,
    OriginAssistant,
    create_architect_handler,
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

    def test_model_backed_architect_factory_validates_generation_limits(self):
        with self.assertRaises(ValueError):
            create_architect_handler(self.model, self.tokenizer, max_new_tokens=0)

    def test_invalid_constructor_arguments_are_rejected(self):
        with self.assertRaises(TypeError):
            OriginAssistant(object())
        with self.assertRaises(TypeError):
            OriginAssistant(self.session, architect_handler="not callable")


if __name__ == "__main__":
    unittest.main()
