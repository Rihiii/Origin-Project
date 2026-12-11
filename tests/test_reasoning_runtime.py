"""Tests for the persistent reasoning runtime."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.origin.reasoning_runtime import create_persistent_reasoning_runtime


class FakeTokenizer:
    vocabulary_size = 8

    def encode(self, text):
        return [1] * max(1, len(text.split()))

    def decode(self, tokens):
        return ""


class FakeModel:
    vocabulary_size = 8
    context_size = 256


class PersistentReasoningRuntimeTests(unittest.TestCase):
    def task_provider(self, message, *, language, history):
        return {
            "id": "runtime-test",
            "language": language or "python",
            "prompt": message,
            "tests": "def test_placeholder():\\n    assert True\\n",
        }

    def test_runtime_connects_persistent_conversation_memory_and_lessons(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = create_persistent_reasoning_runtime(
                FakeModel(), FakeTokenizer(),
                task_provider=self.task_provider,
                data_directory=directory,
            )
            self.assertIs(runtime.assistant.conversation, runtime.conversation)
            self.assertIs(runtime.assistant.memory_store, runtime.memory_store)
            self.assertIs(runtime.assistant.lesson_store, runtime.lesson_store)
            runtime.memory_store.add("verified runtime fact", category="general")
            self.assertEqual(len(runtime.memory_store.search("runtime fact")), 1)
            self.assertTrue((Path(directory) / "sessions" / "default.json").parent.exists())

            reopened = create_persistent_reasoning_runtime(
                FakeModel(), FakeTokenizer(),
                task_provider=self.task_provider,
                data_directory=directory,
            )
            self.assertEqual(len(reopened.memory_store.search("runtime fact")), 1)

    def test_normal_chat_receives_persistent_memory_automatically(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = create_persistent_reasoning_runtime(
                FakeModel(), FakeTokenizer(),
                task_provider=self.task_provider,
                data_directory=directory,
            )
            captured = {}
            def fake_reply(message, **options):
                captured.update(options)
                return {"answer": "hello"}
            runtime.conversation.reply = fake_reply
            result = runtime.assistant.handle("こんにちは")
            self.assertEqual(result["answer"], "hello")
            self.assertIs(captured["memory_store"], runtime.memory_store)
            self.assertEqual(captured["memory_limit"], 3)

    def test_session_names_are_path_safe(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("../escape", "has space", ""):
                with self.subTest(name=name):
                    with self.assertRaises(ValueError):
                        create_persistent_reasoning_runtime(
                            FakeModel(), FakeTokenizer(),
                            task_provider=self.task_provider,
                            data_directory=directory,
                            session_name=name,
                        )

    def test_task_provider_is_mandatory(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(TypeError):
                create_persistent_reasoning_runtime(
                    FakeModel(), FakeTokenizer(),
                    task_provider=None,
                    data_directory=directory,
                )


if __name__ == "__main__":
    unittest.main()
