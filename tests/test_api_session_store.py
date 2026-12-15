"""Tests for per-client API conversation and memory persistence."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from api.session_store import APIUserRuntimeStore


class FakeTokenizer:
    vocabulary_size = 8

    def encode(self, text):
        return [1]


class FakeModel:
    vocabulary_size = 8
    context_size = 128


class APIUserRuntimeStoreTests(unittest.TestCase):
    def test_conversation_is_persisted_and_isolated_per_api_key(self):
        with tempfile.TemporaryDirectory() as directory:
            store = APIUserRuntimeStore(directory)
            model, tokenizer = FakeModel(), FakeTokenizer()
            first = store.conversation("org_live_first-secret", model, tokenizer)
            first.record_exchange("質問", "回答")
            second = store.conversation("org_live_second-secret", model, tokenizer)
            self.assertEqual(second.export_history(), [])

            reopened = APIUserRuntimeStore(directory)
            restored = reopened.conversation("org_live_first-secret", model, tokenizer)
            self.assertEqual(
                [(item["role"], item["content"]) for item in restored.export_history()],
                [("user", "質問"), ("assistant", "回答")],
            )
            self.assertNotIn("first-secret", str(restored.history_path))
            self.assertNotIn("second-secret", str(second.history_path))
            self.assertEqual(store.max_history_turns, 100)


    def test_native_conversation_ids_isolate_transcripts_for_the_same_api_key(self):
        with tempfile.TemporaryDirectory() as directory:
            store = APIUserRuntimeStore(directory)
            model, tokenizer = FakeModel(), FakeTokenizer()
            first = store.conversation(
                "org_live_same-native-user", model, tokenizer,
                conversation_id="homework",
            )
            first.record_exchange("数学の質問", "式を整理しましょう。")
            second = store.conversation(
                "org_live_same-native-user", model, tokenizer,
                conversation_id="travel",
            )
            self.assertEqual(second.export_history(), [])

            reopened = APIUserRuntimeStore(directory)
            restored = reopened.conversation(
                "org_live_same-native-user", model, tokenizer,
                conversation_id="homework",
            )
            self.assertEqual(restored.export_history(), first.export_history())
            self.assertNotEqual(restored.history_path, second.history_path)
            self.assertNotIn("homework", str(restored.history_path))

    def test_memories_are_persistent_and_isolated_per_api_key(self):
        with tempfile.TemporaryDirectory() as directory:
            store = APIUserRuntimeStore(directory)
            first = store.memory_store("org_live_first")
            first.add("approved fact", category="user_approved")
            second = store.memory_store("org_live_second")
            self.assertEqual(second.list_memories(), [])

            reopened = APIUserRuntimeStore(directory)
            restored = reopened.memory_store("org_live_first")
            self.assertEqual(len(restored.search("approved fact")), 1)


    def test_torch_conversation_is_persisted_and_isolated_per_api_key(self):
        from src.origin.memory import MemoryStore

        def generator(_model, _tokenizer, prompt, **_kwargs):
            return prompt + "PyTorchからの応答です。"

        with tempfile.TemporaryDirectory() as directory:
            store = APIUserRuntimeStore(directory)
            model, tokenizer = FakeModel(), FakeTokenizer()
            first = store.torch_conversation(
                "org_live_first-torch", model, tokenizer, generator=generator
            )
            first.add_memory("ユーザーは日本語を希望する", category="preferences")
            first.reply("何語で返す？", max_new_tokens=12, temperature=0, top_k=1)
            second = store.torch_conversation(
                "org_live_second-torch", model, tokenizer, generator=generator
            )
            self.assertEqual(second.export_history(), [])
            self.assertEqual(second.memory_store.list_memories(), [])

            reopened = APIUserRuntimeStore(directory)
            restored = reopened.torch_conversation(
                "org_live_first-torch", model, tokenizer, generator=generator
            )
            self.assertEqual(len(restored.export_history()), 2)
            self.assertEqual(len(restored.memory_store.list_memories()), 1)
            self.assertEqual(restored.max_history_turns, 100)
            self.assertNotIn("first-torch", str(restored.history_path))

    def test_native_and_torch_sessions_use_separate_history_files(self):
        def generator(_model, _tokenizer, prompt, **_kwargs):
            return prompt + "OK"

        with tempfile.TemporaryDirectory() as directory:
            store = APIUserRuntimeStore(directory)
            model, tokenizer = FakeModel(), FakeTokenizer()
            native = store.conversation("org_live_same-key", model, tokenizer)
            torch_session = store.torch_conversation(
                "org_live_same-key", model, tokenizer, generator=generator
            )
            self.assertNotEqual(native.history_path, torch_session.history_path)
            self.assertTrue(str(native.history_path).endswith("conversation.json"))
            self.assertTrue(str(torch_session.history_path).endswith("torch_conversation.json"))


    def test_conversation_ids_isolate_transcripts_but_share_user_memory(self):
        def generator(_model, _tokenizer, prompt, **_kwargs):
            return prompt + "独立した会話です。"

        with tempfile.TemporaryDirectory() as directory:
            store = APIUserRuntimeStore(directory)
            model, tokenizer = FakeModel(), FakeTokenizer()
            first = store.torch_conversation(
                "org_live_same-user", model, tokenizer,
                conversation_id="study-thread", generator=generator,
            )
            first.add_memory("ユーザーは日本語で話したい", category="preferences")
            first.reply("会話Aの質問", max_new_tokens=8, temperature=0, top_k=1)

            second = store.torch_conversation(
                "org_live_same-user", model, tokenizer,
                conversation_id="travel-thread", generator=generator,
            )
            self.assertEqual(second.export_history(), [])
            self.assertEqual(len(second.memory_store.list_memories()), 1)

            reopened = APIUserRuntimeStore(directory)
            restored_first = reopened.torch_conversation(
                "org_live_same-user", model, tokenizer,
                conversation_id="study-thread", generator=generator,
            )
            restored_second = reopened.torch_conversation(
                "org_live_same-user", model, tokenizer,
                conversation_id="travel-thread", generator=generator,
            )
            self.assertEqual(restored_first.export_history(), first.export_history())
            self.assertEqual(restored_second.export_history(), [])
            self.assertNotIn("study-thread", str(restored_first.history_path))
            self.assertNotEqual(restored_first.history_path, restored_second.history_path)

    def test_conversation_ids_are_validated_before_creating_sessions(self):
        with tempfile.TemporaryDirectory() as directory:
            store = APIUserRuntimeStore(directory)
            model, tokenizer = FakeModel(), FakeTokenizer()
            for invalid in ("", "  ", "x" * 129, "bad" + chr(10) + "thread"):
                with self.subTest(invalid=invalid):
                    with self.assertRaises(ValueError):
                        store.conversation(
                            "org_live_user", model, tokenizer,
                            conversation_id=invalid,
                        )

    def test_rejects_empty_api_key(self):
        with tempfile.TemporaryDirectory() as directory:
            store = APIUserRuntimeStore(directory)
            with self.assertRaises(ValueError):
                store.memory_store("")


if __name__ == "__main__":
    unittest.main()
