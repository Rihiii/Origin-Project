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

    def test_rejects_empty_api_key(self):
        with tempfile.TemporaryDirectory() as directory:
            store = APIUserRuntimeStore(directory)
            with self.assertRaises(ValueError):
                store.memory_store("")


if __name__ == "__main__":
    unittest.main()
