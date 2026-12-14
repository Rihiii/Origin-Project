"""Tests for ORIGIN's persistent lexical memory store."""
import json
import tempfile
import unittest
from pathlib import Path

from src.origin.memory import MemoryStore


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "memory.json"
        self.store = MemoryStore(self.path)

    def test_add_and_reload_persists_japanese_memory(self):
        saved = self.store.add(
            "ユーザーはWindowsでORIGINを開発している",
            category="preferences",
            tags=["Windows", "開発環境"],
            importance=5,
            metadata={"source": "conversation"},
        )
        loaded = MemoryStore(self.path)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded.get(saved["id"])["content"], saved["content"])
        self.assertEqual(loaded.get(saved["id"])["importance"], 5)

    def test_search_matches_japanese_and_english_terms(self):
        self.store.add("ORIGINはWindows上でPythonを使って開発する", tags=["環境"])
        self.store.add("週末の料理レシピを保存する", category="hobby")
        results = self.store.search("Windows Python")
        self.assertEqual(len(results), 1)
        self.assertIn("Windows", results[0]["content"])
        japanese = self.store.search("料理レシピ")
        self.assertEqual(len(japanese), 1)

    def test_search_supports_category_and_limit(self):
        self.store.add("Pythonの学習", category="study", importance=2)
        self.store.add("Pythonのアプリ開発", category="project", importance=5)
        self.assertEqual(len(self.store.search("Python", limit=1)), 1)
        results = self.store.search("Python", category="study")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["category"], "study")

    def test_duplicate_content_updates_instead_of_adding(self):
        first = self.store.add("同じ情報", tags=["a"], importance=2)
        second = self.store.add("同じ情報", tags=["b"], importance=5)
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(len(self.store), 1)
        self.assertEqual(second["tags"], ["a", "b"])
        self.assertEqual(second["importance"], 5)

    def test_capacity_evicts_lowest_importance_oldest(self):
        store = MemoryStore(self.path, max_entries=2)
        low = store.add("low priority", importance=1)
        store.add("medium priority", importance=3)
        high = store.add("high priority", importance=5)
        self.assertEqual(len(store), 2)
        self.assertIsNone(store.get(low["id"]))
        self.assertIsNotNone(store.get(high["id"]))

    def test_delete_and_list(self):
        one = self.store.add("記憶A", category="a")
        self.store.add("記憶B", category="b")
        self.assertEqual(len(self.store.list_memories(category="a")), 1)
        self.assertTrue(self.store.delete(one["id"]))
        self.assertFalse(self.store.delete(one["id"]))
        self.assertEqual(len(self.store), 1)

    def test_rejects_invalid_inputs_and_corrupt_file(self):
        with self.assertRaises(ValueError):
            MemoryStore(self.path, max_entries=0)
        with self.assertRaises(ValueError):
            self.store.add("   ")
        with self.assertRaises(ValueError):
            self.store.add("valid", importance=6)
        with self.assertRaises(ValueError):
            self.store.search("")
        self.path.write_text("{broken", encoding="utf-8")
        with self.assertRaises(ValueError):
            MemoryStore(self.path)

    def test_add_rolls_back_memory_upsert_when_persistence_fails(self):
        import copy
        from unittest.mock import patch

        self.store.add("existing memory", tags=["before"], metadata={"state": {"ok": True}})
        before_records = self.store.list_memories()
        before_file = self.path.read_bytes()
        with patch.object(self.store, "_save", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.store.add(
                    "existing memory", tags=["after"],
                    metadata={"state": {"ok": False}},
                )
        self.assertEqual(self.store.list_memories(), before_records)
        self.assertEqual(self.path.read_bytes(), before_file)

    def test_add_rolls_back_new_memory_when_persistence_fails(self):
        from unittest.mock import patch

        self.store.add("existing baseline")
        before_records = self.store.list_memories()
        before_file = self.path.read_bytes()
        with patch.object(self.store, "_save", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.store.add("not persisted")
        self.assertEqual(self.store.list_memories(), before_records)
        self.assertEqual(self.path.read_bytes(), before_file)

    def test_delete_rolls_back_when_persistence_fails(self):
        from unittest.mock import patch

        saved = self.store.add("keep this memory")
        before_file = self.path.read_bytes()
        with patch.object(self.store, "_save", side_effect=OSError("read-only disk")):
            with self.assertRaisesRegex(OSError, "read-only disk"):
                self.store.delete(saved["id"])
        self.assertEqual(self.store.get(saved["id"])["content"], "keep this memory")
        self.assertEqual(self.path.read_bytes(), before_file)

    def test_nested_metadata_is_detached_from_inputs_and_results(self):
        source = {"settings": {"theme": "dark"}}
        saved = self.store.add("nested metadata", metadata=source)
        source["settings"]["theme"] = "light"
        saved["metadata"]["settings"]["theme"] = "mutated"
        listed = self.store.list_memories()[0]
        self.assertEqual(listed["metadata"]["settings"]["theme"], "dark")
        listed["metadata"]["settings"]["theme"] = "changed again"
        self.assertEqual(
            self.store.get(saved["id"])["metadata"]["settings"]["theme"], "dark"
        )

    def test_memory_loader_rejects_duplicate_ids_and_invalid_metadata(self):
        first = self.store.add("first memory")
        second = self.store.add("second memory")
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        payload["memories"][1]["id"] = first["id"]
        self.path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate memory IDs"):
            MemoryStore(self.path)

        payload["memories"][1]["id"] = second["id"]
        payload["memories"][1]["metadata"] = ["not", "an", "object"]
        self.path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid record"):
            MemoryStore(self.path)

    def test_legacy_schema_without_metadata_remains_readable(self):
        saved = self.store.add("legacy memory")
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        payload["memories"][0].pop("metadata")
        self.path.write_text(json.dumps(payload), encoding="utf-8")
        restored = MemoryStore(self.path)
        self.assertEqual(restored.get(saved["id"])["metadata"], {})

    def test_memory_loader_reports_invalid_utf8_file(self):
        self.path.write_bytes(b"\\xff")
        with self.assertRaisesRegex(ValueError, "could not read memory"):
            MemoryStore(self.path)

    def test_metadata_rejects_non_finite_json_numbers(self):
        with self.assertRaisesRegex(TypeError, "finite JSON"):
            self.store.add("non finite", metadata={"score": float("nan")})

    def test_metadata_must_be_json_serializable(self):
        with self.assertRaises(TypeError):
            self.store.add("memory", metadata={"bad": object()})


if __name__ == "__main__":
    unittest.main()
