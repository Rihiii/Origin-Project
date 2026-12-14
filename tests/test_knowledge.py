from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.origin.knowledge import KnowledgeStore


class KnowledgeStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "knowledge.jsonl"
        self.records = [
            {
                "id": "python-basics", "title": "Python関数の基礎",
                "category": "programming-language", "language": "python",
                "tags": ["Python", "関数", "型ヒント"],
                "content": "Pythonではdefで関数を定義し、引数と戻り値を型ヒントで説明できる。関数は一つの責務に集中させ、入力値を検証し、正常系と境界値を単体テストで確認する。例外は適切な型で扱い、呼び出し側が回復できる情報を提供する。",
                "source": "ORIGIN test fixture", "license": "CC0-1.0", "version": 1,
            },
            {
                "id": "conversation-listening", "title": "傾聴の基本",
                "category": "conversation", "language": "ja",
                "tags": ["会話", "傾聴"],
                "content": "相手の意図を確認し、必要な一点だけ質問する。",
                "source": "ORIGIN test fixture", "license": "CC0-1.0", "version": 1,
            },
        ]
        self.write_records(self.records)

    def tearDown(self):
        self.temp.cleanup()

    def write_records(self, records):
        self.path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
            encoding="utf-8",
        )

    def test_search_finds_japanese_programming_knowledge(self):
        store = KnowledgeStore(self.path)
        results = store.search("Python 関数", language="python")
        self.assertTrue(results)
        self.assertEqual(results[0]["id"], "python-basics")
        self.assertEqual(results[0]["license"], "CC0-1.0")

    def test_language_and_category_filters_are_respected(self):
        store = KnowledgeStore(self.path)
        self.assertEqual(
            [x["id"] for x in store.search("会話 傾聴", language="ja", category="conversation")],
            ["conversation-listening"],
        )
        self.assertEqual(store.search("Python 関数", language="java"), [])

    def test_duplicate_ids_and_invalid_jsonl_are_rejected(self):
        self.write_records(self.records + [dict(self.records[0])])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            KnowledgeStore(self.path)
        self.path.write_text("{broken json\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "JSONL"):
            KnowledgeStore(self.path)

    def test_missing_required_fields_and_oversized_content_are_rejected(self):
        broken = dict(self.records[0])
        broken.pop("license")
        self.write_records([broken])
        with self.assertRaises(ValueError):
            KnowledgeStore(self.path)
        broken = dict(self.records[0], content="x" * 12001)
        self.write_records([broken])
        with self.assertRaisesRegex(ValueError, "too long"):
            KnowledgeStore(self.path)

    def test_result_count_and_content_limits_are_bounded(self):
        store = KnowledgeStore(self.path)
        results = store.search("Python 関数", limit=1, max_content_chars=100)
        self.assertLessEqual(len(results), 1)
        self.assertLessEqual(len(results[0]["content"]), 100)
        self.assertTrue(results[0]["content_truncated"])

    def test_repository_seed_pack_is_valid_and_has_broad_categories(self):
        store = KnowledgeStore(Path("knowledge/base_ja.jsonl"))
        stats = store.stats()
        self.assertGreaterEqual(stats["records"], 40)
        self.assertIn("conversation", stats["categories"])
        self.assertIn("programming-language", stats["categories"])
        self.assertIn("computer-science", stats["categories"])
        self.assertIn("artificial-intelligence", stats["categories"])
        self.assertIn("mathematics", stats["categories"])

    def test_combined_japanese_packs_keep_unique_provenance_and_coverage(self):
        store = KnowledgeStore([
            Path("knowledge/base_ja.jsonl"),
            Path("knowledge/expanded_ja.jsonl"),
        ])
        stats = store.stats()
        self.assertEqual(stats["records"], 148)
        self.assertEqual(stats["categories"]["conversation"], 26)
        self.assertGreaterEqual(stats["categories"]["security"], 6)
        results = store.search("個人情報 認証 セキュリティ", limit=10)
        self.assertTrue(results)
        self.assertTrue(all(item["source"] and item["license"] == "CC0-1.0" for item in results))

    def test_stats_reports_pack_coverage(self):
        stats = KnowledgeStore(self.path).stats()
        self.assertEqual(stats["records"], 2)
        self.assertEqual(stats["categories"]["conversation"], 1)


if __name__ == "__main__":
    unittest.main()
