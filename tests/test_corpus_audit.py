"""Tests for ORIGIN corpus split auditing."""
import json
import tempfile
import unittest
from pathlib import Path

from src.origin.corpus_audit import audit_corpus_splits


class CorpusAuditTests(unittest.TestCase):
    def _write_splits(self, root: Path, train, validation, test):
        for name, rows in (("train", train), ("validation", validation), ("test", test)):
            (root / f"{name}.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )

    def test_reports_japanese_scripts_and_clean_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._write_splits(
                root,
                [{"text": "これは日本語の学習用文章です。", "source": "a.txt"}],
                [{"text": "カタカナとひらがなの文章です。", "source": "b.txt"}],
                [{"text": "漢字を含む別の評価用文章です。", "source": "c.txt"}],
            )
            report = audit_corpus_splits(root)
            self.assertTrue(report["ready_for_training_review"])
            self.assertEqual(report["errors"], [])
            self.assertGreater(report["splits"]["train"]["script_counts"]["hiragana"], 0)
            self.assertGreater(report["splits"]["validation"]["script_counts"]["katakana"], 0)
            self.assertGreater(report["splits"]["test"]["script_counts"]["kanji"], 0)

    def test_detects_exact_cross_split_duplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            row = {"text": "重複してはいけない文章です。"}
            self._write_splits(root, [row], [{"text": "検証専用の文章です。"}], [row])
            report = audit_corpus_splits(root)
            self.assertFalse(report["ready_for_training_review"])
            self.assertIn("cross_split_exact_duplicates", report["errors"])
            self.assertEqual(report["cross_split_exact_duplicates"][0]["duplicate_documents"], 1)

    def test_reports_missing_or_empty_split(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "train.jsonl").write_text(
                json.dumps({"text": "学習用の文章です。"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            report = audit_corpus_splits(root)
            self.assertFalse(report["ready_for_training_review"])
            self.assertTrue(any(item.startswith("missing_validation_file") for item in report["errors"]))
            self.assertTrue(any(item.startswith("missing_test_file") for item in report["errors"]))

    def test_reports_invalid_json_and_invalid_text(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "train.jsonl").write_text("{bad json}\n", encoding="utf-8")
            (root / "validation.jsonl").write_text(
                json.dumps({"text": "検証用の文章です。"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (root / "test.jsonl").write_text(
                json.dumps({"text": "評価用\ufffd文章です。"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            report = audit_corpus_splits(root)
            self.assertFalse(report["ready_for_training_review"])
            self.assertIn("invalid_json:train:1", report["errors"])
            self.assertIn("invalid_characters:test:1", report["errors"])


if __name__ == "__main__":
    unittest.main()
