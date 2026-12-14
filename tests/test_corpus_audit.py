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

    def test_detects_cross_split_duplicates_after_training_normalization(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._write_splits(
                root,
                [{"text": "Alpha\r\n  Beta\tGamma\x01"}],
                [{"text": "Alpha\nBeta\tGamma"}],
                [{"text": "A distinct held-out evaluation document."}],
            )
            report = audit_corpus_splits(root)
            self.assertFalse(report["ready_for_training_review"])
            self.assertEqual(
                report["cross_split_exact_duplicates"],
                [{"splits": ["train", "validation"], "duplicate_documents": 1}],
            )
            self.assertIn("cross_split_exact_duplicates", report["errors"])

    def test_unique_document_counts_match_normalized_training_documents(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._write_splits(
                root,
                [
                    {"text": "First\r\nsecond"},
                    {"text": "First\nsecond"},
                    {"text": "Third distinct document"},
                ],
                [{"text": "validation document unique"}],
                [{"text": "test document unique"}],
            )
            report = audit_corpus_splits(root)
            self.assertEqual(report["splits"]["train"]["documents"], 3)
            self.assertEqual(report["splits"]["train"]["unique_documents"], 2)
            # Same-split duplicates are counted here and removed by the
            # training iterator; only cross-split leakage blocks the audit.
            self.assertEqual(report["cross_split_exact_duplicates"], [])
            self.assertTrue(report["ready_for_training_review"])

    def test_detects_cross_split_provenance_group_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._write_splits(
                root,
                [{"text": "Train content is distinct.", "source_group": "same-source-hash"}],
                [{"text": "Validation content is distinct.", "source_group": "same-source-hash"}],
                [{"text": "Test content is distinct.", "source_group": "test-source-hash"}],
            )
            report = audit_corpus_splits(root)
            self.assertFalse(report["ready_for_training_review"])
            self.assertEqual(
                report["cross_split_source_leakage"],
                [{"splits": ["train", "validation"], "source_groups": 1}],
            )
            self.assertIn("cross_split_source_leakage", report["errors"])
            self.assertEqual(report["splits"]["train"]["source_groups"], 1)
            self.assertEqual(report["splits"]["validation"]["source_groups"], 1)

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

    def test_large_corpus_audit_counts_unique_leaks_with_disk_index(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shared = {"text": "shared cross-split audit fixture", "source": "shared.txt"}
            for split in ("train", "validation", "test"):
                path = root / f"{split}.jsonl"
                with path.open("w", encoding="utf-8") as handle:
                    for index in range(2500):
                        record = {"text": f"{split} document number {index:05d} unique"}
                        handle.write(json.dumps(record) + "\n")
                    if split in ("train", "validation", "test"):
                        handle.write(json.dumps(shared) + "\n")
                    if split == "test":
                        # A repeated copy inside one split must not inflate the
                        # number of unique documents shared with other splits.
                        handle.write(json.dumps(shared) + "\n")

            report = audit_corpus_splits(root)
            self.assertFalse(report["ready_for_training_review"])
            self.assertEqual(report["splits"]["train"]["documents"], 2501)
            self.assertEqual(report["splits"]["train"]["unique_documents"], 2501)
            self.assertEqual(report["splits"]["test"]["documents"], 2502)
            self.assertEqual(report["splits"]["test"]["unique_documents"], 2501)
            self.assertEqual(
                report["cross_split_exact_duplicates"],
                [
                    {"splits": ["train", "validation"], "duplicate_documents": 1},
                    {"splits": ["train", "test"], "duplicate_documents": 1},
                    {"splits": ["validation", "test"], "duplicate_documents": 1},
                ],
            )
            self.assertIn("cross_split_exact_duplicates", report["errors"])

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
