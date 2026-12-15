"""Tests for the provenance-aware Japanese pretraining corpus preparation."""
import json
import tempfile
import unittest
from pathlib import Path

from examples.prepare_origin_torch_pretraining_corpus import prepare_corpus_from_rows


def row(index, *, japanese=True, source_url=None, text=None):
    body = text or (
        (f"日本語の学習用資料{index}。これは自然言語処理の研究と文章理解に関する説明です。"
         "文章の内容や表現を分析し、語彙や文法の関係を学習するために使用します。") * 4
    )
    return {
        "text": body if japanese else "This is English text used for a test fixture only.",
        "meta": {
            "id": str(index),
            "title": f"資料{index}",
            "url": source_url or f"https://ja.wikipedia.org/wiki/資料{index}",
        },
    }


class PrepareOriginPretrainingCorpusTests(unittest.TestCase):
    def test_prepares_deduplicated_train_validation_test_splits_with_provenance(self):
        rows = [row(index) for index in range(30)]
        rows.extend([
            row("english", japanese=False),
            row("bad-url", source_url="https://example.com/not-wikipedia"),
            row("duplicate", text=rows[0]["text"]),
        ])
        with tempfile.TemporaryDirectory() as directory:
            manifest = prepare_corpus_from_rows(
                rows, directory, dataset_revision="a" * 40,
                max_documents=40, min_documents=20, seed=7,
            )
            self.assertEqual(manifest["counts"]["documents_selected"], 30)
            self.assertEqual(manifest["counts"]["duplicate_texts_removed"], 1)
            self.assertEqual(manifest["counts"]["rows_rejected"], 2)
            self.assertEqual(manifest["license"], "CC-BY-SA-3.0")
            self.assertEqual(sum(x["documents"] for x in manifest["splits"].values()), 30)
            for split in ("train", "validation", "test"):
                records = [
                    json.loads(line)
                    for line in (Path(directory) / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
                ]
                self.assertTrue(records)
                self.assertTrue(all(record["text"].strip() for record in records))

    def test_rejects_small_or_unprovenanced_corpora(self):
        rows = [row(i) for i in range(8)]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "at least 10 required"):
                prepare_corpus_from_rows(
                    rows, directory, dataset_revision="b" * 40,
                    max_documents=10, min_documents=10,
                )


if __name__ == "__main__":
    unittest.main()
