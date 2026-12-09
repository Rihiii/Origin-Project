"""Tests for the real-corpus ORIGIN training entry point."""
import tempfile
import unittest
from pathlib import Path

from examples.train_origin import build_training_data, load_corpus


class TrainOriginTests(unittest.TestCase):
    def test_load_corpus_reads_and_deduplicates_utf8_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.txt").write_text("これは十分な長さがある日本語の学習文章です。", encoding="utf-8")
            (root / "nested").mkdir()
            (root / "nested" / "b.md").write_text("これは十分な長さがある日本語の学習文章です。", encoding="utf-8")
            (root / "nested" / "c.txt").write_text("ORIGIN learns from independently supplied text documents.", encoding="utf-8")
            (root / "d.txt").write_text("A separate document provides held out validation examples.", encoding="utf-8")
            documents = load_corpus(root)
        self.assertEqual(len(documents), 3)
        self.assertTrue(any("ORIGIN" in item for item in documents))

    def test_training_data_uses_byte_bpe_and_separate_splits(self):
        documents = [
            f"Document number {index} contains distinct information for ORIGIN training."
            for index in range(10)
        ]
        tokenizer, loader, validation, test, counts = build_training_data(
            documents, seed=7, vocab_size=270, context_size=4, batch_size=2
        )
        self.assertEqual(tokenizer.to_dict()["type"], "byte_bpe")
        self.assertEqual(sum(counts.values()), len(documents))
        self.assertTrue(validation)
        self.assertTrue(test)
        self.assertTrue(next(iter(loader)))


if __name__ == "__main__":
    unittest.main()
