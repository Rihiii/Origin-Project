"""Tests for prepared corpus loading and the real-corpus ORIGIN trainer."""
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from examples import train_origin

from examples.train_origin import (
    build_training_data, build_training_data_from_splits,
    build_training_data_from_prepared_files, load_corpus,
)
from src.origin.corpus_ingestion import ingest_corpus
from src.origin.prepared_corpus import (
    audit_prepared_corpus_splits, iter_cleaned_unique_documents,
    iter_jsonl_documents, load_prepared_corpus_splits, read_jsonl_documents,
)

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
        documents = [f"Document number {index} contains distinct information for ORIGIN training." for index in range(10)]
        tokenizer, loader, validation, test, counts = build_training_data(
            documents, seed=7, vocab_size=270, context_size=4, batch_size=2
        )
        self.assertEqual(tokenizer.to_dict()["type"], "byte_bpe")
        self.assertEqual(sum(counts.values()), len(documents))
        self.assertTrue(validation)
        self.assertTrue(test)
        self.assertTrue(next(iter(loader)))

    def test_prepared_jsonl_splits_are_loaded_without_resplitting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = {
                "train": ["train-only Japanese corpus document number one.", "train-only Japanese corpus document number two."],
                "validation": ["validation-only Japanese corpus document."],
                "test": ["test-only Japanese corpus document."],
            }
            for split, documents in expected.items():
                (root / f"{split}.jsonl").write_text(
                    "".join(json.dumps({"text": item, "source": split}, ensure_ascii=False) + "\n" for item in documents),
                    encoding="utf-8",
                )
            splits, audit = load_prepared_corpus_splits(root)
            self.assertTrue(audit["ready_for_training_review"])
            self.assertEqual(splits, expected)
            tokenizer, loader, validation, test, counts = build_training_data_from_splits(
                splits, seed=3, vocab_size=270, context_size=4, batch_size=2
            )
            self.assertEqual(counts["train_documents"], 2)
            self.assertEqual(counts["validation_documents"], 1)
            self.assertEqual(counts["test_documents"], 1)
            self.assertTrue(next(iter(loader)))
            self.assertTrue(validation)
            self.assertTrue(test)
            self.assertEqual(tokenizer.to_dict()["type"], "byte_bpe")

    def test_prepared_jsonl_iterators_match_compatibility_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            rows = [
                {"text": "First unique training document for ORIGIN."},
                {"text": "Second unique training document for ORIGIN."},
            ]
            path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            self.assertEqual(
                list(iter_jsonl_documents(path)),
                read_jsonl_documents(path),
            )

    def test_prepared_training_builder_uses_reopenable_streams(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split_texts = {
                "train": [
                    "Train document alpha contains distinct content for model fitting.",
                    "Train document beta contains another distinct learning passage.",
                ],
                "validation": [
                    "Validation-only passage with content unseen in training corpus.",
                ],
                "test": [
                    "Held-out testing passage remains separate from all training texts.",
                ],
            }
            for split, documents in split_texts.items():
                (root / f"{split}.jsonl").write_text(
                    "".join(
                        json.dumps({"text": text, "source": split}, ensure_ascii=False) + "\n"
                        for text in documents
                    ),
                    encoding="utf-8",
                )

            audit = audit_prepared_corpus_splits(root)
            paths = {
                name: root / f"{name}.jsonl"
                for name in ("train", "validation", "test")
            }
            tokenizer, loader, validation_factory, test_factory, counts = (
                build_training_data_from_prepared_files(
                    paths,
                    seed=41,
                    vocab_size=270,
                    context_size=4,
                    batch_size=2,
                    audit=audit,
                )
            )
            self.assertEqual(tokenizer.to_dict()["type"], "byte_bpe")
            self.assertIsNone(loader.documents)
            self.assertEqual(counts, {
                "train_documents": 2,
                "validation_documents": 1,
                "test_documents": 1,
            })
            self.assertTrue(list(loader))
            self.assertTrue(list(loader))
            self.assertTrue(list(validation_factory()))
            self.assertTrue(list(test_factory()))

    def test_prepared_iterator_rejects_replacement_and_nul_characters(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.jsonl"
            for invalid_text in ("replacement\ufffdcharacter", "nul\x00character"):
                path.write_text(
                    json.dumps({"text": invalid_text}, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                with self.subTest(invalid_text=repr(invalid_text)):
                    with self.assertRaisesRegex(ValueError, "invalid replacement/NUL"):
                        list(iter_jsonl_documents(path))

    def test_prepared_cleaning_normalizes_real_line_endings_and_preserves_tabs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "normalization.jsonl"
            path.write_text(
                json.dumps({"text": "First line\r\nSecond line\twith tab"}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(
                list(iter_cleaned_unique_documents(path)),
                ["First line\nSecond line\twith tab"],
            )

    def test_prepared_streaming_deduplicates_within_split(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text(
                json.dumps({"text": "  A unique prepared training passage.  "}) + "\n"
                + json.dumps({"text": "a UNIQUE prepared training passage."}) + "\n"
                + json.dumps({"text": "A second unique prepared passage."}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(
                list(iter_cleaned_unique_documents(path)),
                ["A unique prepared training passage.", "A second unique prepared passage."],
            )

    def test_prepared_training_refuses_split_mutation_before_checkpoint_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sources"
            source.mkdir()
            for index in range(3):
                (source / f"{index}.txt").write_text(
                    f"ORIGIN training document {index} contains enough distinct text for validation.\n",
                    encoding="utf-8",
                )
            split_dir = root / "prepared"
            ingest_corpus([source], split_dir, min_characters=1, seed=47)
            checkpoint = root / "checkpoint.json"
            arguments = Namespace(
                data_mode="prepared",
                split_dir=str(split_dir),
                corpus_dir=str(root / "unused-raw-corpus"),
                checkpoint=str(checkpoint),
                report=str(root / "training-report.json"),
                epochs=1,
                vocab_size=270,
                context_size=4,
                model_dimension=4,
                layers=1,
                batch_size=2,
                learning_rate=0.001,
                seed=47,
            )

            def mutate_test_split(model, batches, **kwargs):
                with (split_dir / "test.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps({"text": "A changed held out test record."}) + "\n"
                    )
                return [0.5]

            with patch.object(train_origin, "parse_args", return_value=arguments):
                with patch.object(
                    train_origin.TransformerLanguageModel,
                    "train_streaming",
                    autospec=True,
                    side_effect=mutate_test_split,
                ):
                    with self.assertRaisesRegex(ValueError, "artifact verification failed"):
                        train_origin.main()

            self.assertFalse(checkpoint.exists())

    def test_prepared_split_audit_rejects_cross_split_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            duplicate = "the exact same sufficiently long corpus document"
            for split in ("train", "validation", "test"):
                text = duplicate if split != "test" else "a different held out document for testing"
                (root / f"{split}.jsonl").write_text(json.dumps({"text": text}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cross_split_exact_duplicates"):
                load_prepared_corpus_splits(root)

    def test_jsonl_reader_reports_malformed_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text('{"text":"valid enough"}\n42\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2"):
                read_jsonl_documents(path)

    def test_builder_requires_nonempty_validation_and_test(self):
        with self.assertRaisesRegex(ValueError, "all contain documents"):
            build_training_data_from_splits(
                {"train": ["a sufficiently long training document"], "validation": [], "test": ["held out test document"]},
                seed=1, vocab_size=270, context_size=4, batch_size=2,
            )

if __name__ == "__main__":
    unittest.main()
