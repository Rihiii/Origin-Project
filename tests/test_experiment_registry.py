"""Tests for ORIGIN experiment audit and checkpoint management."""
import json
import tempfile
import unittest
from pathlib import Path

from src.origin.experiment_registry import (
    compare_checkpoints,
    fingerprint_documents,
    list_checkpoints,
    load_training_runs,
    record_training_run,
    restore_checkpoint,
)
from src.origin.tokenizer import CharacterTokenizer
from src.origin.transformer_language_model import TransformerLanguageModel


class ExperimentRegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.text = "ABABACABABACABABAC"
        self.tokenizer = CharacterTokenizer([self.text])
        ids = self.tokenizer.encode(self.text)
        self.samples = [(ids[i - 3:i], ids[i]) for i in range(3, len(ids))]

    def tearDown(self):
        self.temp.cleanup()

    def _save_model(self, path, seed):
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3,
            model_dimension=4, num_heads=2, seed=seed,
        )
        model.save_checkpoint(path, self.tokenizer)
        return model

    def test_fingerprints_are_stable_and_do_not_expose_text(self):
        first = fingerprint_documents(["秘密の文章", "ORIGIN"])
        self.assertEqual(first, fingerprint_documents(["秘密の文章", "ORIGIN"]))
        self.assertNotIn("秘密", str(first))
        self.assertEqual(len(first[0]), 64)

    def test_audit_log_appends_accepted_and_rejected_runs(self):
        path = self.root / "logs" / "runs.jsonl"
        record_training_run(
            path, {"accepted": True, "baseline_validation_loss": 2.0,
                   "candidate_validation_loss": 1.5, "improvement": 0.5,
                   "checkpoint_saved": True},
            metadata={"experiment": "first"}, documents=["private training text"],
        )
        record_training_run(path, {"accepted": False}, metadata={"experiment": "second"})
        rows = load_training_runs(path)
        self.assertEqual([row["accepted"] for row in rows], [True, False])
        self.assertEqual(rows[0]["metadata"]["experiment"], "first")
        self.assertEqual(len(rows[0]["document_fingerprints"]), 1)
        self.assertNotIn("private training text", path.read_text(encoding="utf-8"))

    def test_load_missing_audit_log_returns_empty(self):
        self.assertEqual(load_training_runs(self.root / "missing.jsonl"), [])

    def test_invalid_audit_log_is_rejected(self):
        path = self.root / "bad.jsonl"
        path.write_text('{"accepted": true}\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            load_training_runs(path)

    def test_checkpoint_catalog_lists_valid_checkpoints_only(self):
        folder = self.root / "checkpoints"
        folder.mkdir()
        self._save_model(folder / "one.json", 1)
        self._save_model(folder / "two.json", 2)
        (folder / "not-a-checkpoint.json").write_text("{}", encoding="utf-8")
        items = list_checkpoints(folder)
        self.assertEqual({item["name"] for item in items}, {"one.json", "two.json"})
        self.assertEqual(items[0]["context_size"], 3)

    def test_compare_checkpoints_uses_same_evaluation_samples(self):
        first = self.root / "first.json"
        second = self.root / "second.json"
        self._save_model(first, 1)
        self._save_model(second, 2)
        results = compare_checkpoints([first, second], self.samples)
        self.assertEqual(len(results), 2)
        self.assertLessEqual(results[0]["loss"], results[1]["loss"])
        self.assertEqual(results[0]["samples"], len(self.samples))

    def test_restore_checkpoint_validates_and_copies(self):
        source = self.root / "source.json"
        destination = self.root / "recovery" / "restored.json"
        self._save_model(source, 9)
        result = restore_checkpoint(source, destination)
        self.assertTrue(result.exists())
        restored, tokenizer = TransformerLanguageModel.load_checkpoint(result)
        self.assertEqual(tokenizer.vocabulary, self.tokenizer.vocabulary)
        self.assertAlmostEqual(
            restored.evaluate_loss(self.samples),
            TransformerLanguageModel.load_checkpoint(source)[0].evaluate_loss(self.samples),
        )

    def test_restore_rejects_same_path_and_invalid_file(self):
        source = self.root / "source.json"
        self._save_model(source, 9)
        with self.assertRaises(ValueError):
            restore_checkpoint(source, source)
        bad = self.root / "bad.json"
        bad.write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            restore_checkpoint(bad, self.root / "out.json")


if __name__ == "__main__":
    unittest.main()
