"""Tests for validation-loss-gated training and rollback."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.origin.tokenizer import CharacterTokenizer
from src.origin.training_gate import train_with_quality_gate
from src.origin.experiment_registry import load_training_runs
from src.origin.transformer_language_model import TransformerLanguageModel


class TrainingGateTests(unittest.TestCase):
    def setUp(self):
        self.text = "ABABACABABACABABAC"
        self.tokenizer = CharacterTokenizer([self.text])
        ids = self.tokenizer.encode(self.text)
        self.samples = [(ids[i - 3:i], ids[i]) for i in range(3, len(ids))]
        self.model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3,
            model_dimension=4, num_heads=2, learning_rate=0.02, seed=71,
        )

    def test_accepts_improved_candidate_and_saves_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "accepted.json"
            result = train_with_quality_gate(
                self.model, self.samples, self.samples,
                epochs=30, learning_rate=0.02, batch_size=2,
                optimizer="adam", checkpoint_path=path, tokenizer=self.tokenizer,
            )
            self.assertTrue(result["accepted"])
            self.assertTrue(result["checkpoint_saved"])
            self.assertTrue(path.exists())
            restored, _ = TransformerLanguageModel.load_checkpoint(path)
            self.assertAlmostEqual(
                restored.evaluate_loss(self.samples),
                result["candidate_validation_loss"], places=12,
            )

    def test_rejects_non_improving_candidate_and_restores_full_state(self):
        before_parameters = copy.deepcopy(self.model._trainable_parameter_groups())
        before_rng = self.model._rng.getstate()
        before_optimizer = copy.deepcopy(self.model._adam_state)
        with patch.object(self.model, "train", return_value=[1.0]):
            result = train_with_quality_gate(
                self.model, self.samples, self.samples, epochs=1
            )
        self.assertFalse(result["accepted"])
        self.assertFalse(result["checkpoint_saved"])
        self.assertEqual(self.model._trainable_parameter_groups(), before_parameters)
        self.assertEqual(self.model._rng.getstate(), before_rng)
        self.assertEqual(self.model._adam_state, before_optimizer)

    def test_checkpoint_failure_rolls_back_model(self):
        before_parameters = copy.deepcopy(self.model._trainable_parameter_groups())
        before_rng = self.model._rng.getstate()
        with patch.object(self.model, "train", return_value=[1.0]), \
             patch.object(self.model, "evaluate", side_effect=[
                 {"loss": 2.0, "accuracy": 0.0, "correct": 0, "samples": len(self.samples)},
                 {"loss": 1.0, "accuracy": 0.0, "correct": 0, "samples": len(self.samples)},
             ]), \
             patch.object(self.model, "save_checkpoint", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                train_with_quality_gate(
                    self.model, self.samples, self.samples,
                    checkpoint_path="unused.json", tokenizer=self.tokenizer,
                )
        self.assertEqual(self.model._trainable_parameter_groups(), before_parameters)
        self.assertEqual(self.model._rng.getstate(), before_rng)

    def test_rejects_empty_data_and_missing_tokenizer(self):
        with self.assertRaises(ValueError):
            train_with_quality_gate(self.model, [], self.samples)
        with self.assertRaises(ValueError):
            train_with_quality_gate(self.model, self.samples, [])
        with self.assertRaises(ValueError):
            train_with_quality_gate(
                self.model, self.samples, self.samples, checkpoint_path="x.json"
            )

    def test_audit_log_records_training_decision(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "runs.jsonl"
            with patch.object(self.model, "train", return_value=[1.0]), \
                 patch.object(self.model, "evaluate", side_effect=[
                     {"loss": 2.0, "accuracy": 0.0, "correct": 0, "samples": len(self.samples)},
                     {"loss": 1.0, "accuracy": 0.0, "correct": 0, "samples": len(self.samples)},
                 ]):
                result = train_with_quality_gate(
                    self.model, self.samples, self.samples,
                    audit_log_path=log_path,
                    audit_metadata={"tag": "integration"},
                    training_documents=["training corpus sample"],
                )
            self.assertTrue(result["accepted"])
            rows = load_training_runs(log_path)
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0]["accepted"])
            self.assertEqual(rows[0]["metadata"]["tag"], "integration")
            self.assertEqual(len(rows[0]["document_fingerprints"]), 1)

    def test_rejects_non_finite_validation_loss_and_restores_state(self):
        before_parameters = copy.deepcopy(self.model._trainable_parameter_groups())
        before_rng = self.model._rng.getstate()
        before_optimizer = copy.deepcopy(self.model._adam_state)
        before_history = copy.deepcopy(self.model.training_history)
        with patch.object(self.model, "evaluate", return_value={"loss": float("nan")}):
            with self.assertRaisesRegex(ValueError, "finite"):
                train_with_quality_gate(self.model, self.samples, self.samples)
        self.assertEqual(self.model._trainable_parameter_groups(), before_parameters)
        self.assertEqual(self.model._rng.getstate(), before_rng)
        self.assertEqual(self.model._adam_state, before_optimizer)
        self.assertEqual(self.model.training_history, before_history)

    def test_audit_failure_restores_model_and_existing_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.json"
            audit = root / "runs.jsonl"
            checkpoint.write_bytes(b"previous-checkpoint")
            audit.write_bytes(b"previous-audit\n")
            before_parameters = copy.deepcopy(self.model._trainable_parameter_groups())

            def fail_after_partial_audit_write(path, *args, **kwargs):
                with Path(path).open("ab") as handle:
                    handle.write(b'{"partial":')
                raise OSError("audit disk full")

            with patch.object(self.model, "train", return_value=[1.0]), \
                 patch.object(self.model, "evaluate", side_effect=[
                     {"loss": 2.0}, {"loss": 1.0}
                 ]), \
                 patch("src.origin.experiment_registry.record_training_run",
                       side_effect=fail_after_partial_audit_write), \
                 patch.object(self.model, "save_checkpoint", side_effect=lambda path, tokenizer: Path(path).write_bytes(b"new-checkpoint")):
                with self.assertRaisesRegex(OSError, "audit disk full"):
                    train_with_quality_gate(
                        self.model, self.samples, self.samples,
                        checkpoint_path=checkpoint, tokenizer=self.tokenizer,
                        audit_log_path=audit,
                    )
            self.assertEqual(checkpoint.read_bytes(), b"previous-checkpoint")
            self.assertEqual(audit.read_bytes(), b"previous-audit\n")
            self.assertEqual(self.model._trainable_parameter_groups(), before_parameters)

    def test_audit_failure_removes_new_checkpoint_and_new_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "new-model.json"
            audit = root / "new-runs.jsonl"
            with patch.object(self.model, "train", return_value=[1.0]), \
                 patch.object(self.model, "evaluate", side_effect=[
                     {"loss": 2.0}, {"loss": 1.0}
                 ]), \
                 patch("src.origin.experiment_registry.record_training_run",
                       side_effect=OSError("audit failure")), \
                 patch.object(self.model, "save_checkpoint", side_effect=lambda path, tokenizer: Path(path).write_bytes(b"new-checkpoint")):
                with self.assertRaisesRegex(OSError, "audit failure"):
                    train_with_quality_gate(
                        self.model, self.samples, self.samples,
                        checkpoint_path=checkpoint, tokenizer=self.tokenizer,
                        audit_log_path=audit,
                    )
            self.assertFalse(checkpoint.exists())
            self.assertFalse(audit.exists())

    def test_rejects_non_finite_training_loss(self):
        with patch.object(self.model, "train", return_value=[float("inf")]):
            with self.assertRaisesRegex(ValueError, "training losses"):
                train_with_quality_gate(self.model, self.samples, self.samples)

    def test_rejects_invalid_improvement_threshold(self):
        for value in (-0.1, float("nan"), float("inf"), float("-inf"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                train_with_quality_gate(
                    self.model, self.samples, self.samples, min_improvement=value
                )


if __name__ == "__main__":
    unittest.main()
