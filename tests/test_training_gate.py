"""Tests for validation-loss-gated training and rollback."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.origin.tokenizer import CharacterTokenizer
from src.origin.training_gate import (
    train_with_quality_gate,
    train_with_streaming_quality_gate,
)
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

    def test_non_streaming_gate_rejects_non_finite_threshold_before_evaluation(self):
        invalid_thresholds = (float("nan"), float("inf"), float("-inf"), 10 ** 500)
        for threshold in invalid_thresholds:
            with self.subTest(min_improvement=repr(threshold)):
                with patch.object(self.model, "evaluate") as evaluate:
                    with patch.object(self.model, "train") as train:
                        with self.assertRaisesRegex(ValueError, "finite non-negative"):
                            train_with_quality_gate(
                                self.model, self.samples, self.samples,
                                min_improvement=threshold,
                            )
                evaluate.assert_not_called()
                train.assert_not_called()

    def test_streaming_and_non_streaming_gates_share_threshold_contract(self):
        invalid_thresholds = (float("nan"), float("inf"), float("-inf"), 10 ** 500)
        for threshold in invalid_thresholds:
            with self.subTest(min_improvement=repr(threshold)):
                with self.assertRaisesRegex(ValueError, "finite non-negative"):
                    train_with_streaming_quality_gate(
                        self.model,
                        (),
                        lambda: iter(self.samples),
                        min_improvement=threshold,
                    )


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

    def test_streaming_gate_reopens_validation_and_rolls_back_rejected_candidate(self):
        class ReiterableBatches:
            def __iter__(self):
                for index in range(0, len(samples), 2):
                    yield samples[index:index + 2]

        samples = list(self.samples)
        validation_open_count = []

        def validation_factory():
            validation_open_count.append("opened")
            return iter(samples)

        before_parameters = copy.deepcopy(self.model._trainable_parameter_groups())
        before_rng = self.model._rng.getstate()
        before_optimizer = copy.deepcopy(self.model._adam_state)
        metrics = [
            {"loss": 1.0, "accuracy": 0.0, "correct": 0, "samples": len(samples)},
            {"loss": 1.1, "accuracy": 0.0, "correct": 0, "samples": len(samples)},
        ]
        with patch.object(self.model, "train_streaming", return_value=[0.9]) as train:
            with patch.object(self.model, "evaluate", side_effect=metrics):
                result = train_with_streaming_quality_gate(
                    self.model,
                    ReiterableBatches(),
                    validation_factory,
                    epochs=1,
                )
        self.assertFalse(result["accepted"])
        self.assertEqual(validation_open_count, ["opened", "opened"])
        self.assertEqual(train.call_count, 1)
        self.assertEqual(self.model._trainable_parameter_groups(), before_parameters)
        self.assertEqual(self.model._rng.getstate(), before_rng)
        self.assertEqual(self.model._adam_state, before_optimizer)

    def test_streaming_gate_saves_only_accepted_candidate(self):
        samples = list(self.samples)

        class ReiterableBatches:
            def __iter__(self):
                for index in range(0, len(samples), 2):
                    yield samples[index:index + 2]

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "streaming.json"
            values = iter([
                {"loss": 2.0, "accuracy": 0.0, "correct": 0, "samples": len(self.samples)},
                {"loss": 1.0, "accuracy": 0.5, "correct": 1, "samples": len(self.samples)},
            ])
            with patch.object(self.model, "train_streaming", return_value=[1.2]):
                with patch.object(self.model, "evaluate", side_effect=lambda samples: next(values)):
                    result = train_with_streaming_quality_gate(
                        self.model,
                        ReiterableBatches(),
                        lambda: iter(self.samples),
                        epochs=1,
                        checkpoint_path=checkpoint,
                        tokenizer=self.tokenizer,
                    )
            self.assertTrue(result["accepted"])
            self.assertTrue(result["checkpoint_saved"])
            self.assertTrue(checkpoint.is_file())

    def test_streaming_gate_rejects_one_shot_batches_and_invalid_threshold(self):
        with self.assertRaisesRegex(ValueError, "re-iterable"):
            train_with_streaming_quality_gate(
                self.model,
                iter([self.samples]),
                lambda: iter(self.samples),
            )
        with self.assertRaises(ValueError):
            train_with_streaming_quality_gate(
                self.model,
                [self.samples],
                lambda: iter(self.samples),
                min_improvement=float("nan"),
            )

    def test_rejects_invalid_improvement_threshold(self):
        with self.assertRaises(ValueError):
            train_with_quality_gate(
                self.model, self.samples, self.samples, min_improvement=-0.1
            )


if __name__ == "__main__":
    unittest.main()
