"""Tests for ORIGIN self-diagnosis and targeted training."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.origin.self_improvement import (
    analyze_model_weaknesses,
    build_targeted_training_samples,
    run_self_improvement_cycle,
)
from src.origin.tokenizer import CharacterTokenizer
from src.origin.transformer_language_model import TransformerLanguageModel


class SelfImprovementTests(unittest.TestCase):
    def setUp(self):
        self.text = "ABABACABABACABABAC"
        self.tokenizer = CharacterTokenizer([self.text])
        ids = self.tokenizer.encode(self.text)
        self.samples = [(ids[i - 3:i], ids[i]) for i in range(3, len(ids))]
        self.model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3,
            model_dimension=4, num_heads=2, seed=22,
        )

    def test_diagnosis_reports_per_token_accuracy_and_recommendations(self):
        result = analyze_model_weaknesses(self.model, self.samples, self.tokenizer)
        self.assertEqual(result["samples"], len(self.samples))
        self.assertGreater(result["tokens_analyzed"], 0)
        self.assertTrue(result["weak_tokens"])
        self.assertIn("token", result["weak_tokens"][0])
        self.assertIn("recommendations", result)

    def test_diagnosis_respects_minimum_sample_count_and_top_k(self):
        result = analyze_model_weaknesses(
            self.model, self.samples, min_samples=3, top_k=1
        )
        self.assertLessEqual(len(result["weak_tokens"]), 1)
        self.assertTrue(all(item["count"] >= 3 for item in result["weak_tokens"]))

    def test_targeted_builder_only_duplicates_weak_targets(self):
        analysis = {"weak_tokens": [{"token_id": self.samples[0][1]}]}
        result = build_targeted_training_samples(
            self.samples, analysis, max_repeats=3, max_extra_samples=2
        )
        self.assertEqual(len(result), len(self.samples) + 2)
        self.assertEqual(result[:len(self.samples)], [
            (list(context), target) for context, target in self.samples
        ])
        self.assertTrue(all(row[1] == self.samples[0][1] for row in result[-2:]))

    def test_no_weak_tokens_keeps_original_training_set(self):
        result = build_targeted_training_samples(
            self.samples, {"weak_tokens": []}, max_repeats=4
        )
        self.assertEqual(len(result), len(self.samples))

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            analyze_model_weaknesses(self.model, [])
        with self.assertRaises(ValueError):
            analyze_model_weaknesses(self.model, self.samples, min_samples=0)
        with self.assertRaises(ValueError):
            build_targeted_training_samples(self.samples, {"weak_tokens": []}, max_repeats=0)
        with self.assertRaises(ValueError):
            build_targeted_training_samples(self.samples, {}, max_repeats=2)

    def test_cycle_uses_quality_gate_and_records_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "runs.jsonl"
            with patch("src.origin.self_improvement.train_with_quality_gate") as gate:
                gate.return_value = {
                    "accepted": True,
                    "baseline_validation_loss": 2.0,
                    "candidate_validation_loss": 1.0,
                    "improvement": 1.0,
                    "training_losses": [1.2],
                    "checkpoint_saved": False,
                }
                result = run_self_improvement_cycle(
                    self.model, self.samples, self.samples,
                    tokenizer=self.tokenizer, audit_log_path=log,
                )
            self.assertTrue(result["improvement_accepted"])
            self.assertEqual(result["final_validation"]["samples"], len(self.samples))
            args, kwargs = gate.call_args
            self.assertGreaterEqual(len(args[1]), len(self.samples))
            self.assertEqual(kwargs["audit_log_path"], log)

    def test_rejected_cycle_reports_restored_model_validation(self):
        with patch("src.origin.self_improvement.train_with_quality_gate") as gate:
            gate.return_value = {
                "accepted": False,
                "baseline_validation_loss": 2.0,
                "candidate_validation_loss": 2.2,
                "improvement": -0.2,
                "training_losses": [1.4],
                "checkpoint_saved": False,
            }
            result = run_self_improvement_cycle(
                self.model, self.samples, self.samples,
            )
        self.assertFalse(result["improvement_accepted"])
        self.assertAlmostEqual(
            result["final_validation"]["loss"],
            result["quality_gate"]["baseline_validation_loss"],
        )


if __name__ == "__main__":
    unittest.main()
