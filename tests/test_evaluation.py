"""Tests for held-out ORIGIN dialogue evaluation."""
import copy
import unittest

from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.dialogue_data import EOS_TOKEN
from src.origin.evaluation import evaluate_dialogue_checkpoint
from src.origin.transformer_language_model import TransformerLanguageModel


class DialogueEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.dialogues = [{
            "messages": [
                {"role": "user", "content": "こんにちは"},
                {"role": "assistant", "content": "こんにちは。"},
            ]
        }]
        corpus = [
            "### ユーザー:\nこんにちは",
            "### ORIGIN:\nこんにちは。",
        ]
        self.tokenizer = ByteBPETokenizer(corpus, vocab_size=280, min_frequency=2)
        self.tokenizer.add_special_tokens([EOS_TOKEN])
        self.model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size,
            context_size=24,
            model_dimension=8,
            num_heads=2,
            num_layers=1,
            seed=7,
        )

    def test_reports_held_out_token_and_generation_metrics(self):
        report = evaluate_dialogue_checkpoint(
            self.model, self.tokenizer, self.dialogues,
            max_new_tokens=4, seed=3,
        )
        self.assertEqual(report["scope"], "held_out_dialogues_only")
        self.assertEqual(report["dialogues"], 1)
        self.assertEqual(report["teacher_forced_token_metrics"]["samples"] > 0, True)
        self.assertEqual(len(report["examples"]), 1)
        self.assertIn("meaning", report["generation_diagnostics"]["warning"])

    def test_evaluation_does_not_update_model_weights(self):
        before = copy.deepcopy(self.model.embeddings)
        evaluate_dialogue_checkpoint(
            self.model, self.tokenizer, self.dialogues,
            max_new_tokens=2,
        )
        self.assertEqual(self.model.embeddings, before)

    def test_rejects_invalid_generation_length(self):
        with self.assertRaises(ValueError):
            evaluate_dialogue_checkpoint(
                self.model, self.tokenizer, self.dialogues,
                max_new_tokens=0,
            )


if __name__ == "__main__":
    unittest.main()
