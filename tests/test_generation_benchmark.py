"""Tests for reproducible generation profile benchmarking."""
import copy
import unittest

from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.dialogue_data import EOS_TOKEN
from src.origin.generation_benchmark import benchmark_generation_profiles
from src.origin.transformer_language_model import TransformerLanguageModel


class GenerationBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.dialogues = [{
            "messages": [
                {"role": "user", "content": "日本語で挨拶してください"},
                {"role": "assistant", "content": "こんにちは。"},
            ]
        }]
        corpus = ["### ユーザー:\n日本語で挨拶してください", "### ORIGIN:\nこんにちは。"]
        self.tokenizer = ByteBPETokenizer(corpus, vocab_size=280, min_frequency=2)
        self.tokenizer.add_special_tokens([EOS_TOKEN])
        self.model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=32,
            model_dimension=8, num_heads=2, seed=11,
        )

    def test_compares_profiles_on_same_held_out_prompt(self):
        report = benchmark_generation_profiles(
            self.model, self.tokenizer, self.dialogues,
            profiles=[
                {"name": "greedy", "temperature": 0.0},
                {"name": "sampled", "temperature": 0.8, "top_k": 10,
                 "repetition_penalty": 1.1, "repetition_window": 8},
            ],
            max_new_tokens=5, seed=9,
        )
        self.assertEqual(report["format"], "origin-generation-profile-benchmark")
        self.assertEqual(report["dialogues"], 1)
        self.assertEqual([item["profile"]["name"] for item in report["profiles"]],
                         ["greedy", "sampled"])
        for item in report["profiles"]:
            self.assertEqual(len(item["examples"]), 1)
            self.assertIn("reference_ngram_f1", item["averages"])
            self.assertIn("elapsed_seconds", item["averages"])

    def test_benchmark_does_not_update_model_weights(self):
        before = copy.deepcopy(self.model.embeddings)
        benchmark_generation_profiles(
            self.model, self.tokenizer, self.dialogues,
            profiles=[{"name": "greedy", "temperature": 0.0}],
            max_new_tokens=2,
        )
        self.assertEqual(self.model.embeddings, before)

    def test_rejects_duplicate_profile_names(self):
        with self.assertRaises(ValueError):
            benchmark_generation_profiles(
                self.model, self.tokenizer, self.dialogues,
                profiles=[{"name": "same"}, {"name": "same"}],
                max_new_tokens=2,
            )

    def test_rejects_invalid_profile_settings(self):
        with self.assertRaises(ValueError):
            benchmark_generation_profiles(
                self.model, self.tokenizer, self.dialogues,
                profiles=[{"name": "bad", "repetition_penalty": 0.5}],
            )


if __name__ == "__main__":
    unittest.main()
