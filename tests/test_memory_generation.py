"""Tests for retrieval-conditioned ORIGIN generation."""
import tempfile
import unittest
from pathlib import Path

from src.origin import (
    CharacterTokenizer, MemoryStore, TransformerLanguageModel,
    generate_memory_augmented_response, compare_memory_augmented_generation,
)


class MemoryGenerationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self.temp.name) / "memory.json")
        self.store.add("ORIGINはWindowsで開発する", category="project",
                       tags=["Windows", "ORIGIN"], importance=5)
        self.store.add("モデルはPython標準ライブラリで実装する",
                       category="project", tags=["Python"], importance=4)
        self.tokenizer = CharacterTokenizer([
            "ORIGINはWindowsで開発するモデルはPython標準ライブラリで実装する質問回答",
        ])
        self.model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=8,
            model_dimension=4, num_heads=2, seed=12,
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_retrieves_memory_and_generates_with_bounded_context(self):
        result = generate_memory_augmented_response(
            self.model, self.tokenizer, self.store, "ORIGIN Windows",
            max_new_tokens=3, temperature=0, seed=2,
        )
        self.assertTrue(result["answer"] is not None)
        self.assertTrue(result["retrieved_memories"])
        self.assertLessEqual(result["context_token_count"], self.model.context_size)
        self.assertEqual(
            result["context_token_count"],
            result["memory_tokens_used"] + result["query_tokens_used"],
        )

    def test_query_is_retained_at_context_end(self):
        result = generate_memory_augmented_response(
            self.model, self.tokenizer, self.store, "ORIGIN Windows",
            max_new_tokens=1, temperature=0, seed=2, max_query_tokens=3,
        )
        self.assertEqual(result["query_tokens_used"], 3)
        self.assertLessEqual(result["memory_tokens_used"], 5)

    def test_zero_memory_matches_no_retrieval(self):
        result = generate_memory_augmented_response(
            self.model, self.tokenizer, self.store, "質問",
            memory_limit=0, max_new_tokens=2, temperature=0, seed=9,
        )
        self.assertEqual(result["retrieved_memories"], [])
        self.assertEqual(result["memory_tokens_used"], 0)

    def test_comparison_returns_both_conditions(self):
        result = compare_memory_augmented_generation(
            self.model, self.tokenizer, self.store, "ORIGIN Windows",
            max_new_tokens=2, temperature=0, seed=3,
            reference_texts=["回答"],
        )
        self.assertIn("answer", result["with_memory"])
        self.assertIn("answer", result["without_memory"])
        self.assertIn("reference_comparison", result)

    def test_byte_bpe_generation_uses_utf8_constraints_and_eos(self):
        from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
        from src.origin.dialogue_data import EOS_TOKEN

        tokenizer = ByteBPETokenizer(
            ["長期記憶を使った回答を生成する。日本語の文章です。"],
            vocab_size=280,
        )
        tokenizer.add_special_tokens([EOS_TOKEN])
        model = TransformerLanguageModel(
            tokenizer.vocabulary_size, context_size=16,
            model_dimension=4, num_heads=2, seed=20,
        )
        observed = {}

        def fake_generate(context, **kwargs):
            observed.update(kwargs)
            return [tokenizer.eos_token_id]

        model.generate = fake_generate
        result = generate_memory_augmented_response(
            model, tokenizer, self.store, "ORIGINの開発環境",
            max_new_tokens=4, temperature=0, seed=7,
            repetition_penalty=1.15, repetition_window=6,
        )
        self.assertEqual(result["answer"], "")
        self.assertEqual(observed["eos_token_id"], tokenizer.eos_token_id)
        self.assertIsNotNone(observed["utf8_token_bytes"])
        self.assertTrue(observed["utf8_final"])
        self.assertEqual(observed["repetition_penalty"], 1.15)
        self.assertEqual(observed["repetition_window"], 6)

    def test_memory_generation_rejects_non_finite_and_invalid_sampling_settings(self):
        for kwargs in (
            {"temperature": float("nan")},
            {"temperature": float("inf")},
            {"repetition_penalty": float("nan")},
            {"repetition_penalty": 0.9},
            {"repetition_window": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                generate_memory_augmented_response(
                    self.model, self.tokenizer, self.store, "質問",
                    max_new_tokens=1, **kwargs,
                )

    def test_memory_generation_rejects_unrepresentable_numeric_and_seed_values(self):
        for kwargs in (
            {"temperature": 10 ** 500},
            {"repetition_penalty": 10 ** 500},
            {"seed": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                generate_memory_augmented_response(
                    self.model, self.tokenizer, self.store, "質問",
                    max_new_tokens=1, **kwargs,
                )

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            generate_memory_augmented_response(
                self.model, self.tokenizer, self.store, "   "
            )
        with self.assertRaises(ValueError):
            generate_memory_augmented_response(
                self.model, self.tokenizer, self.store, "質問", memory_limit=-1
            )


if __name__ == "__main__":
    unittest.main()
