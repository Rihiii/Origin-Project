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
