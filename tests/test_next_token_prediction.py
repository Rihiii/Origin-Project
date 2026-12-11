import math
import unittest

from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.next_token_prediction import predict_next_tokens
from src.origin.transformer_language_model import TransformerLanguageModel


class NextTokenPredictionTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ByteBPETokenizer(
            ["こんにちは。今日はPythonの関数を学びます。", "こんにちは。今日はJavaを学びます。"],
            vocab_size=270,
        )
        self.model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size,
            context_size=24,
            model_dimension=4,
            num_heads=2,
            seed=27,
        )

    def test_returns_ranked_checkpoint_token_probabilities_without_retrieval(self):
        result = predict_next_tokens(self.model, self.tokenizer, "こんにちは。", top_k=8)
        self.assertFalse(result["retrieval_used"])
        self.assertEqual(len(result["candidates"]), 8)
        probabilities = [item["probability"] for item in result["candidates"]]
        self.assertEqual(probabilities, sorted(probabilities, reverse=True))
        self.assertTrue(all(math.isfinite(value) and value >= 0 for value in probabilities))
        self.assertIn("not calibrated whole-word probabilities", result["probability_semantics"])

    def test_prefix_is_truncated_to_model_context(self):
        result = predict_next_tokens(self.model, self.tokenizer, "長い文章です。" * 30, top_k=3)
        self.assertEqual(result["context_tokens_used"], self.model.context_size)

    def test_invalid_inputs_and_mismatched_vocab_are_rejected(self):
        with self.assertRaises(ValueError):
            predict_next_tokens(self.model, self.tokenizer, " ")
        with self.assertRaises(ValueError):
            predict_next_tokens(self.model, self.tokenizer, "abc", top_k=0)
        other = TransformerLanguageModel(
            self.tokenizer.vocabulary_size + 1,
            context_size=24, model_dimension=4, num_heads=2,
        )
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            predict_next_tokens(other, self.tokenizer, "abc")


if __name__ == "__main__":
    unittest.main()
