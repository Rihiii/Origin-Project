"""Tests for bounded next-token pretraining sample generation."""
import unittest

from src.origin.torch_language_modeling import iter_next_token_samples


class TinyTokenizer:
    eos_token_id = 9

    def encode(self, text):
        return [ord(character) % 8 + 1 for character in text]


class TorchLanguageModelingTests(unittest.TestCase):
    def test_samples_are_padded_bounded_and_do_not_cross_documents(self):
        samples = list(iter_next_token_samples(
            TinyTokenizer(), ["abcde", "xy"], 4, stride=2,
        ))
        self.assertEqual(len(samples), 4)
        self.assertTrue(all(len(context) == 4 for context, _ in samples))
        self.assertTrue(all(isinstance(target, int) for _, target in samples))
        self.assertIn(9, [target for _, target in samples])

    def test_rejects_invalid_tokenizer_or_empty_corpus(self):
        with self.assertRaisesRegex(ValueError, "EOS"):
            list(iter_next_token_samples(object(), ["text"], 8))
        with self.assertRaisesRegex(ValueError, "at least one"):
            list(iter_next_token_samples(TinyTokenizer(), [], 8))

    def test_rejects_invalid_stride(self):
        with self.assertRaisesRegex(ValueError, "stride"):
            list(iter_next_token_samples(TinyTokenizer(), ["text"], 8, stride=0))


if __name__ == "__main__":
    unittest.main()
