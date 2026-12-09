"""Tokenizer-aware text generation tests."""
import unittest

from src.origin import BPETokenizer, CharacterTokenizer, TransformerLanguageModel
from src.origin.generation import evaluate_generation, generate_text


class TextGenerationTests(unittest.TestCase):
    def _model(self, tokenizer, context_size=3):
        return TransformerLanguageModel(
            tokenizer.vocabulary_size, context_size=context_size,
            model_dimension=4, num_heads=2, seed=17,
        )

    def test_generate_text_works_with_bpe_and_preserves_prompt(self):
        tokenizer = BPETokenizer(["ORIGINは学習します。ORIGINは予測します。"], vocab_size=32)
        model = self._model(tokenizer)
        result = generate_text(model, tokenizer, "ORIGIN", max_new_tokens=5, seed=4)
        self.assertTrue(result.startswith("ORIGIN"))
        self.assertGreaterEqual(len(tokenizer.encode(result)), len(tokenizer.encode("ORIGIN")))

    def test_generate_text_works_with_character_tokenizer(self):
        tokenizer = CharacterTokenizer(["ABCABC"])
        model = self._model(tokenizer)
        result = generate_text(model, tokenizer, "AB", max_new_tokens=4, temperature=0, top_k=1)
        self.assertTrue(result.startswith("AB"))
        self.assertEqual(len(result), 6)

    def test_byte_bpe_generation_always_returns_valid_utf8(self):
        from src.origin.byte_bpe_tokenizer import ByteBPETokenizer

        tokenizer = ByteBPETokenizer(["今日はORIGINです。今日は学習です。"], vocab_size=280)
        model = self._model(tokenizer, context_size=8)
        result = generate_text(
            model, tokenizer, "日本語", max_new_tokens=25,
            temperature=0.9, seed=29,
        )
        self.assertNotIn(chr(0xFFFD), result)
        self.assertEqual(tokenizer.decode(tokenizer.encode(result)), result)

    def test_generation_is_reproducible_with_seed(self):
        tokenizer = CharacterTokenizer(["ABCDABCD"])
        model = self._model(tokenizer)
        first = generate_text(model, tokenizer, "AB", 8, 0.9, 3, seed=99)
        second = generate_text(model, tokenizer, "AB", 8, 0.9, 3, seed=99)
        self.assertEqual(first, second)

    def test_generation_accepts_short_and_long_prompts(self):
        tokenizer = CharacterTokenizer(["ABCDE"])
        model = self._model(tokenizer, context_size=3)
        self.assertTrue(generate_text(model, tokenizer, "A", 1).startswith("A"))
        self.assertTrue(generate_text(model, tokenizer, "ABCDE", 1).startswith("ABCDE"))

    def test_invalid_generation_arguments_are_rejected(self):
        tokenizer = CharacterTokenizer(["ABCD"])
        model = self._model(tokenizer)
        for kwargs in ({"temperature": -1}, {"temperature": float("nan")},
                       {"top_k": 0}, {"top_k": tokenizer.vocabulary_size + 1},
                       {"max_new_tokens": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                generate_text(model, tokenizer, "AB", **kwargs)
        with self.assertRaises(ValueError):
            generate_text(model, tokenizer, "", 2)
        other = CharacterTokenizer(["XYZ"])
        with self.assertRaises(ValueError):
            generate_text(model, other, "XY")

    def test_generation_diagnostics_report_repetition_without_claiming_quality(self):
        metrics = evaluate_generation("ABAB")
        self.assertEqual(metrics["characters"], 4)
        self.assertEqual(metrics["unique_characters"], 2)
        self.assertAlmostEqual(metrics["distinct_1"], 0.5)
        self.assertAlmostEqual(metrics["repetition_rate"], 0.5)
        self.assertEqual(metrics["distinct_2"], 2 / 3)
        self.assertEqual(metrics["repeated_2gram_count"], 1)
        self.assertEqual(metrics["longest_repeated_character_run"], 1)
        corrupted = evaluate_generation("日本語\uFFFD日本語")
        self.assertEqual(corrupted["replacement_characters"], 1)
        self.assertGreater(corrupted["replacement_rate"], 0.0)
        empty = evaluate_generation("")
        self.assertEqual(empty["distinct_1"], 0.0)
        self.assertEqual(empty["distinct_2"], 0.0)
        self.assertEqual(empty["distinct_3"], 0.0)
        self.assertEqual(empty["longest_repeated_character_run"], 0)


if __name__ == "__main__":
    unittest.main()
