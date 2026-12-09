"""Reference-based generation quality metric tests."""
import unittest

from src.origin.generation import compare_generation_to_references


class GenerationComparisonTests(unittest.TestCase):
    def test_exact_reference_has_perfect_ngram_f1(self):
        result = compare_generation_to_references("ORIGIN", ["ORIGIN"])
        self.assertEqual(result["ngram_f1"], {"1": 1.0, "2": 1.0, "3": 1.0})
        self.assertAlmostEqual(result["distinct_n"]["1"], 5 / 6)
        self.assertAlmostEqual(result["repetition_rate_n"]["1"], 1 / 6)

    def test_repetition_reduces_distinct_and_overlap_scores(self):
        result = compare_generation_to_references("AAAA", ["ABCD"])
        self.assertLess(result["ngram_f1"]["1"], 1.0)
        self.assertLess(result["distinct_n"]["1"], 1.0)
        self.assertGreater(result["repetition_rate_n"]["1"], 0.0)

    def test_empty_generated_text_returns_zero_scores(self):
        result = compare_generation_to_references("", ["reference"])
        self.assertEqual(result["ngram_f1"]["1"], 0.0)
        self.assertEqual(result["distinct_n"]["1"], 0.0)

    def test_multiple_references_use_maximum_reference_counts(self):
        result = compare_generation_to_references("ABCD", ["ABXY", "CDZZ"])
        self.assertGreater(result["ngram_f1"]["1"], 0.0)

    def test_invalid_inputs_are_rejected(self):
        for args in ((1, ["abc"]), ("abc", []), ("abc", [""]),
                     ("abc", ["abc"], (1, 1)), ("abc", ["abc"], (0,))):
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                compare_generation_to_references(*args)


if __name__ == "__main__":
    unittest.main()
