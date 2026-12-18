from __future__ import annotations

import unittest

from src.origin.generation_quality import repeated_phrase_metrics


class RepeatedPhraseMetricsTests(unittest.TestCase):
    def test_detects_phrase_repeated_with_punctuation_between(self):
        result = repeated_phrase_metrics("す：、す：、す：")
        self.assertGreaterEqual(result["max_repeated_phrase_count"], 3)

    def test_normal_sentence_does_not_report_large_repetition(self):
        result = repeated_phrase_metrics("こんにちは。今日は何を話しましょうか？")
        self.assertLess(result["max_repeated_phrase_count"], 4)

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(TypeError):
            repeated_phrase_metrics(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            repeated_phrase_metrics("abc", max_phrase_width=0)


if __name__ == "__main__":
    unittest.main()
