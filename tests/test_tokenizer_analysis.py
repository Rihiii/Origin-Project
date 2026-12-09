"""Tests for held-out tokenizer efficiency analysis."""
import unittest

from src.origin.tokenizer_analysis import analyze_tokenizer_efficiency


class TokenizerAnalysisTests(unittest.TestCase):
    def test_byte_bpe_round_trips_unseen_japanese_and_emoji(self):
        report = analyze_tokenizer_efficiency(
            ["日本語の学習文。日本語の会話。", "ORIGINを作ります。"],
            ["未知の𠮷文字と🧠のテスト。"],
            vocab_size=280,
        )
        byte_bpe = report["tokenizers"]["byte_bpe"]
        self.assertEqual(byte_bpe["evaluation"]["round_trip_rate"], 1.0)
        self.assertEqual(byte_bpe["evaluation"]["unknown_tokens"], 0)
        self.assertEqual(report["fit_split"], "training_only")

    def test_character_and_unicode_bpe_report_unseen_characters(self):
        report = analyze_tokenizer_efficiency(
            ["abcabc", "日本語日本語"],
            ["未知の文字🧪"],
            vocab_size=270,
        )
        self.assertGreater(
            report["tokenizers"]["character"]["evaluation"]["unknown_tokens"], 0
        )
        self.assertGreater(
            report["tokenizers"]["bpe"]["evaluation"]["unknown_tokens"], 0
        )

    def test_compression_metrics_are_consistent(self):
        report = analyze_tokenizer_efficiency(
            ["abababababab", "abababab"],
            ["abababababab"],
            vocab_size=270,
        )
        metrics = report["tokenizers"]["byte_bpe"]["evaluation"]
        self.assertGreater(metrics["bytes_per_token"], 0)
        self.assertGreaterEqual(metrics["round_trip_rate"], 0)
        self.assertLessEqual(metrics["round_trip_rate"], 1)

    def test_rejects_empty_or_invalid_input(self):
        with self.assertRaises(ValueError):
            analyze_tokenizer_efficiency([], ["test"])
        with self.assertRaises(ValueError):
            analyze_tokenizer_efficiency(["training"], [""], vocab_size=270)
        with self.assertRaises(ValueError):
            analyze_tokenizer_efficiency(["training"], ["test"], vocab_size=256)


if __name__ == "__main__":
    unittest.main()
