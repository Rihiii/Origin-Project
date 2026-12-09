"""Tests for rule-based training document quality filtering."""
import unittest

from src.origin.data_quality import filter_training_documents


class DataQualityTests(unittest.TestCase):
    def test_accepts_varied_text_and_normalizes_whitespace(self):
        result = filter_training_documents(
            ["  ORIGIN learns from examples.  ", "A second useful sentence!"],
            min_characters=8,
        )
        self.assertEqual(result["accepted"], [
            "ORIGIN learns from examples.", "A second useful sentence!"
        ])
        self.assertEqual(result["summary"], {"total": 2, "accepted": 2, "rejected": 0})

    def test_rejects_short_repetitive_and_duplicate_documents(self):
        result = filter_training_documents(
            ["tiny", "AAAAAAAAAAAA", "A useful document.", "a USEFUL document."],
            min_characters=8,
            min_distinct_ratio=0.2,
            max_repetition_rate=0.8,
        )
        self.assertEqual(result["accepted"], ["A useful document."])
        reasons = [row["reasons"] for row in result["rejected"]]
        self.assertIn("too_short", reasons[0])
        self.assertIn("low_character_diversity", reasons[1])
        self.assertIn("duplicate", reasons[2])

    def test_reports_metrics_for_each_rejected_document(self):
        result = filter_training_documents(["BBBBBBBBBBBB"], min_characters=2)
        metrics = result["rejected"][0]["metrics"]
        self.assertEqual(metrics["characters"], 12)
        self.assertEqual(metrics["unique_characters"], 1)
        self.assertEqual(metrics["distinct_ratio"], 1 / 12)
        self.assertAlmostEqual(metrics["repetition_rate"], 11 / 12)

    def test_can_disable_deduplication(self):
        result = filter_training_documents(
            ["Different words here.", "different WORDS here."],
            min_characters=5, deduplicate=False,
        )
        self.assertEqual(len(result["accepted"]), 2)

    def test_empty_input_is_reported(self):
        result = filter_training_documents([])
        self.assertEqual(result["summary"], {"total": 0, "accepted": 0, "rejected": 0})

    def test_invalid_configuration_and_non_string_input_are_rejected(self):
        for kwargs in ({"min_characters": 0}, {"min_distinct_ratio": -0.1},
                       {"max_repetition_rate": 1.1}, {"deduplicate": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises((TypeError, ValueError)):
                filter_training_documents(["valid document"], **kwargs)
        with self.assertRaises(TypeError):
            filter_training_documents(["valid", 42])


if __name__ == "__main__":
    unittest.main()
