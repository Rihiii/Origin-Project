"""時系列を保つコーパス分割のテスト。"""
import unittest

from src.origin.data_split import split_text_corpus


class DataSplitTests(unittest.TestCase):
    def test_splits_in_original_order_without_overlap(self) -> None:
        train, validation, test = split_text_corpus("0123456789", 0.6, 0.2)
        self.assertEqual((train, validation, test), ("012345", "67", "89"))
        self.assertEqual(train + validation + test, "0123456789")

    def test_rejects_invalid_ratios(self) -> None:
        with self.assertRaises(ValueError):
            split_text_corpus("abcdefghij", 0.8, 0.2)

    def test_rejects_too_short_text(self) -> None:
        with self.assertRaises(ValueError):
            split_text_corpus("ab")


if __name__ == "__main__":
    unittest.main()
