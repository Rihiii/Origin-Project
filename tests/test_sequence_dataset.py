"""次文字予測用データセットのテスト。"""

import unittest

from src.origin.sequence_dataset import create_next_character_samples
from src.origin.tokenizer import CharacterTokenizer


class SequenceDatasetTests(unittest.TestCase):
    def test_creates_sliding_context_samples(self) -> None:
        text = "ABCDE"
        tokenizer = CharacterTokenizer([text])
        samples = create_next_character_samples(tokenizer, text, context_size=3)

        self.assertEqual(len(samples), 2)
        self.assertEqual(
            [(tokenizer.decode(context), tokenizer.decode([target]))
             for context, target in samples],
            [("ABC", "D"), ("BCD", "E")],
        )

    def test_rejects_context_size_zero(self) -> None:
        tokenizer = CharacterTokenizer(["hello"])
        with self.assertRaises(ValueError):
            create_next_character_samples(tokenizer, "hello", 0)

    def test_rejects_text_that_is_too_short(self) -> None:
        tokenizer = CharacterTokenizer(["abc"])
        with self.assertRaises(ValueError):
            create_next_character_samples(tokenizer, "abc", 3)


if __name__ == "__main__":
    unittest.main()
