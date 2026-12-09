"""文字トークナイザーのテスト。"""

import unittest

from src.origin.tokenizer import CharacterTokenizer


class CharacterTokenizerTests(unittest.TestCase):
    def test_encode_and_decode_round_trip(self) -> None:
        tokenizer = CharacterTokenizer(["こんにちは、ORIGIN"])
        text = "こんにちは"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_unknown_character_uses_unknown_id(self) -> None:
        tokenizer = CharacterTokenizer(["abc"])
        self.assertEqual(tokenizer.encode("a?c")[1], 0)
        self.assertEqual(tokenizer.decode([0]), "�")

    def test_vocabulary_is_deterministic(self) -> None:
        first = CharacterTokenizer(["ba", "ac"])
        second = CharacterTokenizer(["ac", "ba"])
        self.assertEqual(first.vocabulary, second.vocabulary)

    def test_rejects_empty_corpus(self) -> None:
        with self.assertRaises(ValueError):
            CharacterTokenizer(["", ""])

    def test_rejects_non_string_corpus_item(self) -> None:
        with self.assertRaises(TypeError):
            CharacterTokenizer(["abc", 123])  # type: ignore[list-item]

    def test_rejects_invalid_token_id(self) -> None:
        tokenizer = CharacterTokenizer(["abc"])
        with self.assertRaises(ValueError):
            tokenizer.decode([999])


if __name__ == "__main__":
    unittest.main()
