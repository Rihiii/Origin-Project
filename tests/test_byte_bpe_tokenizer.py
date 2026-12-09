"""Tests for lossless UTF-8 byte-level BPE."""
import unittest

from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.tokenizer import EOS_TOKEN


class ByteBPETokenizerTests(unittest.TestCase):
    def test_round_trip_japanese_emoji_and_unseen_characters(self):
        tokenizer = ByteBPETokenizer(["今日はORIGINを学習します。"], vocab_size=280)
        text = "今日は🌸🧪 未知の𠮷文字とé"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertNotIn(0, tokenizer.encode(text))

    def test_repeated_utf8_patterns_are_merged(self):
        text = "日本語の文章。日本語の文章。日本語の文章。"
        tokenizer = ByteBPETokenizer([text], vocab_size=320, min_frequency=2)
        self.assertGreater(len(tokenizer.merge_rules), 0)
        self.assertLess(len(tokenizer.encode(text)), len(text.encode("utf-8")))
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_eos_is_atomic_and_round_trips(self):
        tokenizer = ByteBPETokenizer(["質問と回答"], vocab_size=270)
        tokenizer.add_special_tokens([EOS_TOKEN])
        encoded = tokenizer.encode("質問" + EOS_TOKEN + "回答")
        self.assertEqual(encoded[-(len(tokenizer.encode("回答")) + 1)], tokenizer.eos_token_id)
        self.assertEqual(tokenizer.decode(encoded), "質問" + EOS_TOKEN + "回答")

    def test_serialization_preserves_exact_encoding(self):
        tokenizer = ByteBPETokenizer(["日本語日本語", "ORIGIN ORIGIN"], vocab_size=290)
        tokenizer.add_special_tokens([EOS_TOKEN])
        restored = ByteBPETokenizer.from_dict(tokenizer.to_dict())
        text = "未学習の文字🧠と日本語" + EOS_TOKEN
        self.assertEqual(restored.encode(text), tokenizer.encode(text))
        self.assertEqual(restored.decode(restored.encode(text)), text)
        self.assertEqual(restored.vocabulary, tokenizer.vocabulary)

    def test_invalid_configuration_and_payload_rejected(self):
        with self.assertRaises(ValueError):
            ByteBPETokenizer(["abc"], vocab_size=256)
        with self.assertRaises(ValueError):
            ByteBPETokenizer(["abc"], min_frequency=0)
        payload = ByteBPETokenizer(["abababab"], vocab_size=260).to_dict()
        payload["merges"][0] = [999, 999]
        with self.assertRaises(ValueError):
            ByteBPETokenizer.from_dict(payload)


if __name__ == "__main__":
    unittest.main()
