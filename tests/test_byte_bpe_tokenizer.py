"""Tests for lossless UTF-8 byte-level BPE."""
import tempfile
import unittest
from pathlib import Path

from src.origin import TransformerLanguageModel
from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.tokenizer import EOS_TOKEN


class ByteBPETokenizerTests(unittest.TestCase):
    def test_round_trip_japanese_emoji_and_unseen_characters(self):
        tokenizer = ByteBPETokenizer(["今日はORIGINを学習します。"], vocab_size=280)
        text = "今日は🌸🧪 未知の𠮷文字とé"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertNotIn(0, tokenizer.encode(text))

    def test_generation_byte_pieces_match_tokenizer_vocabulary(self):
        tokenizer = ByteBPETokenizer(["あいうあいう"], vocab_size=275)
        pieces = tokenizer.generation_byte_pieces
        self.assertEqual(len(pieces), tokenizer.vocabulary_size)
        self.assertIsNone(pieces[0])
        self.assertEqual(pieces[1], bytes([0]))
        self.assertEqual(pieces[256], bytes([255]))
        self.assertTrue(all(isinstance(piece, bytes) for piece in pieces[1:len(pieces) - 0]))

    def test_disk_backed_stream_fit_matches_in_memory_fit(self):
        corpus = ["日本語の文章。", "日本語の文章。ORIGIN", "🌸と未知の文字𠮷"]
        expected = ByteBPETokenizer(corpus, vocab_size=290, min_frequency=2)
        consumed = []
        def one_pass():
            for item in corpus:
                consumed.append(item)
                yield item
        actual = ByteBPETokenizer.from_stream(one_pass(), vocab_size=290, min_frequency=2)
        self.assertEqual(consumed, corpus)
        self.assertEqual(actual.to_dict(), expected.to_dict())
        sample = "学習後も未知の絵文字🧠を復元できる"
        self.assertEqual(actual.decode(actual.encode(sample)), sample)

    def test_stream_fit_matches_memory_fit_with_repeated_and_empty_rows(self):
        corpus = ["", "abababab", "日本語日本語", "abababab", "🌸🌸", ""]
        expected = ByteBPETokenizer(corpus, vocab_size=300, min_frequency=2)
        actual = ByteBPETokenizer.from_stream(iter(corpus), vocab_size=300, min_frequency=2)
        self.assertEqual(actual.to_dict(), expected.to_dict())
        text = "abab日本語🌸未知🧠"
        self.assertEqual(actual.decode(actual.encode(text)), text)

    def test_incremental_stream_pair_counts_match_memory_on_varied_corpus(self):
        import random

        generator = random.Random(20261210)
        alphabet = ["a", "b", "c", "日本", "語", "🌸", "🧠", " "]
        corpus = []
        for _ in range(24):
            text = "".join(generator.choice(alphabet) for _ in range(18))
            corpus.append(text)
        corpus.extend(["abababababab", "abababababab", "日本語日本語日本語"])
        expected = ByteBPETokenizer(corpus, vocab_size=340, min_frequency=2)
        actual = ByteBPETokenizer.from_stream(iter(corpus), vocab_size=340, min_frequency=2)
        self.assertEqual(actual.to_dict(), expected.to_dict())

    def test_disk_backed_stream_fit_rejects_empty_or_invalid_stream(self):
        with self.assertRaises(ValueError):
            ByteBPETokenizer.from_stream(iter(["", ""]), vocab_size=270)
        with self.assertRaises(TypeError):
            ByteBPETokenizer.from_stream(iter(["valid", 123]), vocab_size=270)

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

    def test_transformer_checkpoint_round_trip(self):
        tokenizer = ByteBPETokenizer(["日本語とORIGIN"], vocab_size=270)
        tokenizer.add_special_tokens([EOS_TOKEN])
        model = TransformerLanguageModel(
            tokenizer.vocabulary_size, context_size=8,
            model_dimension=4, num_heads=2,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "byte-origin.json"
            model.save_checkpoint(path, tokenizer)
            restored_model, restored_tokenizer = TransformerLanguageModel.load_checkpoint(path)
        self.assertEqual(restored_model.vocabulary_size, tokenizer.vocabulary_size)
        self.assertEqual(restored_tokenizer.encode("未学習🧠" + EOS_TOKEN),
                         tokenizer.encode("未学習🧠" + EOS_TOKEN))
        self.assertEqual(restored_tokenizer.decode(restored_tokenizer.encode("𠮷文字")),
                         "𠮷文字")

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
