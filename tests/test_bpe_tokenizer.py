"""BPEサブワードTokenizerとTransformer接続のテスト。"""
import tempfile
import unittest
from pathlib import Path

from src.origin import BPETokenizer, CharacterTokenizer, TransformerLanguageModel
from src.origin.sequence_dataset import create_next_character_samples


class BPETokenizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus = ["abababababab", "abababab", "babababa"]
        self.tokenizer = BPETokenizer(self.corpus, vocab_size=8, min_frequency=2)

    def test_round_trip_preserves_japanese_and_ascii_text(self) -> None:
        tokenizer = BPETokenizer(
            ["ORIGINは文章を学習します。", "ORIGINは文字列を学習します。"],
            vocab_size=32,
        )
        text = "ORIGINは文章を学習します。"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_bpe_reduces_token_count_for_repeated_patterns(self) -> None:
        text = "abababababab"
        encoded = self.tokenizer.encode(text)
        self.assertLess(len(encoded), len(text))
        self.assertEqual(self.tokenizer.decode(encoded), text)
        self.assertGreater(len(self.tokenizer.merge_rules), 0)

    def test_unknown_characters_use_unknown_token(self) -> None:
        self.assertIn(0, self.tokenizer.encode("ab?ab"))
        self.assertEqual(self.tokenizer.decode([0]), "�")

    def test_training_is_deterministic(self) -> None:
        first = BPETokenizer(self.corpus, vocab_size=8, min_frequency=2)
        second = BPETokenizer(list(reversed(self.corpus)), vocab_size=8, min_frequency=2)
        self.assertEqual(first.vocabulary, second.vocabulary)
        self.assertEqual(first.merge_rules, second.merge_rules)

    def test_vocab_size_is_a_hard_upper_bound(self) -> None:
        tokenizer = BPETokenizer(self.corpus, vocab_size=5)
        self.assertLessEqual(tokenizer.vocabulary_size, 5)

    def test_invalid_configuration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BPETokenizer(self.corpus, vocab_size=2)
        with self.assertRaises(ValueError):
            BPETokenizer(self.corpus, vocab_size=8, min_frequency=0)
        with self.assertRaises(TypeError):
            BPETokenizer(["valid", 7], vocab_size=10)  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            BPETokenizer(["", ""], vocab_size=10)

    def test_serialization_restores_exact_encoding(self) -> None:
        restored = BPETokenizer.from_dict(self.tokenizer.to_dict())
        self.assertEqual(restored.vocabulary, self.tokenizer.vocabulary)
        self.assertEqual(restored.merge_rules, self.tokenizer.merge_rules)
        self.assertEqual(restored.encode("abababababab"), self.tokenizer.encode("abababababab"))

    def test_invalid_serialized_merge_is_rejected(self) -> None:
        payload = self.tokenizer.to_dict()
        payload["merges"][0] = [999, 999]
        with self.assertRaises(ValueError):
            BPETokenizer.from_dict(payload)

    def test_next_token_dataset_accepts_bpe_tokenizer(self) -> None:
        samples = create_next_character_samples(self.tokenizer, "abababababab", 2)
        self.assertTrue(samples)
        self.assertTrue(all(len(context) == 2 for context, _ in samples))

    def test_transformer_checkpoint_preserves_bpe_tokenizer(self) -> None:
        tokenizer = self.tokenizer
        samples = create_next_character_samples(tokenizer, "abababababab", 2)
        model = TransformerLanguageModel(
            tokenizer.vocabulary_size,
            context_size=2,
            model_dimension=4,
            num_heads=2,
            seed=37,
        )
        model.train(samples, epochs=1)
        expected = model.predict_proba(samples[0][0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bpe-checkpoint.json"
            model.save_checkpoint(path, tokenizer)
            restored_model, restored_tokenizer = TransformerLanguageModel.load_checkpoint(path)
        self.assertIsInstance(restored_tokenizer, BPETokenizer)
        self.assertEqual(restored_tokenizer.vocabulary, tokenizer.vocabulary)
        self.assertEqual(restored_tokenizer.merge_rules, tokenizer.merge_rules)
        self.assertEqual(restored_tokenizer.encode("abababab"), tokenizer.encode("abababab"))
        for left, right in zip(expected, restored_model.predict_proba(samples[0][0])):
            self.assertAlmostEqual(left, right, places=12)

    def test_character_tokenizer_checkpoint_format_four_round_trip(self) -> None:
        tokenizer = CharacterTokenizer(["ABABAC"])
        model = TransformerLanguageModel(
            tokenizer.vocabulary_size, context_size=2, model_dimension=4, num_heads=2
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "character-checkpoint.json"
            model.save_checkpoint(path, tokenizer)
            _, restored = TransformerLanguageModel.load_checkpoint(path)
        self.assertIsInstance(restored, CharacterTokenizer)
        self.assertEqual(restored.vocabulary, tokenizer.vocabulary)


if __name__ == "__main__":
    unittest.main()
