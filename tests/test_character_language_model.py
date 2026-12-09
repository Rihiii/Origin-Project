"""文字言語モデルの学習・予測・生成テスト。"""
import unittest

from src.origin.character_language_model import CharacterLanguageModel
from src.origin.sequence_dataset import create_next_character_samples
from src.origin.tokenizer import CharacterTokenizer


class CharacterLanguageModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = "abababababababababab"
        self.tokenizer = CharacterTokenizer([self.text])
        self.samples = create_next_character_samples(
            self.tokenizer, self.text, context_size=2
        )

    def test_learns_repeating_character_pattern(self) -> None:
        model = CharacterLanguageModel(
            self.tokenizer.vocabulary_size,
            context_size=2,
            hidden_size=24,
            learning_rate=0.2,
            seed=11,
        )
        history = model.train(self.samples, epochs=500, target_loss=0.025)
        self.assertLess(history[-1], history[0])
        context = self.tokenizer.encode("ab")
        predicted = model.predict_next(context)
        self.assertEqual(self.tokenizer.decode([predicted]), "a")

    def test_probabilities_sum_to_one(self) -> None:
        model = CharacterLanguageModel(self.tokenizer.vocabulary_size, context_size=2)
        probabilities = model.predict_proba(self.tokenizer.encode("ab"))
        self.assertAlmostEqual(sum(probabilities), 1.0)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in probabilities))

    def test_generate_returns_requested_number_of_ids(self) -> None:
        model = CharacterLanguageModel(self.tokenizer.vocabulary_size, context_size=2)
        generated = model.generate(self.tokenizer.encode("ab"), length=8)
        self.assertEqual(len(generated), 8)
        self.assertTrue(all(0 <= token_id < self.tokenizer.vocabulary_size
                            for token_id in generated))

    def test_generation_is_reproducible_with_seed(self) -> None:
        model = CharacterLanguageModel(self.tokenizer.vocabulary_size, context_size=2)
        first = model.generate(self.tokenizer.encode("ab"), 10, temperature=0.8, seed=5)
        second = model.generate(self.tokenizer.encode("ab"), 10, temperature=0.8, seed=5)
        self.assertEqual(first, second)

    def test_rejects_wrong_context_length(self) -> None:
        model = CharacterLanguageModel(self.tokenizer.vocabulary_size, context_size=2)
        with self.assertRaises(ValueError):
            model.predict_next([1])

    def test_rejects_empty_training_data(self) -> None:
        model = CharacterLanguageModel(self.tokenizer.vocabulary_size, context_size=2)
        with self.assertRaises(ValueError):
            model.train([])


if __name__ == "__main__":
    unittest.main()
