"""学習可能な文字Embeddingモデルのテスト。"""
import unittest

from src.origin.embedding_language_model import EmbeddingLanguageModel
from src.origin.sequence_dataset import create_next_character_samples
from src.origin.tokenizer import CharacterTokenizer


class EmbeddingLanguageModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = "abababababababababababab"
        self.tokenizer = CharacterTokenizer([self.text])
        self.samples = create_next_character_samples(
            self.tokenizer, self.text, context_size=2
        )

    def test_learns_repeating_pattern_and_reduces_loss(self) -> None:
        model = EmbeddingLanguageModel(
            self.tokenizer.vocabulary_size,
            context_size=2,
            embedding_size=4,
            hidden_size=16,
            learning_rate=0.08,
            seed=17,
        )
        initial_loss = model.evaluate_loss(self.samples)
        history = model.train(self.samples, epochs=350)
        final_loss = model.evaluate_loss(self.samples)
        self.assertLess(history[-1], initial_loss)
        self.assertLess(final_loss, initial_loss)
        self.assertEqual(
            self.tokenizer.decode([model.predict_next(self.tokenizer.encode("ab"))]),
            "a",
        )

    def test_probabilities_sum_to_one(self) -> None:
        model = EmbeddingLanguageModel(self.tokenizer.vocabulary_size, context_size=2)
        probabilities = model.predict_proba(self.tokenizer.encode("ab"))
        self.assertAlmostEqual(sum(probabilities), 1.0)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probabilities))

    def test_embedding_parameters_are_updated(self) -> None:
        model = EmbeddingLanguageModel(
            self.tokenizer.vocabulary_size, context_size=2, seed=3
        )
        before = [row[:] for row in model.embeddings]
        model.train(self.samples, epochs=2, target_loss=0)
        self.assertNotEqual(model.embeddings, before)

    def test_generate_has_requested_length(self) -> None:
        model = EmbeddingLanguageModel(self.tokenizer.vocabulary_size, context_size=2)
        output = model.generate(self.tokenizer.encode("ab"), length=7)
        self.assertEqual(len(output), 7)

    def test_rejects_invalid_context(self) -> None:
        model = EmbeddingLanguageModel(self.tokenizer.vocabulary_size, context_size=2)
        with self.assertRaises(ValueError):
            model.predict_next([1])


if __name__ == "__main__":
    unittest.main()
