"""Multi-Head Attentionと学習処理のテスト。"""
import unittest

from src.origin.multi_head_attention import MultiHeadSelfAttention


class MultiHeadAttentionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.inputs = [[1.0, 0.0, 0.5, -0.5], [0.0, 1.0, -0.5, 0.5], [0.5, 0.5, 1.0, 0.0]]

    def test_forward_shape_and_attention_probabilities(self) -> None:
        model = MultiHeadSelfAttention(model_dimension=4, num_heads=2, seed=4)
        output, weights = model.forward(self.inputs)
        self.assertEqual((len(output), len(output[0])), (3, 4))
        self.assertEqual(len(weights), 2)
        for head in weights:
            for row in head:
                self.assertAlmostEqual(sum(row), 1.0)

    def test_causal_mask_hides_future_tokens(self) -> None:
        model = MultiHeadSelfAttention(model_dimension=4, num_heads=2, seed=4)
        _, weights = model.forward(self.inputs, causal=True)
        for head in weights:
            for i, row in enumerate(head):
                for j in range(i + 1, len(row)):
                    self.assertEqual(row[j], 0.0)

    def test_train_step_updates_projection_weights(self) -> None:
        model = MultiHeadSelfAttention(model_dimension=4, num_heads=2, seed=4)
        before = [[row[:] for row in matrix] for matrix in model.query_weights]
        model.train_step(self.inputs, self.inputs, learning_rate=0.05)
        self.assertNotEqual(model.query_weights, before)

    def test_training_reduces_simple_reconstruction_loss(self) -> None:
        model = MultiHeadSelfAttention(model_dimension=4, num_heads=2, seed=9)
        initial = model.train_step(self.inputs, self.inputs, learning_rate=0.03)
        for _ in range(100):
            model.train_step(self.inputs, self.inputs, learning_rate=0.03)
        final, _ = model.forward(self.inputs)
        final_loss = sum((final[i][j] - self.inputs[i][j]) ** 2 for i in range(3) for j in range(4)) / 12
        self.assertLess(final_loss, initial)

    def test_rejects_dimension_not_divisible_by_heads(self) -> None:
        with self.assertRaises(ValueError):
            MultiHeadSelfAttention(model_dimension=5, num_heads=2)

    def test_rejects_wrong_input_dimension(self) -> None:
        model = MultiHeadSelfAttention(model_dimension=4, num_heads=2)
        with self.assertRaises(ValueError):
            model.forward([[1.0, 2.0]])

    def test_constructor_rejects_zero_or_non_integer_dimensions(self) -> None:
        for model_dimension, num_heads in ((4, 0), (4, 1.5), (4.5, 2)):
            with self.subTest(model_dimension=model_dimension, num_heads=num_heads):
                with self.assertRaises(ValueError):
                    MultiHeadSelfAttention(model_dimension, num_heads)

    def test_train_step_rejects_non_finite_learning_rate_without_updates(self) -> None:
        for learning_rate in (float("nan"), float("inf"), float("-inf")):
            model = MultiHeadSelfAttention(model_dimension=4, num_heads=2, seed=541)
            before = [row[:] for row in model.output_weights]
            with self.subTest(learning_rate=learning_rate), self.assertRaises(ValueError):
                model.train_step(
                    self.inputs, self.inputs, learning_rate=learning_rate,
                )
            self.assertEqual(model.output_weights, before)

if __name__ == "__main__":
    unittest.main()
