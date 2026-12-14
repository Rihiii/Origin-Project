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

    def test_train_step_projection_gradients_match_finite_differences(self) -> None:
        import copy

        inputs = self.inputs
        targets = [
            [0.2, -0.1, 0.3, 0.0],
            [-0.2, 0.4, 0.1, -0.3],
            [0.1, 0.2, -0.4, 0.3],
        ]
        model = MultiHeadSelfAttention(model_dimension=4, num_heads=2, seed=23)

        def loss(candidate):
            prediction, _ = candidate.forward(inputs, causal=True)
            return sum(
                (prediction[i][j] - targets[i][j]) ** 2
                for i in range(len(inputs))
                for j in range(model.model_dimension)
            ) / (len(inputs) * model.model_dimension)

        epsilon = 1e-5
        learning_rate = 0.02
        parameter_groups = (
            ("query_weights", model.query_weights),
            ("key_weights", model.key_weights),
            ("value_weights", model.value_weights),
            ("output_weights", model.output_weights),
        )

        # Check every trainable projection element, not only whether weights move.
        for group_name, group in parameter_groups:
            for head_or_row, matrix in enumerate(group):
                for row_index, row in enumerate(matrix):
                    for column_index, original in enumerate(row):
                        with self.subTest(
                            group=group_name,
                            head_or_row=head_or_row,
                            row=row_index,
                            column=column_index,
                        ):
                            row[column_index] = original + epsilon
                            plus = loss(model)
                            row[column_index] = original - epsilon
                            minus = loss(model)
                            row[column_index] = original
                            numeric_gradient = (plus - minus) / (2.0 * epsilon)

                            updated = copy.deepcopy(model)
                            updated.train_step(
                                inputs,
                                targets,
                                learning_rate=learning_rate,
                                causal=True,
                            )
                            updated_group = getattr(updated, group_name)
                            updated_value = updated_group[head_or_row][row_index][column_index]
                            observed_gradient = (original - updated_value) / learning_rate
                            self.assertAlmostEqual(
                                observed_gradient,
                                numeric_gradient,
                                delta=2e-5,
                                msg=f"{group_name}[{head_or_row}][{row_index}][{column_index}]",
                            )

    def test_train_step_rejects_non_finite_or_non_numeric_learning_rate(self) -> None:
        model = MultiHeadSelfAttention(model_dimension=4, num_heads=2)
        for invalid_rate in (0.0, -0.1, float("nan"), float("inf"), True, "0.01"):
            with self.subTest(learning_rate=invalid_rate):
                with self.assertRaises(ValueError):
                    model.train_step(self.inputs, self.inputs, learning_rate=invalid_rate)

    def test_rejects_dimension_not_divisible_by_heads(self) -> None:
        with self.assertRaises(ValueError):
            MultiHeadSelfAttention(model_dimension=5, num_heads=2)

    def test_rejects_wrong_input_dimension(self) -> None:
        model = MultiHeadSelfAttention(model_dimension=4, num_heads=2)
        with self.assertRaises(ValueError):
            model.forward([[1.0, 2.0]])

if __name__ == "__main__":
    unittest.main()
