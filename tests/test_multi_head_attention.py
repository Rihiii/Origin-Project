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

        def check_parameter(group_name, head, row_index, column_index, parameters):
            original = parameters[row_index][column_index]
            parameters[row_index][column_index] = original + epsilon
            plus = loss(model)
            parameters[row_index][column_index] = original - epsilon
            minus = loss(model)
            parameters[row_index][column_index] = original
            numeric_gradient = (plus - minus) / (2.0 * epsilon)

            updated = copy.deepcopy(model)
            updated.train_step(
                inputs,
                targets,
                learning_rate=learning_rate,
                causal=True,
            )
            if group_name == "output_weights":
                updated_value = updated.output_weights[row_index][column_index]
            else:
                updated_value = getattr(updated, group_name)[head][row_index][column_index]
            observed_gradient = (original - updated_value) / learning_rate
            self.assertAlmostEqual(
                observed_gradient,
                numeric_gradient,
                delta=2e-5,
                msg=f"{group_name}[{head}][{row_index}][{column_index}]",
            )

        # Check every element in all per-head Q/K/V projection matrices.
        for group_name in ("query_weights", "key_weights", "value_weights"):
            for head, matrix in enumerate(getattr(model, group_name)):
                for row_index, row in enumerate(matrix):
                    for column_index in range(len(row)):
                        with self.subTest(
                            group=group_name, head=head,
                            row=row_index, column=column_index,
                        ):
                            check_parameter(
                                group_name, head, row_index, column_index, matrix
                            )

        # The output projection is a single two-dimensional matrix.
        for row_index, row in enumerate(model.output_weights):
            for column_index in range(len(row)):
                with self.subTest(
                    group="output_weights", row=row_index, column=column_index,
                ):
                    check_parameter(
                        "output_weights", 0, row_index, column_index,
                        model.output_weights,
                    )

    def test_train_step_rejects_non_finite_or_non_numeric_learning_rate(self) -> None:
        model = MultiHeadSelfAttention(model_dimension=4, num_heads=2)
        for invalid_rate in (0.0, -0.1, float("nan"), float("inf"), float("-inf"), True, "0.01", 10 ** 500):
            with self.subTest(learning_rate=invalid_rate):
                with self.assertRaises(ValueError):
                    model.train_step(self.inputs, self.inputs, learning_rate=invalid_rate)

    def test_rejects_non_integer_attention_dimensions(self) -> None:
        for options in (
            {"model_dimension": 4.0, "num_heads": 2},
            {"model_dimension": 4, "num_heads": 2.0},
            {"model_dimension": 4, "num_heads": True},
            {"model_dimension": True, "num_heads": 1},
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    MultiHeadSelfAttention(**options)

    def test_rejects_dimension_not_divisible_by_heads(self) -> None:
        with self.assertRaises(ValueError):
            MultiHeadSelfAttention(model_dimension=5, num_heads=2)

    def test_rejects_wrong_input_dimension(self) -> None:
        model = MultiHeadSelfAttention(model_dimension=4, num_heads=2)
        with self.assertRaises(ValueError):
            model.forward([[1.0, 2.0]])

if __name__ == "__main__":
    unittest.main()
