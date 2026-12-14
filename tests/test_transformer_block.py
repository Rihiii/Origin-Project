"""Transformer Blockのテスト。"""
import copy
import unittest

from src.origin.transformer_block import TransformerBlock, layer_normalize


class TransformerBlockTests(unittest.TestCase):
    def setUp(self) -> None:
        self.inputs = [[1.0, 0.0, 0.5, -0.5], [0.0, 1.0, -0.5, 0.5], [0.5, 0.5, 1.0, 0.0]]

    def test_layer_norm_centers_and_scales_each_row(self) -> None:
        result = layer_normalize([[1.0, 2.0, 3.0, 4.0]])
        self.assertAlmostEqual(sum(result[0]) / 4, 0.0, places=6)
        variance = sum(value * value for value in result[0]) / 4
        self.assertAlmostEqual(variance, 1.0, places=4)

    def test_block_output_shape_and_finite_values(self) -> None:
        block = TransformerBlock(model_dimension=4, num_heads=2, feed_forward_dimension=8)
        output = block.forward(self.inputs)
        self.assertEqual((len(output), len(output[0])), (3, 4))
        self.assertTrue(all(abs(value) < 1e6 for row in output for value in row))

    def test_forward_cache_matches_public_forward(self) -> None:
        block = TransformerBlock(model_dimension=4, num_heads=2, seed=19)
        cache = block._forward_with_cache(self.inputs, causal=True)
        output, weights = block.forward(
            self.inputs, causal=True, return_attention=True
        )
        self.assertEqual(cache.output, output)
        self.assertEqual(cache.attention_weights, weights)
        self.assertEqual(len(cache.normalized_attention), len(self.inputs))
        self.assertEqual(len(cache.hidden_pre), len(self.inputs))
        self.assertEqual(len(cache.hidden_activated), len(self.inputs))
        self.assertEqual(len(cache.residual_ffn), len(self.inputs))

    def test_returns_attention_weights_when_requested(self) -> None:
        block = TransformerBlock(model_dimension=4, num_heads=2, seed=8)
        output, weights = block.forward(self.inputs, return_attention=True)
        self.assertEqual(len(output), 3)
        self.assertEqual(len(weights), 2)
        for head in weights:
            for row in head:
                self.assertAlmostEqual(sum(row), 1.0)

    def test_causal_mask_is_preserved(self) -> None:
        block = TransformerBlock(model_dimension=4, num_heads=2)
        _, weights = block.forward(self.inputs, causal=True, return_attention=True)
        for head in weights:
            for i, row in enumerate(head):
                for j in range(i + 1, len(row)):
                    self.assertEqual(row[j], 0.0)

    def test_rejects_invalid_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            TransformerBlock(model_dimension=0)
        with self.assertRaises(ValueError):
            TransformerBlock(model_dimension=4, num_heads=2, feed_forward_dimension=0)

    def test_rejects_non_integer_block_dimensions_and_non_finite_epsilon(self) -> None:
        invalid_options = (
            {"model_dimension": 4.0},
            {"model_dimension": True},
            {"model_dimension": 4, "num_heads": 0},
            {"model_dimension": 4, "num_heads": 2.0},
            {"model_dimension": 4, "feed_forward_dimension": 8.5},
            {"model_dimension": 4, "epsilon": float("nan")},
            {"model_dimension": 4, "epsilon": float("inf")},
        )
        for options in invalid_options:
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    TransformerBlock(**options)

    def test_layer_norm_rejects_non_finite_epsilon_and_affine_values(self) -> None:
        for epsilon in (float("nan"), float("inf"), float("-inf"), 0.0, True):
            with self.subTest(epsilon=epsilon):
                with self.assertRaises(ValueError):
                    layer_normalize(self.inputs, epsilon=epsilon)
        with self.assertRaises(ValueError):
            layer_normalize(self.inputs, gamma=[1.0, float("nan"), 1.0, 1.0])

    def test_train_last_rejects_invalid_learning_rates_before_updates(self) -> None:
        invalid_rates = (
            float("nan"), float("inf"), float("-inf"), 0.0, -0.1,
            True, "0.01", 10 ** 500,
        )
        for rate in invalid_rates:
            block = TransformerBlock(model_dimension=4, num_heads=2, seed=71)
            before = copy.deepcopy(block.feed_forward_in)
            with self.subTest(learning_rate=rate):
                with self.assertRaises(ValueError):
                    block.train_last(self.inputs, [0.1, -0.2, 0.3, -0.4], learning_rate=rate)
                self.assertEqual(block.feed_forward_in, before)

    def test_train_sequence_rejects_non_finite_rates_and_clip_norms(self) -> None:
        invalid_rates = (float("nan"), float("inf"), float("-inf"), True, 10 ** 500)
        invalid_clip_norms = (float("nan"), float("inf"), float("-inf"), True, 10 ** 500)
        for rate in invalid_rates:
            with self.subTest(learning_rate=rate):
                block = TransformerBlock(model_dimension=4, num_heads=2)
                with self.assertRaises(ValueError):
                    block.train_sequence(
                        self.inputs, [[0.1] * 4 for _ in self.inputs],
                        learning_rate=rate,
                    )
        for clip_norm in invalid_clip_norms:
            with self.subTest(max_gradient_norm=clip_norm):
                block = TransformerBlock(model_dimension=4, num_heads=2)
                with self.assertRaises(ValueError):
                    block.train_sequence(
                        self.inputs, [[0.1] * 4 for _ in self.inputs],
                        max_gradient_norm=clip_norm,
                    )

    def test_rejects_wrong_input_shape(self) -> None:
        block = TransformerBlock(model_dimension=4, num_heads=2)
        with self.assertRaises(ValueError):
            block.forward([[1.0, 2.0]])


    def test_train_sequence_accepts_gradients_for_every_position(self) -> None:
        block = TransformerBlock(model_dimension=4, num_heads=2, feed_forward_dimension=6, seed=17)
        gradients = [[0.2, -0.1, 0.3, 0.05], [-0.2, 0.4, 0.1, -0.3], [0.1, 0.2, -0.4, 0.3]]
        before = [row[:] for row in block.feed_forward_in]
        input_gradients = block.train_sequence(self.inputs, gradients, learning_rate=0.001)
        self.assertEqual(len(input_gradients), len(self.inputs))
        self.assertTrue(all(len(row) == 4 for row in input_gradients))
        self.assertNotEqual(block.feed_forward_in, before)

    def test_train_sequence_matches_train_last_for_final_position_loss(self) -> None:
        import copy
        first = TransformerBlock(model_dimension=4, num_heads=2, feed_forward_dimension=6, seed=23)
        second = copy.deepcopy(first)
        gradient = [0.2, -0.1, 0.3, 0.05]
        expected = second.train_last(self.inputs, gradient, learning_rate=0.001, causal=True)
        matrix_gradient = [[0.0] * 4 for _ in self.inputs]
        matrix_gradient[-1] = gradient
        actual = first.train_sequence(
            self.inputs, matrix_gradient, learning_rate=0.001,
            max_gradient_norm=None,
        )
        for left_row, right_row in zip(actual, expected):
            for left, right in zip(left_row, right_row):
                self.assertAlmostEqual(left, right, places=10)
        for left_row, right_row in zip(first.feed_forward_in, second.feed_forward_in):
            for left, right in zip(left_row, right_row):
                self.assertAlmostEqual(left, right, places=10)

    def test_train_sequence_matches_finite_difference_gradients(self) -> None:
        block = TransformerBlock(model_dimension=4, num_heads=2, feed_forward_dimension=6, seed=71)
        gradients = [[0.2, -0.1, 0.3, 0.05], [-0.2, 0.4, 0.1, -0.3], [0.1, 0.2, -0.4, 0.3]]

        def objective(candidate, values):
            output = candidate.forward(values, causal=True)
            return sum(
                output[position][dimension] * gradients[position][dimension]
                for position in range(len(values))
                for dimension in range(4)
            )

        epsilon = 1e-5
        expected_inputs = [[0.0] * 4 for _ in self.inputs]
        for position in range(len(self.inputs)):
            for dimension in range(4):
                plus = copy.deepcopy(self.inputs)
                minus = copy.deepcopy(self.inputs)
                plus[position][dimension] += epsilon
                minus[position][dimension] -= epsilon
                expected_inputs[position][dimension] = (
                    objective(block, plus) - objective(block, minus)
                ) / (2.0 * epsilon)

        expected_parameters = {}
        for name, target in (
            ("ffn", block.feed_forward_in),
            ("query", block.attention.query_weights[0]),
        ):
            original = target[0][0]
            target[0][0] = original + epsilon
            plus = objective(block, self.inputs)
            target[0][0] = original - epsilon
            minus = objective(block, self.inputs)
            target[0][0] = original
            expected_parameters[name] = (plus - minus) / (2.0 * epsilon)

        learning_rate = 1e-5
        before_ffn = block.feed_forward_in[0][0]
        before_query = block.attention.query_weights[0][0][0]
        actual_inputs = block.train_sequence(
            self.inputs, gradients, learning_rate=learning_rate,
            max_gradient_norm=None,
        )
        for position in range(len(self.inputs)):
            for dimension in range(4):
                self.assertAlmostEqual(
                    actual_inputs[position][dimension],
                    expected_inputs[position][dimension],
                    delta=2e-4,
                )
        self.assertAlmostEqual(
            (before_ffn - block.feed_forward_in[0][0]) / learning_rate,
            expected_parameters["ffn"], delta=2e-4,
        )
        self.assertAlmostEqual(
            (before_query - block.attention.query_weights[0][0][0]) / learning_rate,
            expected_parameters["query"], delta=2e-4,
        )

    def test_train_sequence_can_return_gradients_without_mutating_weights(self) -> None:
        block = TransformerBlock(model_dimension=4, num_heads=2, feed_forward_dimension=6, seed=107)
        before = copy.deepcopy(block)
        result = block.train_sequence(
            self.inputs,
            [[0.1, -0.2, 0.3, -0.1] for _ in self.inputs],
            max_gradient_norm=None,
            apply_updates=False,
        )
        input_gradients, parameter_gradients = result
        self.assertEqual(len(input_gradients), len(self.inputs))
        self.assertIn("attention_query", parameter_gradients)
        self.assertIn("feed_forward_in", parameter_gradients)
        self.assertEqual(block.feed_forward_in, before.feed_forward_in)
        self.assertEqual(block.attention.query_weights, before.attention.query_weights)
        self.assertEqual(block.ffn_gamma, before.ffn_gamma)

    def test_train_sequence_skips_all_zero_gradients(self) -> None:
        block = TransformerBlock(model_dimension=4, num_heads=2, seed=53)
        before = copy.deepcopy(block)
        input_gradients = block.train_sequence(
            self.inputs, [[0.0] * 4 for _ in self.inputs],
        )
        self.assertEqual(input_gradients, [[0.0] * 4 for _ in self.inputs])
        self.assertEqual(block.feed_forward_in, before.feed_forward_in)
        self.assertEqual(
            block.attention.query_weights, before.attention.query_weights
        )

    def test_train_sequence_clips_large_parameter_gradients(self) -> None:
        block = TransformerBlock(model_dimension=4, num_heads=2, feed_forward_dimension=6, seed=61)
        before = [row[:] for row in block.feed_forward_in]
        large_gradients = [[1000.0, -1000.0, 500.0, -500.0] for _ in self.inputs]
        block.train_sequence(
            self.inputs, large_gradients, learning_rate=0.01,
            max_gradient_norm=0.1,
        )
        for before_row, after_row in zip(before, block.feed_forward_in):
            for old, new in zip(before_row, after_row):
                self.assertLessEqual(abs(new - old), 0.0010000001)

    def test_train_sequence_rejects_non_positive_clipping_threshold(self) -> None:
        block = TransformerBlock(model_dimension=4, num_heads=2)
        with self.assertRaises(ValueError):
            block.train_sequence(
                self.inputs, [[0.0] * 4 for _ in self.inputs],
                max_gradient_norm=0.0,
            )

    def test_train_sequence_rejects_mismatched_gradient_shape(self) -> None:
        block = TransformerBlock(model_dimension=4, num_heads=2)
        with self.assertRaises(ValueError):
            block.train_sequence(self.inputs, [[0.0] * 4], learning_rate=0.01)


if __name__ == "__main__":
    unittest.main()
