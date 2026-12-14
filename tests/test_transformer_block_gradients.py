"""Finite-difference coverage for every trainable TransformerBlock parameter group."""
import unittest

from src.origin.transformer_block import TransformerBlock


def _read_nested(value, path):
    for index in path:
        value = value[index]
    return value


def _write_nested(value, path, replacement):
    for index in path[:-1]:
        value = value[index]
    value[path[-1]] = replacement


class TransformerBlockGradientCoverageTests(unittest.TestCase):
    def test_all_parameter_groups_match_finite_differences(self):
        block = TransformerBlock(
            model_dimension=4, num_heads=2, feed_forward_dimension=6, seed=83
        )
        inputs = [
            [0.31, -0.72, 0.44, 0.91],
            [-0.63, 0.28, 0.77, -0.19],
            [0.52, 0.86, -0.37, 0.14],
        ]
        upstream = [
            [0.17, -0.23, 0.31, 0.11],
            [-0.29, 0.13, 0.07, -0.21],
            [0.19, 0.27, -0.16, 0.33],
        ]

        def objective():
            output = block.forward(inputs, causal=True)
            return sum(
                output[position][dimension] * upstream[position][dimension]
                for position in range(len(inputs))
                for dimension in range(4)
            )

        _, analytical = block.train_sequence(
            inputs, upstream, max_gradient_norm=None, apply_updates=False
        )

        cases = [
            ("attention_query", block.attention.query_weights[0], (0, 0), (0, 0, 0)),
            ("attention_key", block.attention.key_weights[0], (0, 0), (0, 0, 0)),
            ("attention_value", block.attention.value_weights[0], (0, 0), (0, 0, 0)),
            ("attention_output", block.attention.output_weights, (0, 0), (0, 0)),
            ("feed_forward_in", block.feed_forward_in, (0, 0), (0, 0)),
            ("feed_forward_in_bias", block.feed_forward_in_bias, (0,), (0,)),
            ("feed_forward_out", block.feed_forward_out, (0, 0), (0, 0)),
            ("feed_forward_out_bias", block.feed_forward_out_bias, (0,), (0,)),
            ("attention_gamma", block.attention_gamma, (0,), (0,)),
            ("attention_beta", block.attention_beta, (0,), (0,)),
            ("ffn_gamma", block.ffn_gamma, (0,), (0,)),
            ("ffn_beta", block.ffn_beta, (0,), (0,)),
        ]

        epsilon = 1e-5
        for name, parameter, parameter_path, gradient_path in cases:
            with self.subTest(parameter_group=name):
                original = _read_nested(parameter, parameter_path)
                _write_nested(parameter, parameter_path, original + epsilon)
                plus = objective()
                _write_nested(parameter, parameter_path, original - epsilon)
                minus = objective()
                _write_nested(parameter, parameter_path, original)
                numerical = (plus - minus) / (2.0 * epsilon)
                exact_gradient = _read_nested(analytical[name], gradient_path)
                self.assertAlmostEqual(
                    exact_gradient, numerical, delta=5e-4,
                    msg=f"{name} gradient differs from finite difference",
                )


if __name__ == "__main__":
    unittest.main()
