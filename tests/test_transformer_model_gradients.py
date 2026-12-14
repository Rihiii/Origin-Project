"""有限差分でTransformer全体の誤差逆伝播を検証する。"""
import math
import unittest

from src.origin.transformer_language_model import TransformerLanguageModel


def _first_scalar_path(value):
    """入れ子リストの先頭要素までのインデックスを返す。"""
    path = []
    while isinstance(value, list):
        if not value:
            raise AssertionError("parameter group must not be empty")
        path.append(0)
        value = value[0]
    return tuple(path)


def _read_nested(value, path):
    for index in path:
        value = value[index]
    return value


def _write_nested(value, path, replacement):
    for index in path[:-1]:
        value = value[index]
    value[path[-1]] = replacement


class TransformerModelGradientTests(unittest.TestCase):
    def test_full_model_parameter_groups_match_finite_differences(self):
        model = TransformerLanguageModel(
            vocabulary_size=9,
            context_size=3,
            model_dimension=4,
            num_heads=2,
            seed=271,
            num_layers=2,
        )
        # Token 1 appears twice. Its embedding gradient must accumulate both
        # positions, then propagate through both Transformer blocks.
        context = [1, 2, 1]
        target = 4
        loss, analytical_groups = model._compute_one_sample_gradients(context, target)

        def objective():
            probability = model.predict_proba(context)[target]
            return -math.log(max(probability, 1e-12))

        self.assertAlmostEqual(loss, objective(), places=12)

        cases = []
        global_parameters = (
            ("embedding", model.embeddings, (1, 0), analytical_groups[0]),
            ("output_weights", model.output_weights, (target, 0), analytical_groups[1]),
            ("output_biases", model.output_biases, (target,), analytical_groups[2]),
        )
        for name, parameter, path, gradient in global_parameters:
            cases.append((name, parameter, path, gradient))

        offset = 3
        for block_index, block in enumerate(model.blocks):
            for parameter_name, parameter in model._block_parameters(block).items():
                gradient = analytical_groups[offset]
                offset += 1
                cases.append((
                    f"block_{block_index}_{parameter_name}",
                    parameter,
                    _first_scalar_path(parameter),
                    gradient,
                ))

        self.assertEqual(offset, len(analytical_groups))
        self.assertEqual(len(cases), 3 + 12 * model.num_layers)

        epsilon = 1e-5
        for name, parameter, path, gradient_tree in cases:
            with self.subTest(parameter_group=name):
                original = _read_nested(parameter, path)
                try:
                    _write_nested(parameter, path, original + epsilon)
                    plus = objective()
                    _write_nested(parameter, path, original - epsilon)
                    minus = objective()
                finally:
                    _write_nested(parameter, path, original)

                numerical = (plus - minus) / (2.0 * epsilon)
                analytical = _read_nested(gradient_tree, path)
                self.assertTrue(math.isfinite(analytical), f"{name} gradient is not finite")
                self.assertAlmostEqual(
                    analytical,
                    numerical,
                    delta=5e-4,
                    msg=f"{name} gradient differs from finite difference",
                )

    def test_gradient_reaches_every_layer_and_repeated_token_embeddings(self):
        model = TransformerLanguageModel(
            vocabulary_size=9,
            context_size=3,
            model_dimension=4,
            num_heads=2,
            seed=337,
            num_layers=3,
        )
        context = [2, 5, 2]
        _, gradients = model._compute_one_sample_gradients(context, target=6)

        embedding_gradient = gradients[0][2]
        self.assertTrue(any(abs(value) > 0.0 for value in embedding_gradient))

        offset = 3
        for layer_index in range(model.num_layers):
            layer_groups = gradients[offset:offset + 12]
            self.assertEqual(len(layer_groups), 12)
            self.assertTrue(
                any(abs(value) > 0.0 for value in layer_groups[0][0][0]),
                f"attention query gradient did not reach layer {layer_index}",
            )
            self.assertTrue(
                any(
                    abs(value) > 0.0
                    for row in layer_groups[4]
                    for value in row
                ),
                f"feed-forward gradient did not reach layer {layer_index}",
            )
            offset += 12
        self.assertEqual(offset, len(gradients))


if __name__ == "__main__":
    unittest.main()
