"""Transformer Blockのテスト。"""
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

    def test_rejects_wrong_input_shape(self) -> None:
        block = TransformerBlock(model_dimension=4, num_heads=2)
        with self.assertRaises(ValueError):
            block.forward([[1.0, 2.0]])

if __name__ == "__main__":
    unittest.main()
