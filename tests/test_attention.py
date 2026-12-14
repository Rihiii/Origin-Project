"""位置エンコーディングとAttentionのテスト。"""
import math
import unittest

from src.origin.attention import positional_encoding, scaled_dot_product_attention


class AttentionTests(unittest.TestCase):
    def test_positional_encoding_shape_and_values(self) -> None:
        result = positional_encoding(3, 4)
        self.assertEqual(len(result), 3)
        self.assertTrue(all(len(row) == 4 for row in result))
        self.assertEqual(result[0], [0.0, 1.0, 0.0, 1.0])
        self.assertAlmostEqual(result[1][0], math.sin(1.0))

    def test_positional_encoding_is_deterministic(self) -> None:
        self.assertEqual(positional_encoding(5, 6), positional_encoding(5, 6))

    def test_attention_shapes_and_weights_sum_to_one(self) -> None:
        q = [[1.0, 0.0], [0.0, 1.0]]
        k = [[1.0, 0.0], [0.0, 1.0]]
        v = [[2.0, 3.0], [4.0, 5.0]]
        output, weights = scaled_dot_product_attention(q, k, v)
        self.assertEqual((len(output), len(output[0])), (2, 2))
        self.assertEqual((len(weights), len(weights[0])), (2, 2))
        for row in weights:
            self.assertAlmostEqual(sum(row), 1.0)

    def test_causal_attention_masks_future_positions(self) -> None:
        q = [[1.0], [1.0], [1.0]]
        k = [[1.0], [1.0], [1.0]]
        v = [[10.0], [20.0], [30.0]]
        output, weights = scaled_dot_product_attention(q, k, v, causal=True)
        self.assertEqual(weights[0], [1.0, 0.0, 0.0])
        self.assertAlmostEqual(weights[1][2], 0.0)
        self.assertAlmostEqual(output[0][0], 10.0)
        self.assertAlmostEqual(output[1][0], 15.0)

    def test_rejects_incompatible_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            scaled_dot_product_attention([[1.0, 2.0]], [[1.0]], [[1.0]])

    def test_rejects_invalid_causal_shape(self) -> None:
        with self.assertRaises(ValueError):
            scaled_dot_product_attention(
                [[1.0]], [[1.0], [2.0]], [[3.0], [4.0]], causal=True
            )

    def test_rejects_invalid_positional_dimensions(self) -> None:
        for dimensions in ((2, 0), (-1, 4), (True, 4), (2, False), (2.0, 4), (2, 4.0)):
            with self.subTest(dimensions=dimensions):
                with self.assertRaises(ValueError):
                    positional_encoding(*dimensions)

    def test_rejects_non_numeric_boolean_and_non_finite_attention_values(self) -> None:
        invalid_values = (
            True, False, "1.0", None, float("nan"), float("inf"),
            float("-inf"), 10 ** 500,
        )
        for invalid in invalid_values:
            with self.subTest(value=repr(invalid)):
                with self.assertRaises(ValueError):
                    scaled_dot_product_attention([[invalid]], [[1.0]], [[1.0]])

    def test_rejects_attention_score_overflow_before_softmax(self) -> None:
        with self.assertRaisesRegex(ValueError, "score overflowed"):
            scaled_dot_product_attention([[1e308]], [[1e308]], [[1.0]])

    def test_causal_flag_must_be_a_boolean(self) -> None:
        with self.assertRaisesRegex(ValueError, "causal must be a boolean"):
            scaled_dot_product_attention([[1.0]], [[1.0]], [[1.0]], causal="false")


if __name__ == "__main__":
    unittest.main()
