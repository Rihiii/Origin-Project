"""パーセプトロンの基本動作を確認するテスト。"""
import unittest

from src.origin.perceptron import Perceptron


class PerceptronTests(unittest.TestCase):
    def test_learns_and_truth_table(self) -> None:
        and_data = [
            ([0, 0], 0),
            ([0, 1], 0),
            ([1, 0], 0),
            ([1, 1], 1),
        ]

        model = Perceptron(input_size=2, learning_rate=0.1)
        model.train(and_data, epochs=100)

        for inputs, expected in and_data:
            with self.subTest(inputs=inputs):
                self.assertEqual(model.predict(inputs), expected)

    def test_rejects_wrong_input_size(self) -> None:
        model = Perceptron(input_size=2)
        with self.assertRaises(ValueError):
            model.predict([1])

    def test_rejects_invalid_target(self) -> None:
        model = Perceptron(input_size=2)
        with self.assertRaises(ValueError):
            model.train([([0, 0], 2)])

    def test_rejects_empty_training_data(self) -> None:
        model = Perceptron(input_size=2)
        with self.assertRaises(ValueError):
            model.train([])


if __name__ == "__main__":
    unittest.main()
