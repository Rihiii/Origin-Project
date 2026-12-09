"""多層ニューラルネットワークのテスト。"""
import unittest

from src.origin.neural_network import NeuralNetwork


class NeuralNetworkTests(unittest.TestCase):
    def test_learns_xor(self) -> None:
        xor_data = [
            ([0.0, 0.0], 0.0),
            ([0.0, 1.0], 1.0),
            ([1.0, 0.0], 1.0),
            ([1.0, 1.0], 0.0),
        ]

        model = NeuralNetwork(
            input_size=2,
            hidden_size=4,
            learning_rate=0.5,
            seed=42,
        )
        epochs_used = model.train(xor_data)

        self.assertGreater(epochs_used, 0)
        for inputs, expected in xor_data:
            with self.subTest(inputs=inputs):
                self.assertEqual(model.predict(inputs), int(expected))

    def test_same_seed_gives_same_initial_predictions(self) -> None:
        first = NeuralNetwork(input_size=2, seed=7)
        second = NeuralNetwork(input_size=2, seed=7)
        self.assertEqual(
            first.predict_probability([0.0, 1.0]),
            second.predict_probability([0.0, 1.0]),
        )

    def test_rejects_wrong_input_size(self) -> None:
        model = NeuralNetwork(input_size=2)
        with self.assertRaises(ValueError):
            model.predict([1.0])

    def test_rejects_invalid_target(self) -> None:
        model = NeuralNetwork(input_size=2)
        with self.assertRaises(ValueError):
            model.train([([0.0, 0.0], 2.0)])

    def test_rejects_empty_training_data(self) -> None:
        model = NeuralNetwork(input_size=2)
        with self.assertRaises(ValueError):
            model.train([])


if __name__ == "__main__":
    unittest.main()
