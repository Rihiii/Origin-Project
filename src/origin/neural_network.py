"""標準ライブラリだけで動く、1隠れ層の小さなニューラルネットワーク。

入力層 -> 隠れ層（シグモイド） -> 出力層（シグモイド）
学習には誤差逆伝播法（backpropagation）を使います。
"""
from __future__ import annotations

import math
import random
from typing import Iterable, Sequence


class NeuralNetwork:
    """複数の人工ニューロンを持つ全結合ニューラルネットワーク。"""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 4,
        learning_rate: float = 0.5,
        seed: int = 42,
    ) -> None:
        if input_size <= 0 or hidden_size <= 0:
            raise ValueError("input_size と hidden_size は1以上にしてください")
        if learning_rate <= 0:
            raise ValueError("learning_rate は0より大きくしてください")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        rng = random.Random(seed)

        # 各隠れニューロンは、すべての入力から重み付きの信号を受け取ります。
        self.input_weights = [
            [rng.uniform(-2.0, 2.0) for _ in range(input_size)]
            for _ in range(hidden_size)
        ]
        self.hidden_biases = [
            rng.uniform(-1.0, 1.0) for _ in range(hidden_size)
        ]
        self.output_weights = [
            rng.uniform(-2.0, 2.0) for _ in range(hidden_size)
        ]
        self.output_bias = rng.uniform(-1.0, 1.0)

    @staticmethod
    def _sigmoid(value: float) -> float:
        """値を0から1の範囲に変換する活性化関数。"""
        # expのオーバーフローを防ぐため入力を制限します。
        value = max(-60.0, min(60.0, value))
        return 1.0 / (1.0 + math.exp(-value))

    def _forward(self, inputs: Sequence[float]) -> tuple[list[float], float]:
        self._validate_inputs(inputs)
        hidden_values = []
        for weights, bias in zip(self.input_weights, self.hidden_biases):
            total = sum(w * x for w, x in zip(weights, inputs)) + bias
            hidden_values.append(self._sigmoid(total))

        output_total = (
            sum(w * h for w, h in zip(self.output_weights, hidden_values))
            + self.output_bias
        )
        return hidden_values, self._sigmoid(output_total)

    def predict_probability(self, inputs: Sequence[float]) -> float:
        """出力ニューロンの0〜1の値を返します。"""
        _, output = self._forward(inputs)
        return output

    def predict(self, inputs: Sequence[float]) -> int:
        """確率が0.5以上なら1、それ以外なら0を返します。"""
        return 1 if self.predict_probability(inputs) >= 0.5 else 0

    def train(
        self,
        samples: Iterable[tuple[Sequence[float], float]],
        epochs: int = 30000,
        target_loss: float = 0.01,
    ) -> int:
        """誤差逆伝播法で学習し、実施したエポック数を返します。

        1エポックごとに全訓練データの二乗誤差を確認します。
        target_loss以下になれば早期終了します。
        """
        if epochs <= 0:
            raise ValueError("epochs は1以上にしてください")
        if target_loss <= 0:
            raise ValueError("target_loss は0より大きくしてください")

        training_data = list(samples)
        if not training_data:
            raise ValueError("学習データが空です")

        for inputs, target in training_data:
            self._validate_inputs(inputs)
            if not 0.0 <= target <= 1.0:
                raise ValueError("target は0.0から1.0の範囲にしてください")

        for epoch in range(1, epochs + 1):
            total_loss = 0.0

            for inputs, target in training_data:
                hidden_values, output = self._forward(inputs)
                error = target - output
                total_loss += (error * error) / 2.0

                # 出力層の誤差を計算します。
                output_delta = error * output * (1.0 - output)

                # 重みを更新する前に、隠れ層へ伝える誤差を計算します。
                hidden_deltas = [
                    hidden_values[index]
                    * (1.0 - hidden_values[index])
                    * self.output_weights[index]
                    * output_delta
                    for index in range(self.hidden_size)
                ]

                # 隠れ層 -> 出力層の重みとバイアスを更新します。
                for index, hidden_value in enumerate(hidden_values):
                    self.output_weights[index] += (
                        self.learning_rate * output_delta * hidden_value
                    )
                self.output_bias += self.learning_rate * output_delta

                # 入力層 -> 隠れ層の重みとバイアスを更新します。
                for hidden_index, delta in enumerate(hidden_deltas):
                    for input_index, value in enumerate(inputs):
                        self.input_weights[hidden_index][input_index] += (
                            self.learning_rate * delta * value
                        )
                    self.hidden_biases[hidden_index] += (
                        self.learning_rate * delta
                    )

            if total_loss <= target_loss:
                return epoch

        return epochs

    def _validate_inputs(self, inputs: Sequence[float]) -> None:
        if len(inputs) != self.input_size:
            raise ValueError(
                f"入力数は{self.input_size}個である必要があります"
            )
