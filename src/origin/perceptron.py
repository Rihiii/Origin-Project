"""小さな人工ニューロン（パーセプトロン）の実装。

外部ライブラリを使わず、重みとバイアスを更新して二値分類を学習します。
"""
from __future__ import annotations

from typing import Iterable, Sequence


class Perceptron:
    """0/1の入力を0/1に分類する単純なパーセプトロン。"""

    def __init__(self, input_size: int, learning_rate: float = 0.1) -> None:
        if input_size <= 0:
            raise ValueError("input_size は1以上にしてください")
        if learning_rate <= 0:
            raise ValueError("learning_rate は0より大きくしてください")

        self.weights = [0.0] * input_size
        self.bias = 0.0
        self.learning_rate = learning_rate

    def predict(self, inputs: Sequence[float]) -> int:
        """入力に対する予測を0または1で返す。"""
        self._validate_inputs(inputs)
        total = sum(weight * value for weight, value in zip(self.weights, inputs))
        return 1 if total + self.bias > 0.0 else 0

    def train(
        self,
        samples: Iterable[tuple[Sequence[float], int]],
        epochs: int = 100,
    ) -> int:
        """訓練データを繰り返し学習し、実施したエポック数を返す。

        1エポック中に全サンプルを正しく分類できたら学習を終了します。
        最大 epochs 回で収束しなかった場合も、実施回数を返します。
        """
        if epochs <= 0:
            raise ValueError("epochs は1以上にしてください")

        training_data = list(samples)
        if not training_data:
            raise ValueError("学習データが空です")

        for inputs, target in training_data:
            self._validate_inputs(inputs)
            if target not in (0, 1):
                raise ValueError("target は0または1にしてください")

        for epoch in range(1, epochs + 1):
            errors = 0
            for inputs, target in training_data:
                prediction = self.predict(inputs)
                error = target - prediction
                if error:
                    errors += 1
                    for index, value in enumerate(inputs):
                        self.weights[index] += (
                            self.learning_rate * error * value
                        )
                    self.bias += self.learning_rate * error

            if errors == 0:
                return epoch

        return epochs

    def _validate_inputs(self, inputs: Sequence[float]) -> None:
        if len(inputs) != len(self.weights):
            raise ValueError(
                f"入力数は{len(self.weights)}個である必要があります"
            )
