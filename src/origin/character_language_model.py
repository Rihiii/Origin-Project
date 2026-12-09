"""小規模な文字単位ニューラル言語モデル（標準ライブラリのみ）。

固定長の文字コンテキストを one-hot 化し、隠れ層と softmax 出力で
次の1文字を予測する。Transformerではなく、ORIGINの学習・生成ループを
理解するための最初の言語モデル実験。
"""
from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence


class CharacterLanguageModel:
    """固定長コンテキストから次の文字を予測する全結合ニューラルモデル。"""

    def __init__(
        self,
        vocabulary_size: int,
        context_size: int = 4,
        hidden_size: int = 32,
        learning_rate: float = 0.15,
        seed: int = 42,
    ) -> None:
        if vocabulary_size < 2:
            raise ValueError("vocabulary_size must be at least 2")
        if context_size <= 0 or hidden_size <= 0:
            raise ValueError("context_size and hidden_size must be positive")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        self.vocabulary_size = vocabulary_size
        self.context_size = context_size
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self._rng = random.Random(seed)
        input_size = vocabulary_size * context_size

        # 小さな初期値で、学習開始時のsoftmax飽和を避けます。
        scale_in = math.sqrt(2.0 / input_size)
        scale_out = math.sqrt(2.0 / hidden_size)
        self.input_weights = [
            [self._rng.uniform(-scale_in, scale_in) for _ in range(input_size)]
            for _ in range(hidden_size)
        ]
        self.hidden_biases = [0.0] * hidden_size
        self.output_weights = [
            [self._rng.uniform(-scale_out, scale_out) for _ in range(hidden_size)]
            for _ in range(vocabulary_size)
        ]
        self.output_biases = [0.0] * vocabulary_size

    def _encode_context(self, context: Sequence[int]) -> list[float]:
        if len(context) != self.context_size:
            raise ValueError(f"context must contain exactly {self.context_size} token IDs")
        encoded = [0.0] * (self.context_size * self.vocabulary_size)
        for position, token_id in enumerate(context):
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError("token IDs must be integers")
            if not 0 <= token_id < self.vocabulary_size:
                raise ValueError(f"token ID out of range: {token_id}")
            encoded[position * self.vocabulary_size + token_id] = 1.0
        return encoded

    @staticmethod
    def _softmax(logits: Sequence[float]) -> list[float]:
        maximum = max(logits)
        exponents = [math.exp(value - maximum) for value in logits]
        total = sum(exponents)
        return [value / total for value in exponents]

    def _forward(self, context: Sequence[int]) -> tuple[list[float], list[float]]:
        encoded = self._encode_context(context)
        hidden = []
        for weights, bias in zip(self.input_weights, self.hidden_biases):
            activation = sum(w * x for w, x in zip(weights, encoded)) + bias
            hidden.append(math.tanh(activation))
        logits = [
            sum(w * h for w, h in zip(weights, hidden)) + bias
            for weights, bias in zip(self.output_weights, self.output_biases)
        ]
        return hidden, self._softmax(logits)

    def predict_proba(self, context: Sequence[int]) -> list[float]:
        """次の文字それぞれの予測確率を返す。"""
        return self._forward(context)[1]

    def predict_next(self, context: Sequence[int]) -> int:
        """最も確率の高い次文字IDを返す。"""
        probabilities = self.predict_proba(context)
        return max(range(self.vocabulary_size), key=probabilities.__getitem__)

    def train(
        self,
        samples: Iterable[tuple[Sequence[int], int]],
        epochs: int = 300,
        target_loss: float = 0.02,
    ) -> list[float]:
        """交差エントロピーと誤差逆伝播で学習し、各epochの平均損失を返す。"""
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if target_loss < 0:
            raise ValueError("target_loss must not be negative")

        data = [(list(context), target) for context, target in samples]
        if not data:
            raise ValueError("training samples must not be empty")
        for context, target in data:
            self._encode_context(context)
            if not isinstance(target, int) or isinstance(target, bool):
                raise TypeError("target token ID must be an integer")
            if not 0 <= target < self.vocabulary_size:
                raise ValueError("target token ID out of range")

        history: list[float] = []
        for _ in range(epochs):
            self._rng.shuffle(data)
            total_loss = 0.0
            for context, target in data:
                encoded = self._encode_context(context)
                hidden, probabilities = self._forward(context)
                total_loss -= math.log(max(probabilities[target], 1e-12))

                # softmax + cross entropy の出力誤差
                output_delta = probabilities[:]
                output_delta[target] -= 1.0

                # 更新前の出力重みを使って隠れ層へ誤差を伝えます。
                hidden_delta = [
                    (1.0 - hidden[j] * hidden[j])
                    * sum(self.output_weights[k][j] * output_delta[k]
                          for k in range(self.vocabulary_size))
                    for j in range(self.hidden_size)
                ]

                rate = self.learning_rate
                for token_id in range(self.vocabulary_size):
                    delta = output_delta[token_id]
                    for j in range(self.hidden_size):
                        self.output_weights[token_id][j] -= rate * delta * hidden[j]
                    self.output_biases[token_id] -= rate * delta

                for j in range(self.hidden_size):
                    delta = hidden_delta[j]
                    for i, value in enumerate(encoded):
                        if value:
                            self.input_weights[j][i] -= rate * delta * value
                    self.hidden_biases[j] -= rate * delta

            average_loss = total_loss / len(data)
            history.append(average_loss)
            if average_loss <= target_loss:
                break
        return history

    def generate(
        self,
        seed_context: Sequence[int],
        length: int = 40,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> list[int]:
        """初期コンテキストに続く文字IDを生成する。temperature=0なら貪欲法。"""
        if length < 0:
            raise ValueError("length must not be negative")
        if temperature < 0:
            raise ValueError("temperature must not be negative")
        context = list(seed_context)
        self._encode_context(context)
        rng = random.Random(seed)
        generated: list[int] = []

        for _ in range(length):
            probabilities = self.predict_proba(context)
            if temperature == 0:
                next_id = max(range(self.vocabulary_size), key=probabilities.__getitem__)
            else:
                scaled = [math.log(max(p, 1e-12)) / temperature for p in probabilities]
                maximum = max(scaled)
                weights = [math.exp(value - maximum) for value in scaled]
                next_id = rng.choices(range(self.vocabulary_size), weights=weights, k=1)[0]
            generated.append(next_id)
            context = context[1:] + [next_id]
        return generated
