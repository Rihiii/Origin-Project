"""学習可能な文字Embeddingを使う小型言語モデル。

固定長コンテキストの各文字IDを学習可能なベクトルへ変換し、
全結合隠れ層とsoftmaxで次の文字を予測します。
Transformer/Attentionではなく、Embedding学習の基礎実験です。
"""
from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence


class EmbeddingLanguageModel:
    """文字Embedding + MLPによる次文字予測モデル。"""

    def __init__(
        self,
        vocabulary_size: int,
        context_size: int = 4,
        embedding_size: int = 8,
        hidden_size: int = 32,
        learning_rate: float = 0.08,
        seed: int = 42,
    ) -> None:
        if vocabulary_size < 2:
            raise ValueError("vocabulary_size must be at least 2")
        if min(context_size, embedding_size, hidden_size) <= 0:
            raise ValueError("model dimensions must be positive")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        self.vocabulary_size = vocabulary_size
        self.context_size = context_size
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self._rng = random.Random(seed)

        emb_scale = 1.0 / math.sqrt(embedding_size)
        in_size = context_size * embedding_size
        in_scale = math.sqrt(2.0 / in_size)
        out_scale = math.sqrt(2.0 / hidden_size)

        self.embeddings = [
            [self._rng.uniform(-emb_scale, emb_scale) for _ in range(embedding_size)]
            for _ in range(vocabulary_size)
        ]
        self.hidden_weights = [
            [self._rng.uniform(-in_scale, in_scale) for _ in range(in_size)]
            for _ in range(hidden_size)
        ]
        self.hidden_biases = [0.0] * hidden_size
        self.output_weights = [
            [self._rng.uniform(-out_scale, out_scale) for _ in range(hidden_size)]
            for _ in range(vocabulary_size)
        ]
        self.output_biases = [0.0] * vocabulary_size

    def _validate_context(self, context: Sequence[int]) -> None:
        if len(context) != self.context_size:
            raise ValueError(f"context must contain exactly {self.context_size} token IDs")
        for token_id in context:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError("token IDs must be integers")
            if not 0 <= token_id < self.vocabulary_size:
                raise ValueError(f"token ID out of range: {token_id}")

    def _forward(
        self, context: Sequence[int]
    ) -> tuple[list[float], list[float], list[float]]:
        self._validate_context(context)
        flattened = [
            value
            for token_id in context
            for value in self.embeddings[token_id]
        ]
        hidden = [
            math.tanh(sum(w * x for w, x in zip(weights, flattened)) + bias)
            for weights, bias in zip(self.hidden_weights, self.hidden_biases)
        ]
        logits = [
            sum(w * h for w, h in zip(weights, hidden)) + bias
            for weights, bias in zip(self.output_weights, self.output_biases)
        ]
        maximum = max(logits)
        exp_values = [math.exp(value - maximum) for value in logits]
        denominator = sum(exp_values)
        probabilities = [value / denominator for value in exp_values]
        return flattened, hidden, probabilities

    def predict_proba(self, context: Sequence[int]) -> list[float]:
        """次の文字それぞれの確率を返します。"""
        return self._forward(context)[2]

    def predict_next(self, context: Sequence[int]) -> int:
        """最も確率の高い次文字IDを返します。"""
        probabilities = self.predict_proba(context)
        return max(range(self.vocabulary_size), key=probabilities.__getitem__)

    def evaluate_loss(
        self, samples: Iterable[tuple[Sequence[int], int]]
    ) -> float:
        """重みを更新せず、平均交差エントロピーを計算します。"""
        data = [(list(context), target) for context, target in samples]
        if not data:
            raise ValueError("evaluation samples must not be empty")
        total = 0.0
        for context, target in data:
            if not isinstance(target, int) or isinstance(target, bool):
                raise TypeError("target token ID must be an integer")
            if not 0 <= target < self.vocabulary_size:
                raise ValueError("target token ID out of range")
            probabilities = self._forward(context)[2]
            total -= math.log(max(probabilities[target], 1e-12))
        return total / len(data)

    def train(
        self,
        samples: Iterable[tuple[Sequence[int], int]],
        epochs: int = 300,
        target_loss: float = 0.02,
    ) -> list[float]:
        """SGD + 誤差逆伝播で学習し、各epochの平均損失を返します。"""
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if target_loss < 0:
            raise ValueError("target_loss must not be negative")
        data = [(list(context), target) for context, target in samples]
        if not data:
            raise ValueError("training samples must not be empty")
        for context, target in data:
            self._validate_context(context)
            if not isinstance(target, int) or isinstance(target, bool):
                raise TypeError("target token ID must be an integer")
            if not 0 <= target < self.vocabulary_size:
                raise ValueError("target token ID out of range")

        history: list[float] = []
        rate = self.learning_rate
        for _ in range(epochs):
            self._rng.shuffle(data)
            total_loss = 0.0
            for context, target in data:
                flattened, hidden, probabilities = self._forward(context)
                total_loss -= math.log(max(probabilities[target], 1e-12))

                output_delta = probabilities[:]
                output_delta[target] -= 1.0

                # Hidden gradient must use output weights before their update.
                hidden_delta = [
                    (1.0 - hidden[j] ** 2)
                    * sum(
                        self.output_weights[k][j] * output_delta[k]
                        for k in range(self.vocabulary_size)
                    )
                    for j in range(self.hidden_size)
                ]

                for token_id in range(self.vocabulary_size):
                    delta = output_delta[token_id]
                    for j in range(self.hidden_size):
                        self.output_weights[token_id][j] -= rate * delta * hidden[j]
                    self.output_biases[token_id] -= rate * delta

                flat_delta = [0.0] * (self.context_size * self.embedding_size)
                for j, delta in enumerate(hidden_delta):
                    self.hidden_biases[j] -= rate * delta
                    for i, value in enumerate(flattened):
                        flat_delta[i] += self.hidden_weights[j][i] * delta
                        self.hidden_weights[j][i] -= rate * delta * value

                # Sum gradients into each looked-up embedding row.
                for position, token_id in enumerate(context):
                    start = position * self.embedding_size
                    for dimension in range(self.embedding_size):
                        self.embeddings[token_id][dimension] -= (
                            rate * flat_delta[start + dimension]
                        )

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
        """コンテキストから自己回帰的に文字IDを生成します。"""
        if length < 0:
            raise ValueError("length must not be negative")
        if temperature < 0:
            raise ValueError("temperature must not be negative")
        context = list(seed_context)
        self._validate_context(context)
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
