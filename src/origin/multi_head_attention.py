"""学習可能な射影を持つMulti-Head Self-Attention。

小規模な教育用実装。Python標準ライブラリのみで動作します。
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence

from .attention import _validate_matrix, scaled_dot_product_attention

Matrix = Sequence[Sequence[float]]


def _zeros(rows: int, columns: int) -> list[list[float]]:
    return [[0.0] * columns for _ in range(rows)]


def _linear(inputs: Matrix, weights: Matrix) -> list[list[float]]:
    return [
        [sum(float(row[i]) * weights[i][j] for i in range(len(weights))) for j in range(len(weights[0]))]
        for row in inputs
    ]


def _transpose(matrix: Matrix) -> list[list[float]]:
    return [list(column) for column in zip(*matrix)]


def _matmul(left: Matrix, right: Matrix) -> list[list[float]]:
    right_t = _transpose(right)
    return [[sum(float(a) * float(b) for a, b in zip(row, column)) for column in right_t] for row in left]


class MultiHeadSelfAttention:
    """Multi-head self-attention。射影行列はtrain_stepで学習できます。

    入力と出力の形状は [sequence_length, model_dimension]。
    学習目標は教師信号との平均二乗誤差です（言語モデル全体ではありません）。
    """

    def __init__(self, model_dimension: int, num_heads: int = 2, seed: int = 42) -> None:
        if model_dimension <= 0 or num_heads <= 0:
            raise ValueError("model_dimension and num_heads must be positive")
        if model_dimension % num_heads:
            raise ValueError("model_dimension must be divisible by num_heads")
        self.model_dimension = model_dimension
        self.num_heads = num_heads
        self.head_dimension = model_dimension // num_heads
        self._rng = random.Random(seed)
        scale = 1.0 / math.sqrt(model_dimension)
        self.query_weights = [self._random_matrix(model_dimension, self.head_dimension, scale) for _ in range(num_heads)]
        self.key_weights = [self._random_matrix(model_dimension, self.head_dimension, scale) for _ in range(num_heads)]
        self.value_weights = [self._random_matrix(model_dimension, self.head_dimension, scale) for _ in range(num_heads)]
        self.output_weights = self._random_matrix(model_dimension, model_dimension, scale)

    def _random_matrix(self, rows: int, columns: int, scale: float) -> list[list[float]]:
        return [[self._rng.uniform(-scale, scale) for _ in range(columns)] for _ in range(rows)]

    def _validate(self, inputs: Matrix) -> None:
        _, dimension = _validate_matrix("inputs", inputs)
        if dimension != self.model_dimension:
            raise ValueError(f"inputs must have model_dimension={self.model_dimension}")

    def _forward_with_cache(self, inputs: Matrix, causal: bool = False):
        """Attentionを一度計算し、逆伝播用のQ/K/Vとhead出力も返す。"""
        self._validate(inputs)
        queries = []
        keys = []
        values = []
        head_outputs = []
        all_weights = []
        for head in range(self.num_heads):
            query = _linear(inputs, self.query_weights[head])
            key = _linear(inputs, self.key_weights[head])
            value = _linear(inputs, self.value_weights[head])
            output, weights = scaled_dot_product_attention(
                query, key, value, causal=causal
            )
            queries.append(query)
            keys.append(key)
            values.append(value)
            head_outputs.append(output)
            all_weights.append(weights)

        sequence_length = len(inputs)
        concatenated = [
            [head_outputs[h][position][d]
             for h in range(self.num_heads) for d in range(self.head_dimension)]
            for position in range(sequence_length)
        ]
        output = _linear(concatenated, self.output_weights)
        return output, all_weights, queries, keys, values, head_outputs

    def forward(
        self, inputs: Matrix, causal: bool = False
    ) -> tuple[list[list[float]], list[list[list[float]]]]:
        """出力系列と各headのAttention重みを返します。"""
        output, weights, _, _, _, _ = self._forward_with_cache(
            inputs, causal=causal
        )
        return output, weights

    def train_step(
        self,
        inputs: Matrix,
        targets: Matrix,
        learning_rate: float = 0.01,
        causal: bool = False,
    ) -> float:
        """MSEを1ステップ最小化し、射影行列を逆伝播で更新します。"""
        self._validate(inputs)
        self._validate(targets)
        if len(inputs) != len(targets):
            raise ValueError("inputs and targets must have equal sequence lengths")
        if not isinstance(learning_rate, (int, float)) or isinstance(learning_rate, bool) or not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")

        length = len(inputs)
        prediction, all_weights = self.forward(inputs, causal=causal)
        denominator = length * self.model_dimension
        try:
            loss = math.fsum(
                (prediction[i][j] - float(targets[i][j])) ** 2
                for i in range(length) for j in range(self.model_dimension)
            ) / denominator
        except OverflowError as error:
            raise FloatingPointError("attention training loss overflowed") from error
        if not math.isfinite(loss):
            raise FloatingPointError("attention training loss is not finite")
        output_delta = [
            [2.0 * (prediction[i][j] - float(targets[i][j])) / denominator
             for j in range(self.model_dimension)]
            for i in range(length)
        ]

        concatenated: list[list[float]] = []
        head_cache: list[tuple[list[list[float]], list[list[float]], list[list[float]]]] = []
        for head in range(self.num_heads):
            q = _linear(inputs, self.query_weights[head])
            k = _linear(inputs, self.key_weights[head])
            v = _linear(inputs, self.value_weights[head])
            head_cache.append((q, k, v))
        head_outputs = []
        for head in range(self.num_heads):
            _, _, v = head_cache[head]
            weights = all_weights[head]
            head_outputs.append([
                [sum(weights[i][j] * v[j][d] for j in range(length)) for d in range(self.head_dimension)]
                for i in range(length)
            ])
        concatenated = [
            [head_outputs[h][i][d] for h in range(self.num_heads) for d in range(self.head_dimension)]
            for i in range(length)
        ]

        grad_output_weights = _matmul(_transpose(concatenated), output_delta)
        concat_delta = _matmul(output_delta, _transpose(self.output_weights))

        input_t = _transpose(inputs)
        scale = math.sqrt(self.head_dimension)
        for head in range(self.num_heads):
            q, k, v = head_cache[head]
            weights = all_weights[head]
            offset = head * self.head_dimension
            d_out = [row[offset:offset + self.head_dimension] for row in concat_delta]

            d_query = _zeros(length, self.head_dimension)
            d_key = _zeros(length, self.head_dimension)
            d_value = _zeros(length, self.head_dimension)

            for i in range(length):
                d_attention = [sum(d_out[i][d] * v[j][d] for d in range(self.head_dimension)) for j in range(length)]
                weighted_sum = sum(weights[i][j] * d_attention[j] for j in range(length))
                for j in range(length):
                    if causal and j > i:
                        continue
                    score_delta = weights[i][j] * (d_attention[j] - weighted_sum)
                    for d in range(self.head_dimension):
                        d_query[i][d] += score_delta * k[j][d] / scale
                        d_key[j][d] += score_delta * q[i][d] / scale
                        d_value[j][d] += weights[i][j] * d_out[i][d]

            gradients = (
                _matmul(input_t, d_query),
                _matmul(input_t, d_key),
                _matmul(input_t, d_value),
            )
            parameter_sets = (
                self.query_weights[head],
                self.key_weights[head],
                self.value_weights[head],
            )
            for gradient in gradients:
                if any(not math.isfinite(value) for row in gradient for value in row):
                    raise FloatingPointError("attention parameter gradient is not finite")
            if head == 0:
                all_parameter_gradients = []
            all_parameter_gradients.append(gradients)

        if any(not math.isfinite(value) for row in grad_output_weights for value in row):
            raise FloatingPointError("output projection gradient is not finite")
        # Validate proposed values too: a finite but enormous learning rate can
        # overflow an otherwise finite parameter update.
        for i in range(self.model_dimension):
            for j in range(self.model_dimension):
                if not math.isfinite(
                    self.output_weights[i][j] - learning_rate * grad_output_weights[i][j]
                ):
                    raise FloatingPointError("output projection update is not finite")
        for head, gradients in enumerate(all_parameter_gradients):
            for parameters, gradient in zip(
                (self.query_weights[head], self.key_weights[head], self.value_weights[head]),
                gradients,
            ):
                for i in range(self.model_dimension):
                    for j in range(self.head_dimension):
                        if not math.isfinite(parameters[i][j] - learning_rate * gradient[i][j]):
                            raise FloatingPointError("attention projection update is not finite")

        # No parameters are changed until every gradient and proposed update passes.
        for i in range(self.model_dimension):
            for j in range(self.model_dimension):
                self.output_weights[i][j] -= learning_rate * grad_output_weights[i][j]
        for head, gradients in enumerate(all_parameter_gradients):
            for parameters, gradient in zip(
                (self.query_weights[head], self.key_weights[head], self.value_weights[head]),
                gradients,
            ):
                for i in range(self.model_dimension):
                    for j in range(self.head_dimension):
                        parameters[i][j] -= learning_rate * gradient[i][j]

        return loss
