"""Transformer Blockの基礎構成。

Multi-Head Self-Attention、残差接続、Layer Normalization、
Position-wise Feed Forward Networkを組み合わせます。
Python標準ライブラリのみで動作する教育用forward実装です。
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence

from .attention import _validate_matrix
from .multi_head_attention import MultiHeadSelfAttention

Matrix = Sequence[Sequence[float]]


def layer_normalize(
    inputs: Matrix,
    epsilon: float = 1e-5,
    gamma: Sequence[float] | None = None,
    beta: Sequence[float] | None = None,
) -> list[list[float]]:
    """各トークンの特徴次元方向にLayer Normalizationを適用します。"""
    _, dimension = _validate_matrix("inputs", inputs)
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    scale = list(gamma) if gamma is not None else [1.0] * dimension
    shift = list(beta) if beta is not None else [0.0] * dimension
    if len(scale) != dimension or len(shift) != dimension:
        raise ValueError("gamma and beta must match the feature dimension")

    result: list[list[float]] = []
    for row in inputs:
        mean = sum(float(value) for value in row) / dimension
        variance = sum((float(value) - mean) ** 2 for value in row) / dimension
        inverse_std = 1.0 / math.sqrt(variance + epsilon)
        result.append([
            (float(row[index]) - mean) * inverse_std * scale[index] + shift[index]
            for index in range(dimension)
        ])
    return result


class TransformerBlock:
    """Pre-normではなく、Attention後・FFN後に正規化する基本Block。

    入出力形状は [sequence_length, model_dimension]。
    forwardは推論計算用です。ブロック全体の逆伝播・学習は次段階で実装します。
    """

    def __init__(
        self,
        model_dimension: int,
        num_heads: int = 2,
        feed_forward_dimension: int | None = None,
        seed: int = 42,
        epsilon: float = 1e-5,
    ) -> None:
        if model_dimension <= 0:
            raise ValueError("model_dimension must be positive")
        hidden_dimension = model_dimension * 4 if feed_forward_dimension is None else feed_forward_dimension
        if hidden_dimension <= 0:
            raise ValueError("feed_forward_dimension must be positive")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")

        self.model_dimension = model_dimension
        self.feed_forward_dimension = hidden_dimension
        self.epsilon = epsilon
        self.attention = MultiHeadSelfAttention(model_dimension, num_heads, seed=seed)
        rng = random.Random(seed + 1)
        first_scale = math.sqrt(2.0 / model_dimension)
        second_scale = math.sqrt(2.0 / hidden_dimension)
        self.feed_forward_in = [
            [rng.uniform(-first_scale, first_scale) for _ in range(hidden_dimension)]
            for _ in range(model_dimension)
        ]
        self.feed_forward_in_bias = [0.0] * hidden_dimension
        self.feed_forward_out = [
            [rng.uniform(-second_scale, second_scale) for _ in range(model_dimension)]
            for _ in range(hidden_dimension)
        ]
        self.feed_forward_out_bias = [0.0] * model_dimension
        self.attention_gamma = [1.0] * model_dimension
        self.attention_beta = [0.0] * model_dimension
        self.ffn_gamma = [1.0] * model_dimension
        self.ffn_beta = [0.0] * model_dimension

    def _linear(
        self, inputs: Matrix, weights: Matrix, bias: Sequence[float]
    ) -> list[list[float]]:
        return [
            [
                sum(float(row[i]) * weights[i][j] for i in range(len(weights))) + bias[j]
                for j in range(len(bias))
            ]
            for row in inputs
        ]

    def _validate(self, inputs: Matrix) -> None:
        _, dimension = _validate_matrix("inputs", inputs)
        if dimension != self.model_dimension:
            raise ValueError(f"inputs must have model_dimension={self.model_dimension}")

    def forward(
        self, inputs: Matrix, causal: bool = False, return_attention: bool = False
    ):
        """Transformer Blockを通した出力を返します。

        return_attention=Trueなら (出力, 各headのattention重み) を返します。
        """
        self._validate(inputs)
        attention_output, attention_weights = self.attention.forward(inputs, causal=causal)
        residual_attention = [
            [float(inputs[i][j]) + attention_output[i][j] for j in range(self.model_dimension)]
            for i in range(len(inputs))
        ]
        normalized_attention = layer_normalize(
            residual_attention, self.epsilon, self.attention_gamma, self.attention_beta
        )

        hidden = self._linear(
            normalized_attention, self.feed_forward_in, self.feed_forward_in_bias
        )
        activated = [[max(0.0, value) for value in row] for row in hidden]
        feed_forward_output = self._linear(
            activated, self.feed_forward_out, self.feed_forward_out_bias
        )
        residual_ffn = [
            [normalized_attention[i][j] + feed_forward_output[i][j]
             for j in range(self.model_dimension)]
            for i in range(len(inputs))
        ]
        output = layer_normalize(
            residual_ffn, self.epsilon, self.ffn_gamma, self.ffn_beta
        )
        if return_attention:
            return output, attention_weights
        return output
