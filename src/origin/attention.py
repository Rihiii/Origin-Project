"""Transformerの位置情報とScaled Dot-Product Attentionの基礎実装。

Python標準ライブラリのみを使った、小さな系列向けの教育用実装です。
"""
from __future__ import annotations

import math
from collections.abc import Sequence


Vector = Sequence[float]
Matrix = Sequence[Vector]


def positional_encoding(sequence_length: int, model_dimension: int) -> list[list[float]]:
    """Sin/Cos位置エンコーディングを [sequence, dimension] で返す。"""
    if not isinstance(sequence_length, int) or isinstance(sequence_length, bool):
        raise TypeError("sequence_length must be an integer")
    if not isinstance(model_dimension, int) or isinstance(model_dimension, bool):
        raise TypeError("model_dimension must be an integer")
    if sequence_length < 0:
        raise ValueError("sequence_length must not be negative")
    if model_dimension <= 0:
        raise ValueError("model_dimension must be positive")

    encoding: list[list[float]] = []
    for position in range(sequence_length):
        row: list[float] = []
        for dimension in range(model_dimension):
            exponent = (2 * (dimension // 2)) / model_dimension
            angle = position / (10000.0 ** exponent)
            row.append(math.sin(angle) if dimension % 2 == 0 else math.cos(angle))
        encoding.append(row)
    return encoding


def _validate_matrix(name: str, matrix: Matrix) -> tuple[int, int]:
    if not matrix:
        raise ValueError(f"{name} must not be empty")
    width = len(matrix[0])
    if width == 0:
        raise ValueError(f"{name} vectors must not be empty")
    if any(len(row) != width for row in matrix):
        raise ValueError(f"{name} must be rectangular")
    for row in matrix:
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} values must be real numbers")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} values must be finite")
    return len(matrix), width


def scaled_dot_product_attention(
    query: Matrix,
    key: Matrix,
    value: Matrix,
    causal: bool = False,
) -> tuple[list[list[float]], list[list[float]]]:
    """Attention(Q,K,V)を計算し、(出力, attention重み)を返す。

    causal=True の場合、各位置は自分より未来のkeyを参照できません。
    causal maskはqueryとkeyが同じ長さの自己Attentionに適用します。
    """
    query_length, key_dimension = _validate_matrix("query", query)
    key_length, actual_key_dimension = _validate_matrix("key", key)
    value_length, value_dimension = _validate_matrix("value", value)

    if key_dimension != actual_key_dimension:
        raise ValueError("query and key dimensions must match")
    if key_length != value_length:
        raise ValueError("key and value sequence lengths must match")
    if causal and query_length != key_length:
        raise ValueError("causal attention requires equal query and key lengths")

    scale = math.sqrt(key_dimension)
    all_weights: list[list[float]] = []
    outputs: list[list[float]] = []

    for query_index, query_vector in enumerate(query):
        scores: list[float] = []
        for key_index, key_vector in enumerate(key):
            if causal and key_index > query_index:
                scores.append(float("-inf"))
            else:
                try:
                    score = math.fsum(
                        float(q) * float(k)
                        for q, k in zip(query_vector, key_vector)
                    ) / scale
                except OverflowError as error:
                    raise FloatingPointError("attention score overflowed") from error
                if not math.isfinite(score):
                    raise FloatingPointError("attention score is not finite")
                scores.append(score)

        maximum = max(scores)
        exponentials = [math.exp(score - maximum) for score in scores]
        denominator = math.fsum(exponentials)
        weights = [weight / denominator for weight in exponentials]
        output = []
        for dimension in range(value_dimension):
            try:
                component = math.fsum(
                    weights[index] * float(value[index][dimension])
                    for index in range(key_length)
                )
            except OverflowError as error:
                raise FloatingPointError("attention output overflowed") from error
            if not math.isfinite(component):
                raise FloatingPointError("attention output is not finite")
            output.append(component)
        all_weights.append(weights)
        outputs.append(output)

    return outputs, all_weights
