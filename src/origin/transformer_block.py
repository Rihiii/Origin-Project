"""Transformer Blockの基礎構成。

Multi-Head Self-Attention、残差接続、Layer Normalization、
Position-wise Feed Forward Networkを組み合わせます。
Python標準ライブラリのみで動作する教育用forward実装です。
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from collections.abc import Sequence

from .attention import _validate_matrix
from .multi_head_attention import MultiHeadSelfAttention

Matrix = Sequence[Sequence[float]]


@dataclass
class _TransformerForwardCache:
    """逆伝播で再利用するTransformer Blockのforward中間値。"""

    attention_weights: list[list[list[float]]]
    residual_attention: list[list[float]]
    normalized_attention: list[list[float]]
    hidden_pre: list[list[float]]
    hidden_activated: list[list[float]]
    residual_ffn: list[list[float]]
    output: list[list[float]]
    queries: list[list[list[float]]]
    keys: list[list[list[float]]]
    values: list[list[list[float]]]
    head_outputs: list[list[list[float]]]


def layer_normalize(
    inputs: Matrix,
    epsilon: float = 1e-5,
    gamma: Sequence[float] | None = None,
    beta: Sequence[float] | None = None,
) -> list[list[float]]:
    """各トークンの特徴次元方向にLayer Normalizationを適用します。"""
    _, dimension = _validate_matrix("inputs", inputs)
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not math.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise ValueError("epsilon must be a finite positive number")
    scale = list(gamma) if gamma is not None else [1.0] * dimension
    shift = list(beta) if beta is not None else [0.0] * dimension
    if len(scale) != dimension or len(shift) != dimension:
        raise ValueError("gamma and beta must match the feature dimension")
    if any(not math.isfinite(float(value)) for value in scale + shift):
        raise ValueError("gamma and beta values must be finite")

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
    forwardは推論計算、train_lastは最終位置の損失を逆伝播する教育用学習処理です。
    """

    def __init__(
        self,
        model_dimension: int,
        num_heads: int = 2,
        feed_forward_dimension: int | None = None,
        seed: int = 42,
        epsilon: float = 1e-5,
    ) -> None:
        if (
            not isinstance(model_dimension, int)
            or isinstance(model_dimension, bool)
            or model_dimension <= 0
        ):
            raise ValueError("model_dimension must be a positive integer")
        if not isinstance(num_heads, int) or isinstance(num_heads, bool) or num_heads <= 0:
            raise ValueError("num_heads must be a positive integer")
        hidden_dimension = model_dimension * 4 if feed_forward_dimension is None else feed_forward_dimension
        if (
            not isinstance(hidden_dimension, int)
            or isinstance(hidden_dimension, bool)
            or hidden_dimension <= 0
        ):
            raise ValueError("feed_forward_dimension must be a positive integer")
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not math.isfinite(epsilon)
            or epsilon <= 0
        ):
            raise ValueError("epsilon must be a finite positive number")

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


    def train_last(
        self, inputs: Matrix, output_gradient: Sequence[float], learning_rate: float = 0.01,
        causal: bool = True,
    ) -> list[list[float]]:
        """系列最終位置の損失をBlock全体へ逆伝播し、全パラメータを更新する。

        戻り値は各入力位置に対する勾配。次文字予測の最終位置損失に対応します。
        """
        self._validate(inputs)
        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError("learning_rate must be a finite positive number")
        if any(not math.isfinite(float(value)) for value in output_gradient):
            raise ValueError("output_gradient values must be finite")
        length = len(inputs)
        dimension = self.model_dimension
        if len(output_gradient) != dimension:
            raise ValueError("output_gradient must match model_dimension")

        # Reuse the same forward intermediates as inference; no duplicate math path.
        cache = self._forward_with_cache(inputs, causal=causal)
        attn_weights = cache.attention_weights
        residual1 = cache.residual_attention
        norm1 = cache.normalized_attention
        hidden_pre = cache.hidden_pre
        hidden_act = cache.hidden_activated
        residual2 = cache.residual_ffn

        # Only the final token contributes directly to the next-token objective.
        dy = [float(value) for value in output_gradient]
        last = length - 1

        def layer_norm_backward(row, gamma, upstream):
            mean = sum(row) / dimension
            variance = sum((value - mean) ** 2 for value in row) / dimension
            inv = 1.0 / math.sqrt(variance + self.epsilon)
            xhat = [(value - mean) * inv for value in row]
            dgamma = [upstream[d] * xhat[d] for d in range(dimension)]
            dbeta = list(upstream)
            scaled = [upstream[d] * gamma[d] for d in range(dimension)]
            mean_scaled = sum(scaled) / dimension
            mean_scaled_x = sum(scaled[d] * xhat[d] for d in range(dimension)) / dimension
            dx = [inv * (scaled[d] - mean_scaled - xhat[d] * mean_scaled_x) for d in range(dimension)]
            return dx, dgamma, dbeta

        # Second LayerNorm -> residual2.
        d_residual2, d_ffn_gamma, d_ffn_beta = layer_norm_backward(
            residual2[last], self.ffn_gamma, dy
        )
        d_norm1 = list(d_residual2)  # residual branch
        d_ffn_out = d_residual2

        # FFN output projection.
        d_w2 = [[hidden_act[last][i] * d_ffn_out[j] for j in range(dimension)]
                for i in range(self.feed_forward_dimension)]
        d_b2 = list(d_ffn_out)
        d_hidden_act = [
            sum(self.feed_forward_out[i][j] * d_ffn_out[j] for j in range(dimension))
            for i in range(self.feed_forward_dimension)
        ]
        d_hidden_pre = [
            d_hidden_act[i] if hidden_pre[last][i] > 0.0 else 0.0
            for i in range(self.feed_forward_dimension)
        ]
        d_w1 = [[norm1[last][i] * d_hidden_pre[j] for j in range(self.feed_forward_dimension)]
                for i in range(dimension)]
        d_b1 = list(d_hidden_pre)
        for i in range(dimension):
            d_norm1[i] += sum(self.feed_forward_in[i][j] * d_hidden_pre[j]
                              for j in range(self.feed_forward_dimension))

        # First LayerNorm -> residual1.
        d_residual1, d_attn_gamma, d_attn_beta = layer_norm_backward(
            residual1[last], self.attention_gamma, d_norm1
        )
        d_inputs = [[0.0] * dimension for _ in range(length)]
        for d in range(dimension):
            d_inputs[last][d] += d_residual1[d]  # first residual branch
        d_attn_out_last = d_residual1

        # Reconstruct Q/K/V and attention head outputs for the final query.
        from .multi_head_attention import _linear
        attention = self.attention
        head_dim = attention.head_dimension
        scale = math.sqrt(head_dim)
        d_output_projection = [[0.0] * dimension for _ in range(dimension)]
        concat_last = [0.0] * dimension
        head_cache = []
        for h in range(attention.num_heads):
            q = _linear(inputs, attention.query_weights[h])
            k = _linear(inputs, attention.key_weights[h])
            v = _linear(inputs, attention.value_weights[h])
            weights = attn_weights[h][last]
            head_out = [sum(weights[j] * v[j][d] for j in range(length)) for d in range(head_dim)]
            head_cache.append((q, k, v, weights, head_out))
            concat_last[h * head_dim:(h + 1) * head_dim] = head_out

        for i in range(dimension):
            for j in range(dimension):
                d_output_projection[i][j] = concat_last[i] * d_attn_out_last[j]
        d_concat = [
            sum(attention.output_weights[i][j] * d_attn_out_last[j] for j in range(dimension))
            for i in range(dimension)
        ]

        d_q_weights = []
        d_k_weights = []
        d_v_weights = []
        d_o_weights = d_output_projection
        for h, (q, k, v, weights, head_out) in enumerate(head_cache):
            offset = h * head_dim
            d_head = d_concat[offset:offset + head_dim]
            d_q = [0.0] * head_dim
            d_k = [[0.0] * head_dim for _ in range(length)]
            d_v = [[0.0] * head_dim for _ in range(length)]
            d_scores = [sum(d_head[d] * v[j][d] for d in range(head_dim)) for j in range(length)]
            weighted_score_gradient = sum(weights[j] * d_scores[j] for j in range(length))
            for j in range(length):
                d_score = weights[j] * (d_scores[j] - weighted_score_gradient)
                if causal and j > last:
                    d_score = 0.0
                for d in range(head_dim):
                    d_q[d] += d_score * k[j][d] / scale
                    d_k[j][d] += d_score * q[last][d] / scale
                    d_v[j][d] += weights[j] * d_head[d]
            grad_q = [[float(inputs[last][i]) * d_q[j] for j in range(head_dim)] for i in range(dimension)]
            grad_k = [[sum(float(inputs[pos][i]) * d_k[pos][j] for pos in range(length))
                       for j in range(head_dim)] for i in range(dimension)]
            grad_v = [[sum(float(inputs[pos][i]) * d_v[pos][j] for pos in range(length))
                       for j in range(head_dim)] for i in range(dimension)]
            d_q_weights.append(grad_q)
            d_k_weights.append(grad_k)
            d_v_weights.append(grad_v)
            for pos in range(length):
                for i in range(dimension):
                    d_inputs[pos][i] += sum(attention.query_weights[h][i][j] * d_q[j]
                                             for j in range(head_dim)) if pos == last else 0.0
                    d_inputs[pos][i] += sum(attention.key_weights[h][i][j] * d_k[pos][j]
                                             for j in range(head_dim))
                    d_inputs[pos][i] += sum(attention.value_weights[h][i][j] * d_v[pos][j]
                                             for j in range(head_dim))

        # Apply updates only after all gradients have been computed.
        for i in range(dimension):
            for j in range(dimension):
                attention.output_weights[i][j] -= learning_rate * d_o_weights[i][j]
        for h in range(attention.num_heads):
            for weights, gradient in (
                (attention.query_weights[h], d_q_weights[h]),
                (attention.key_weights[h], d_k_weights[h]),
                (attention.value_weights[h], d_v_weights[h]),
            ):
                for i in range(dimension):
                    for j in range(head_dim):
                        weights[i][j] -= learning_rate * gradient[i][j]
        for i in range(dimension):
            self.attention_gamma[i] -= learning_rate * d_attn_gamma[i]
            self.attention_beta[i] -= learning_rate * d_attn_beta[i]
            self.ffn_gamma[i] -= learning_rate * d_ffn_gamma[i]
            self.ffn_beta[i] -= learning_rate * d_ffn_beta[i]
            for j in range(self.feed_forward_dimension):
                self.feed_forward_in[i][j] -= learning_rate * d_w1[i][j]
        for j in range(self.feed_forward_dimension):
            self.feed_forward_in_bias[j] -= learning_rate * d_b1[j]
        for i in range(self.feed_forward_dimension):
            for j in range(dimension):
                self.feed_forward_out[i][j] -= learning_rate * d_w2[i][j]
        for j in range(dimension):
            self.feed_forward_out_bias[j] -= learning_rate * d_b2[j]
        return d_inputs

    def train_sequence(
        self, inputs: Matrix, output_gradients: Matrix, learning_rate: float = 0.01,
        causal: bool = True, max_gradient_norm: float | None = 1.0,
        apply_updates: bool = True,
    ) -> list[list[float]] | tuple[list[list[float]], dict[str, list]]:
        """全系列を逆伝播する。apply_updates=Falseなら重みを変更せず勾配を返す。"""
        self._validate(inputs)
        self._validate(output_gradients)
        length = len(inputs)
        dimension = self.model_dimension
        hidden = self.feed_forward_dimension
        if len(output_gradients) != length:
            raise ValueError("output_gradients must match the input sequence length")
        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError("learning_rate must be a finite positive number")
        if max_gradient_norm is not None and (
            isinstance(max_gradient_norm, bool)
            or not isinstance(max_gradient_norm, (int, float))
            or not math.isfinite(max_gradient_norm)
            or max_gradient_norm <= 0
        ):
            raise ValueError("max_gradient_norm must be a finite positive number or None")
        if not isinstance(apply_updates, bool):
            raise TypeError("apply_updates must be a boolean")
        if not causal:
            raise ValueError("train_sequence currently requires causal=True")

        cache = self._forward_with_cache(inputs, causal=True)
        attention = self.attention
        heads = attention.num_heads
        head_dim = attention.head_dimension
        scale = math.sqrt(head_dim)

        def zeros(rows, columns):
            return [[0.0] * columns for _ in range(rows)]

        def transpose(matrix):
            return [list(column) for column in zip(*matrix)]

        def matmul(left, right):
            right_t = transpose(right)
            return [[sum(float(a) * float(b) for a, b in zip(row, column))
                     for column in right_t] for row in left]

        def layer_norm_backward(rows, gamma, upstream):
            dx = zeros(length, dimension)
            dgamma = [0.0] * dimension
            dbeta = [0.0] * dimension
            for position, row in enumerate(rows):
                mean = sum(row) / dimension
                variance = sum((value - mean) ** 2 for value in row) / dimension
                inverse_std = 1.0 / math.sqrt(variance + self.epsilon)
                normalized = [(value - mean) * inverse_std for value in row]
                scaled = [upstream[position][d] * gamma[d] for d in range(dimension)]
                mean_scaled = sum(scaled) / dimension
                mean_scaled_normalized = sum(
                    scaled[d] * normalized[d] for d in range(dimension)
                ) / dimension
                for d in range(dimension):
                    dgamma[d] += upstream[position][d] * normalized[d]
                    dbeta[d] += upstream[position][d]
                    dx[position][d] = inverse_std * (
                        scaled[d] - mean_scaled
                        - normalized[d] * mean_scaled_normalized
                    )
            return dx, dgamma, dbeta

        # LayerNorm 2 and residual branch.
        d_residual2, d_ffn_gamma, d_ffn_beta = layer_norm_backward(
            cache.residual_ffn, self.ffn_gamma,
            [[float(value) for value in row] for row in output_gradients],
        )
        d_norm1 = [row[:] for row in d_residual2]
        d_ffn_out = d_residual2

        # FFN output projection, summed over every sequence position.
        d_w2 = zeros(hidden, dimension)
        d_b2 = [0.0] * dimension
        d_hidden_pre = zeros(length, hidden)
        for position in range(length):
            for i in range(hidden):
                for j in range(dimension):
                    d_w2[i][j] += cache.hidden_activated[position][i] * d_ffn_out[position][j]
            for j in range(dimension):
                d_b2[j] += d_ffn_out[position][j]
            for i in range(hidden):
                d_hidden = sum(
                    self.feed_forward_out[i][j] * d_ffn_out[position][j]
                    for j in range(dimension)
                )
                d_hidden_pre[position][i] = (
                    d_hidden if cache.hidden_pre[position][i] > 0.0 else 0.0
                )

        d_w1 = zeros(dimension, hidden)
        d_b1 = [0.0] * hidden
        for position in range(length):
            for i in range(dimension):
                for j in range(hidden):
                    d_w1[i][j] += cache.normalized_attention[position][i] * d_hidden_pre[position][j]
                d_norm1[position][i] += sum(
                    self.feed_forward_in[i][j] * d_hidden_pre[position][j]
                    for j in range(hidden)
                )
            for j in range(hidden):
                d_b1[j] += d_hidden_pre[position][j]

        # LayerNorm 1 and its residual branch.
        d_residual1, d_attn_gamma, d_attn_beta = layer_norm_backward(
            cache.residual_attention, self.attention_gamma, d_norm1
        )
        d_inputs = [row[:] for row in d_residual1]
        d_attention_output = d_residual1

        # Output projection of concatenated attention heads.
        concatenated = [
            [cache.head_outputs[h][position][d]
             for h in range(heads) for d in range(head_dim)]
            for position in range(length)
        ]
        d_output_weights = matmul(transpose(concatenated), d_attention_output)
        d_concatenated = matmul(
            d_attention_output, transpose(attention.output_weights)
        )

        d_query_weights = []
        d_key_weights = []
        d_value_weights = []
        input_matrix = [[float(value) for value in row] for row in inputs]
        input_transpose = transpose(input_matrix)

        for head in range(heads):
            query = cache.queries[head]
            key = cache.keys[head]
            value = cache.values[head]
            weights = cache.attention_weights[head]
            offset = head * head_dim
            d_head_output = [
                row[offset:offset + head_dim] for row in d_concatenated
            ]
            d_query = zeros(length, head_dim)
            d_key = zeros(length, head_dim)
            d_value = zeros(length, head_dim)

            # Backpropagate through weighted sum and row-wise softmax.
            for query_position in range(length):
                d_attention_weights = [
                    sum(d_head_output[query_position][d] * value[key_position][d]
                        for d in range(head_dim))
                    for key_position in range(length)
                ]
                weighted_mean = sum(
                    weights[query_position][key_position]
                    * d_attention_weights[key_position]
                    for key_position in range(length)
                )
                for key_position in range(query_position + 1):
                    score_gradient = weights[query_position][key_position] * (
                        d_attention_weights[key_position] - weighted_mean
                    )
                    for d in range(head_dim):
                        d_query[query_position][d] += (
                            score_gradient * key[key_position][d] / scale
                        )
                        d_key[key_position][d] += (
                            score_gradient * query[query_position][d] / scale
                        )
                        d_value[key_position][d] += (
                            weights[query_position][key_position]
                            * d_head_output[query_position][d]
                        )

            d_query_weights.append(matmul(input_transpose, d_query))
            d_key_weights.append(matmul(input_transpose, d_key))
            d_value_weights.append(matmul(input_transpose, d_value))

            query_input_gradient = matmul(d_query, transpose(attention.query_weights[head]))
            key_input_gradient = matmul(d_key, transpose(attention.key_weights[head]))
            value_input_gradient = matmul(d_value, transpose(attention.value_weights[head]))
            for position in range(length):
                for d in range(dimension):
                    d_inputs[position][d] += (
                        query_input_gradient[position][d]
                        + key_input_gradient[position][d]
                        + value_input_gradient[position][d]
                    )

        # Global L2 clipping across every trainable parameter in this block.
        gradient_trees = [
            d_query_weights, d_key_weights, d_value_weights, d_output_weights,
            d_w1, d_b1, d_w2, d_b2,
            d_attn_gamma, d_attn_beta, d_ffn_gamma, d_ffn_beta,
        ]
        squared_norm = 0.0
        def sum_squares(value):
            nonlocal squared_norm
            if isinstance(value, list):
                for item in value:
                    sum_squares(item)
            else:
                squared_norm += value * value
        for tree in gradient_trees:
            sum_squares(tree)
        gradient_norm = math.sqrt(squared_norm)
        clip_scale = 1.0
        if max_gradient_norm is not None and gradient_norm > max_gradient_norm:
            clip_scale = max_gradient_norm / (gradient_norm + 1e-12)

        if not apply_updates:
            scaled = lambda tree: [
                scaled(item) if isinstance(item, list) else item * clip_scale
                for item in tree
            ]
            gradients = {
                "attention_query": [scaled(item) for item in d_query_weights],
                "attention_key": [scaled(item) for item in d_key_weights],
                "attention_value": [scaled(item) for item in d_value_weights],
                "attention_output": scaled(d_output_weights),
                "feed_forward_in": scaled(d_w1),
                "feed_forward_in_bias": scaled(d_b1),
                "feed_forward_out": scaled(d_w2),
                "feed_forward_out_bias": scaled(d_b2),
                "attention_gamma": scaled(d_attn_gamma),
                "attention_beta": scaled(d_attn_beta),
                "ffn_gamma": scaled(d_ffn_gamma),
                "ffn_beta": scaled(d_ffn_beta),
            }
            return d_inputs, gradients

        def apply_tree(parameters, gradients):
            if isinstance(parameters, list):
                for index in range(len(parameters)):
                    apply_tree(parameters[index], gradients[index])
            else:
                # Scalar leaves are updated by their parent list below.
                return
        def update_nested(parameters, gradients):
            if isinstance(parameters, list):
                for index in range(len(parameters)):
                    if isinstance(parameters[index], list):
                        update_nested(parameters[index], gradients[index])
                    else:
                        parameters[index] -= learning_rate * clip_scale * gradients[index]

        for head in range(heads):
            update_nested(attention.query_weights[head], d_query_weights[head])
            update_nested(attention.key_weights[head], d_key_weights[head])
            update_nested(attention.value_weights[head], d_value_weights[head])
        update_nested(attention.output_weights, d_output_weights)
        update_nested(self.feed_forward_in, d_w1)
        update_nested(self.feed_forward_out, d_w2)
        for parameters, gradients in (
            (self.feed_forward_in_bias, d_b1),
            (self.feed_forward_out_bias, d_b2),
            (self.attention_gamma, d_attn_gamma),
            (self.attention_beta, d_attn_beta),
            (self.ffn_gamma, d_ffn_gamma),
            (self.ffn_beta, d_ffn_beta),
        ):
            for index in range(len(parameters)):
                parameters[index] -= learning_rate * clip_scale * gradients[index]

        return d_inputs

    def _forward_with_cache(
        self, inputs: Matrix, causal: bool = False
    ) -> _TransformerForwardCache:
        """系列を一度だけforwardし、逆伝播で必要な中間値を保持する。"""
        self._validate(inputs)
        (
            attention_output, attention_weights, queries, keys, values, head_outputs
        ) = self.attention._forward_with_cache(inputs, causal=causal)
        residual_attention = [
            [float(inputs[i][j]) + attention_output[i][j] for j in range(self.model_dimension)]
            for i in range(len(inputs))
        ]
        normalized_attention = layer_normalize(
            residual_attention, self.epsilon, self.attention_gamma, self.attention_beta
        )
        hidden_pre = self._linear(
            normalized_attention, self.feed_forward_in, self.feed_forward_in_bias
        )
        hidden_activated = [[max(0.0, value) for value in row] for row in hidden_pre]
        feed_forward_output = self._linear(
            hidden_activated, self.feed_forward_out, self.feed_forward_out_bias
        )
        residual_ffn = [
            [normalized_attention[i][j] + feed_forward_output[i][j]
             for j in range(self.model_dimension)]
            for i in range(len(inputs))
        ]
        output = layer_normalize(
            residual_ffn, self.epsilon, self.ffn_gamma, self.ffn_beta
        )
        return _TransformerForwardCache(
            attention_weights=attention_weights,
            residual_attention=residual_attention,
            normalized_attention=normalized_attention,
            hidden_pre=hidden_pre,
            hidden_activated=hidden_activated,
            residual_ffn=residual_ffn,
            output=output,
            queries=queries,
            keys=keys,
            values=values,
            head_outputs=head_outputs,
        )

    def forward(
        self, inputs: Matrix, causal: bool = False, return_attention: bool = False
    ):
        """Transformer Blockを通した出力を返します。

        return_attention=Trueなら (出力, 各headのattention重み) を返します。
        """
        cache = self._forward_with_cache(inputs, causal=causal)
        if return_attention:
            return cache.output, cache.attention_weights
        return cache.output
