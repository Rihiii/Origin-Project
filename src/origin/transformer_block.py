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


    def train_last(
        self, inputs: Matrix, output_gradient: Sequence[float], learning_rate: float = 0.01,
        causal: bool = True,
    ) -> list[list[float]]:
        """系列最終位置の損失をBlock全体へ逆伝播し、全パラメータを更新する。

        戻り値は各入力位置に対する勾配。次文字予測の最終位置損失に対応します。
        """
        self._validate(inputs)
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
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
    ) -> list[list[float]]:
        """全系列位置の出力勾配をBlockへ逆伝播し、パラメータを更新する。

        因果Attentionでは位置tの出力は0..tの入力だけに依存するため、
        各位置の勾配を対応するprefix上のtrain_lastへ分解して計算し、
        更新前パラメータを基準に勾配を合算する。戻り値は全入力位置の勾配。
        """
        self._validate(inputs)
        self._validate(output_gradients)
        length = len(inputs)
        if len(output_gradients) != length:
            raise ValueError("output_gradients must match the input sequence length")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if max_gradient_norm is not None and max_gradient_norm <= 0:
            raise ValueError("max_gradient_norm must be positive or None")
        if not causal:
            raise ValueError("train_sequence currently requires causal=True")

        original = copy.deepcopy(self)
        accumulated_inputs = [[0.0] * self.model_dimension for _ in range(length)]
        updated_clones = []
        for position in range(length):
            prefix_gradient = [float(value) for value in output_gradients[position]]
            # A zero output gradient contributes neither parameter nor input
            # gradients. Skipping it avoids a full prefix forward/backward pass.
            if not any(value != 0.0 for value in prefix_gradient):
                continue
            clone = copy.deepcopy(original)
            prefix = [list(row) for row in inputs[:position + 1]]
            input_gradient = clone.train_last(
                prefix, prefix_gradient, learning_rate=1.0, causal=True
            )
            for source_position, row in enumerate(input_gradient):
                for dimension, value in enumerate(row):
                    accumulated_inputs[source_position][dimension] += value
            updated_clones.append(clone)

        # Sum per-position parameter gradients, all measured from identical weights.
        baseline = original

        def get_path(root, path):
            value = root
            for part in path.split("."):
                value = getattr(value, part)
            return value

        parameter_paths = (
            "attention.query_weights", "attention.key_weights",
            "attention.value_weights", "attention.output_weights",
            "feed_forward_in", "feed_forward_in_bias",
            "feed_forward_out", "feed_forward_out_bias",
            "attention_gamma", "attention_beta", "ffn_gamma", "ffn_beta",
        )

        def update_parameter_tree(destination, base_value, trained_values):
            if isinstance(destination, list):
                for index in range(len(destination)):
                    destination[index] = update_parameter_tree(
                        destination[index],
                        base_value[index],
                        [trained[index] for trained in trained_values],
                    )
                return destination
            return base_value - learning_rate * sum(
                base_value - trained for trained in trained_values
            )

        # Calculate the global L2 norm of the summed parameter gradients.
        squared_norm = 0.0
        def accumulate_squared_norm(base_value, trained_values):
            nonlocal squared_norm
            if isinstance(base_value, list):
                for index in range(len(base_value)):
                    accumulate_squared_norm(
                        base_value[index],
                        [trained[index] for trained in trained_values],
                    )
            else:
                gradient = sum(base_value - trained for trained in trained_values)
                squared_norm += gradient * gradient

        for path in parameter_paths:
            accumulate_squared_norm(
                get_path(baseline, path),
                [get_path(clone, path) for clone in updated_clones],
            )
        gradient_norm = math.sqrt(squared_norm)
        clip_scale = 1.0
        if max_gradient_norm is not None and gradient_norm > max_gradient_norm:
            clip_scale = max_gradient_norm / (gradient_norm + 1e-12)

        def apply_clipped_gradient(destination, base_value, trained_values):
            if isinstance(destination, list):
                for index in range(len(destination)):
                    destination[index] = apply_clipped_gradient(
                        destination[index],
                        base_value[index],
                        [trained[index] for trained in trained_values],
                    )
                return destination
            gradient = sum(base_value - trained for trained in trained_values)
            return base_value - learning_rate * clip_scale * gradient

        for path in parameter_paths:
            apply_clipped_gradient(
                get_path(self, path),
                get_path(baseline, path),
                [get_path(clone, path) for clone in updated_clones],
            )

        return accumulated_inputs

    def _forward_with_cache(
        self, inputs: Matrix, causal: bool = False
    ) -> _TransformerForwardCache:
        """系列を一度だけforwardし、逆伝播で必要な中間値を保持する。"""
        self._validate(inputs)
        attention_output, attention_weights = self.attention.forward(inputs, causal=causal)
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
