"""Transformer Blockを使う小型の次文字予測モデル。

Embedding + Positional Encoding + Causal Transformer Block + Softmax head。
Embedding・Attention・FFN・出力ヘッドを誤差逆伝播で学習します。
"""
from __future__ import annotations

import codecs
import copy
import hashlib
import hmac
import json
import math
import os
import random
import tempfile
from pathlib import Path
from collections.abc import Callable, Iterable, Sequence

from .attention import positional_encoding
from .tokenizer import CharacterTokenizer, TokenizerProtocol
from .transformer_block import TransformerBlock


class TransformerLanguageModel:
    """固定長コンテキストから次の文字を予測する小型Transformerモデル。"""

    def __init__(
        self,
        vocabulary_size: int,
        context_size: int = 8,
        model_dimension: int = 8,
        num_heads: int = 2,
        feed_forward_dimension: int | None = None,
        learning_rate: float = 0.05,
        seed: int = 42,
        num_layers: int = 1,
    ) -> None:
        integer_dimensions = {
            "vocabulary_size": vocabulary_size,
            "context_size": context_size,
            "model_dimension": model_dimension,
            "num_heads": num_heads,
            "num_layers": num_layers,
        }
        for name, value in integer_dimensions.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer")
        if vocabulary_size < 2:
            raise ValueError("vocabulary_size must be at least 2")
        if context_size <= 0 or model_dimension <= 0 or num_heads <= 0 or num_layers <= 0:
            raise ValueError("model dimensions, num_heads and num_layers must be positive")
        if model_dimension % num_heads:
            raise ValueError("model_dimension must be divisible by num_heads")
        if feed_forward_dimension is not None and (
            not isinstance(feed_forward_dimension, int)
            or isinstance(feed_forward_dimension, bool)
            or feed_forward_dimension <= 0
        ):
            raise ValueError("feed_forward_dimension must be a positive integer or None")
        if (
            not isinstance(learning_rate, (int, float))
            or isinstance(learning_rate, bool)
            or not math.isfinite(float(learning_rate))
            or learning_rate <= 0
        ):
            raise ValueError("learning_rate must be finite and positive")

        self.vocabulary_size = vocabulary_size
        self.context_size = context_size
        self.model_dimension = model_dimension
        self.learning_rate = learning_rate
        self.num_layers = num_layers
        self._rng = random.Random(seed)

        embedding_scale = 1.0 / math.sqrt(model_dimension)
        self.embeddings = [
            [self._rng.uniform(-embedding_scale, embedding_scale) for _ in range(model_dimension)]
            for _ in range(vocabulary_size)
        ]
        self.blocks = [
            TransformerBlock(
                model_dimension=model_dimension,
                num_heads=num_heads,
                feed_forward_dimension=feed_forward_dimension,
                seed=seed + 1 + layer_index * 1009,
            )
            for layer_index in range(num_layers)
        ]

        output_scale = 1.0 / math.sqrt(model_dimension)
        self.output_weights = [
            [self._rng.uniform(-output_scale, output_scale) for _ in range(model_dimension)]
            for _ in range(vocabulary_size)
        ]
        self.output_biases = [0.0] * vocabulary_size
        self.position_vectors = positional_encoding(context_size, model_dimension)
        self._optimizer_name: str | None = None
        self._adam_state: dict | None = None
        self.training_history: list[dict] = []
        self.training_metadata: dict = {}

    def resize_vocabulary(self, new_size: int) -> None:
        """Append randomly initialized token rows; existing token IDs stay unchanged.

        Adam moments are reset because their tensor shapes no longer match. Save a
        new checkpoint after resizing; the original checkpoint remains untouched.
        """
        if not isinstance(new_size, int) or isinstance(new_size, bool) or new_size < self.vocabulary_size:
            raise ValueError("new vocabulary size must be an integer no smaller than the current size")
        if new_size == self.vocabulary_size:
            return
        scale = 1.0 / math.sqrt(self.model_dimension)
        for _ in range(new_size - self.vocabulary_size):
            self.embeddings.append([
                self._rng.uniform(-scale, scale) for _ in range(self.model_dimension)
            ])
            self.output_weights.append([
                self._rng.uniform(-scale, scale) for _ in range(self.model_dimension)
            ])
            self.output_biases.append(0.0)
        self.vocabulary_size = new_size
        self._optimizer_name = None
        self._adam_state = None

    @property
    def block(self) -> TransformerBlock:
        """後方互換用。従来の単一Block APIでは先頭Blockを返します。"""
        return self.blocks[0]

    def _validate_context(self, context: Sequence[int]) -> None:
        if len(context) != self.context_size:
            raise ValueError(f"context must contain exactly {self.context_size} token IDs")
        for token_id in context:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError("token IDs must be integers")
            if not 0 <= token_id < self.vocabulary_size:
                raise ValueError(f"token ID out of range: {token_id}")

    def _features(self, context: Sequence[int]) -> list[float]:
        self._validate_context(context)
        embedded = [
            [self.embeddings[token_id][d] + self.position_vectors[position][d]
             for d in range(self.model_dimension)]
            for position, token_id in enumerate(context)
        ]
        encoded = embedded
        for block in self.blocks:
            encoded = block.forward(encoded, causal=True)
        return encoded[-1]

    def _probabilities_from_features(self, features: Sequence[float]) -> list[float]:
        logits = [
            sum(self.output_weights[token][d] * features[d] for d in range(self.model_dimension))
            + self.output_biases[token]
            for token in range(self.vocabulary_size)
        ]
        maximum = max(logits)
        exponentials = [math.exp(value - maximum) for value in logits]
        total = sum(exponentials)
        return [value / total for value in exponentials]

    def predict_proba(self, context: Sequence[int]) -> list[float]:
        """次文字の各語彙確率を返します。"""
        return self._probabilities_from_features(self._features(context))

    def predict_next(self, context: Sequence[int]) -> int:
        probabilities = self.predict_proba(context)
        return max(range(self.vocabulary_size), key=probabilities.__getitem__)

    def evaluate_loss(self, samples: Iterable[tuple[Sequence[int], int]]) -> float:
        """交差エントロピー損失を評価します（重み更新なし）。"""
        data = [(list(context), target) for context, target in samples]
        if not data:
            raise ValueError("evaluation samples must not be empty")
        total = 0.0
        for context, target in data:
            if not isinstance(target, int) or isinstance(target, bool):
                raise TypeError("target token ID must be an integer")
            if not 0 <= target < self.vocabulary_size:
                raise ValueError("target token ID out of range")
            probabilities = self.predict_proba(context)
            total -= math.log(max(probabilities[target], 1e-12))
        return total / len(data)

    def evaluate(self, samples: Iterable[tuple[Sequence[int], int]]) -> dict[str, float | int]:
        """損失・正解率・サンプル数を重み更新なしで評価します。"""
        data = [(list(context), target) for context, target in samples]
        if not data:
            raise ValueError("evaluation samples must not be empty")
        total_loss = 0.0
        correct = 0
        for context, target in data:
            self._validate_context(context)
            if not isinstance(target, int) or isinstance(target, bool):
                raise TypeError("target token ID must be an integer")
            if not 0 <= target < self.vocabulary_size:
                raise ValueError("target token ID out of range")
            probabilities = self.predict_proba(context)
            total_loss -= math.log(max(probabilities[target], 1e-12))
            if max(range(self.vocabulary_size), key=probabilities.__getitem__) == target:
                correct += 1
        count = len(data)
        return {
            "loss": total_loss / count,
            "accuracy": correct / count,
            "correct": correct,
            "samples": count,
        }

    def _compute_one_sample_gradients(
        self, context: Sequence[int], target: int
    ) -> tuple[float, list]:
        """重みを変更せず、1サンプル分の全モデル勾配を返す。"""
        embedded = [
            [self.embeddings[token_id][d] + self.position_vectors[position][d]
             for d in range(self.model_dimension)]
            for position, token_id in enumerate(context)
        ]
        layer_inputs = [embedded]
        encoded = embedded
        for block in self.blocks:
            encoded = block.forward(encoded, causal=True)
            layer_inputs.append(encoded)

        features = encoded[-1]
        probabilities = self._probabilities_from_features(features)
        loss = -math.log(max(probabilities[target], 1e-12))
        d_features = [0.0] * self.model_dimension
        output_weight_gradients = [
            [0.0] * self.model_dimension for _ in range(self.vocabulary_size)
        ]
        output_bias_gradients = [0.0] * self.vocabulary_size
        for token_id, probability in enumerate(probabilities):
            delta = probability - (1.0 if token_id == target else 0.0)
            output_bias_gradients[token_id] = delta
            for d in range(self.model_dimension):
                d_features[d] += self.output_weights[token_id][d] * delta
                output_weight_gradients[token_id][d] = delta * features[d]

        sequence_gradients = [
            [0.0] * self.model_dimension for _ in range(self.context_size)
        ]
        sequence_gradients[-1] = d_features
        block_gradients = [None] * self.num_layers
        for block_index in reversed(range(self.num_layers)):
            sequence_gradients, block_gradients[block_index] = (
                self.blocks[block_index].train_sequence(
                    layer_inputs[block_index],
                    sequence_gradients,
                    learning_rate=1.0,
                    causal=True,
                    max_gradient_norm=None,
                    apply_updates=False,
                )
            )

        embedding_gradients = [
            [0.0] * self.model_dimension for _ in range(self.vocabulary_size)
        ]
        for position, token_id in enumerate(context):
            for d in range(self.model_dimension):
                embedding_gradients[token_id][d] += sequence_gradients[position][d]

        groups = [
            embedding_gradients,
            output_weight_gradients,
            output_bias_gradients,
        ]
        for gradients in block_gradients:
            groups.extend(gradients.values())
        return loss, groups

    def _trainable_parameter_groups(self) -> list:
        """モデル全体の更新対象を、再帰処理可能なリストとして返す。"""
        groups = [self.embeddings, self.output_weights, self.output_biases]
        for block in self.blocks:
            groups.extend(self._block_parameters(block).values())
        return groups

    def train(
        self,
        samples: Iterable[tuple[Sequence[int], int]],
        epochs: int = 100,
        learning_rate: float | None = None,
        max_gradient_norm: float | None = 1.0,
        batch_size: int = 1,
        optimizer: str = "sgd",
        lr_schedule: str = "constant",
        warmup_steps: int = 0,
    ) -> list[float]:
        """Gradient Bufferを使ったSGDまたはAdamによるミニバッチ学習。"""
        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        rate = self.learning_rate if learning_rate is None else learning_rate
        if (
            not isinstance(rate, (int, float))
            or isinstance(rate, bool)
            or not math.isfinite(float(rate))
            or rate <= 0
        ):
            raise ValueError("learning_rate must be finite and positive")
        if max_gradient_norm is not None and (
            not isinstance(max_gradient_norm, (int, float))
            or isinstance(max_gradient_norm, bool)
            or not math.isfinite(float(max_gradient_norm))
            or max_gradient_norm <= 0
        ):
            raise ValueError("max_gradient_norm must be finite and positive or None")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if optimizer not in ("sgd", "adam"):
            raise ValueError("optimizer must be 'sgd' or 'adam'")
        if lr_schedule not in ("constant", "linear"):
            raise ValueError("lr_schedule must be 'constant' or 'linear'")
        if not isinstance(warmup_steps, int) or isinstance(warmup_steps, bool) or warmup_steps < 0:
            raise ValueError("warmup_steps must be a non-negative integer")
        if lr_schedule == "constant" and warmup_steps:
            raise ValueError("warmup_steps requires lr_schedule='linear'")
        data = [(list(context), target) for context, target in samples]
        if not data:
            raise ValueError("training samples must not be empty")
        for context, target in data:
            self._validate_context(context)
            if not isinstance(target, int) or isinstance(target, bool):
                raise TypeError("target token ID must be an integer")
            if not 0 <= target < self.vocabulary_size:
                raise ValueError("target token ID out of range")

        def zero_tree(value):
            if isinstance(value, list):
                return [zero_tree(item) for item in value]
            return 0.0

        def add_values(total, gradient):
            if isinstance(total, list):
                for index in range(len(total)):
                    if isinstance(total[index], list):
                        add_values(total[index], gradient[index])
                    else:
                        total[index] += gradient[index]

        def divide_tree(tree, divisor):
            if isinstance(tree, list):
                for index in range(len(tree)):
                    if isinstance(tree[index], list):
                        divide_tree(tree[index], divisor)
                    else:
                        tree[index] /= divisor

        def sum_squares(tree):
            if isinstance(tree, list):
                return sum(sum_squares(item) for item in tree)
            return tree * tree

        step_rate = rate
        def apply_gradient(parameters, gradients, scale):
            if isinstance(parameters, list):
                for index in range(len(parameters)):
                    if isinstance(parameters[index], list):
                        apply_gradient(parameters[index], gradients[index], scale)
                    else:
                        parameters[index] -= step_rate * scale * gradients[index]

        parameter_groups = self._trainable_parameter_groups()
        if optimizer != self._optimizer_name:
            self._optimizer_name = optimizer
            self._adam_state = None
        if optimizer == "adam" and self._adam_state is None:
            self._adam_state = {
                "step": 0,
                "first_moments": [zero_tree(group) for group in parameter_groups],
                "second_moments": [zero_tree(group) for group in parameter_groups],
                "beta1": 0.9,
                "beta2": 0.999,
                "epsilon": 1e-8,
            }

        batches_per_epoch = math.ceil(len(data) / batch_size)
        total_steps = epochs * batches_per_epoch
        history: list[float] = []
        for _ in range(epochs):
            self._rng.shuffle(data)
            total_loss = 0.0
            for batch_start in range(0, len(data), batch_size):
                batch = data[batch_start:batch_start + batch_size]
                gradient_buffer = [zero_tree(group) for group in parameter_groups]
                for context, target in batch:
                    loss, sample_gradients = self._compute_one_sample_gradients(
                        context, target
                    )
                    total_loss += loss
                    for buffer, gradient in zip(gradient_buffer, sample_gradients):
                        add_values(buffer, gradient)

                divisor = float(len(batch))
                for buffer in gradient_buffer:
                    divide_tree(buffer, divisor)

                gradient_norm = math.sqrt(
                    sum(sum_squares(buffer) for buffer in gradient_buffer)
                )
                clip_scale = 1.0
                if max_gradient_norm is not None and gradient_norm > max_gradient_norm:
                    clip_scale = max_gradient_norm / (gradient_norm + 1e-12)

                step = 1
                current_rate = rate
                if lr_schedule == "linear":
                    completed = (len(history) * batches_per_epoch
                                 + batch_start // batch_size + 1)
                    if warmup_steps and completed <= warmup_steps:
                        current_rate = rate * completed / warmup_steps
                    else:
                        decay_steps = max(1, total_steps - warmup_steps)
                        progress = min(1.0, max(
                            0.0, (completed - warmup_steps) / decay_steps
                        ))
                        current_rate = rate * (1.0 - progress)

                if optimizer == "sgd":
                    step_rate = current_rate
                    for parameters, gradients in zip(parameter_groups, gradient_buffer):
                        apply_gradient(parameters, gradients, clip_scale)
                else:
                    state = self._adam_state
                    state["step"] += 1
                    step = state["step"]
                    beta1, beta2 = state["beta1"], state["beta2"]
                    for parameters, gradients, first, second in zip(
                        parameter_groups, gradient_buffer,
                        state["first_moments"], state["second_moments"],
                    ):
                        def adam_update(p, g, m, v):
                            if isinstance(p, list):
                                for index in range(len(p)):
                                    if isinstance(p[index], list):
                                        adam_update(p[index], g[index], m[index], v[index])
                                    else:
                                        grad = g[index] * clip_scale
                                        m[index] = beta1 * m[index] + (1.0 - beta1) * grad
                                        v[index] = beta2 * v[index] + (1.0 - beta2) * grad * grad
                                        m_hat = m[index] / (1.0 - beta1 ** step)
                                        v_hat = v[index] / (1.0 - beta2 ** step)
                                        p[index] -= current_rate * m_hat / (math.sqrt(v_hat) + state["epsilon"])
                        adam_update(parameters, gradients, first, second)

            history.append(total_loss / len(data))
        return history

    def train_streaming(
        self,
        batches: Iterable[Sequence[tuple[Sequence[int], int]]],
        epochs: int = 1,
        learning_rate: float | None = None,
        optimizer: str = "adam",
        max_gradient_norm: float | None = 1.0,
    ) -> list[float]:
        """再反復可能なバッチIterableを使い、全サンプルを一括保持せず学習する。

        各バッチを独立した更新単位として処理します。データ順の混合が必要な
        場合はTextBatchLoaderのbounded shuffleを利用してください。
        """
        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        if iter(batches) is batches:
            raise ValueError("batches must be re-iterable; pass a TextBatchLoader, not a generator")
        losses: list[float] = []
        for _ in range(epochs):
            total_loss = 0.0
            total_samples = 0
            for batch in batches:
                batch_data = list(batch)
                if not batch_data:
                    continue
                batch_losses = self.train(
                    batch_data,
                    epochs=1,
                    learning_rate=learning_rate,
                    max_gradient_norm=max_gradient_norm,
                    batch_size=len(batch_data),
                    optimizer=optimizer,
                )
                total_loss += batch_losses[-1] * len(batch_data)
                total_samples += len(batch_data)
            if total_samples == 0:
                raise ValueError("streaming batches must not be empty")
            losses.append(total_loss / total_samples)
        return losses

    def fit(
        self,
        train_samples: Iterable[tuple[Sequence[int], int]],
        validation_samples: Iterable[tuple[Sequence[int], int]],
        epochs: int = 100,
        learning_rate: float | None = None,
        batch_size: int = 1,
        optimizer: str = "adam",
        max_gradient_norm: float | None = 1.0,
        plateau_patience: int | None = 5,
        plateau_factor: float = 0.5,
        min_learning_rate: float = 1e-5,
        early_stopping_patience: int | None = 10,
        min_delta: float = 0.0,
        restore_best: bool = True,
        history_path: str | Path | None = None,
    ) -> list[dict]:
        """Validation Lossを監視しながら学習し、必要に応じてLR低下・早期終了する。"""
        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        rate = self.learning_rate if learning_rate is None else learning_rate
        if (
            not isinstance(rate, (int, float))
            or isinstance(rate, bool)
            or not math.isfinite(float(rate))
            or rate <= 0
        ):
            raise ValueError("learning_rate must be finite and positive")
        if plateau_patience is not None and (
            not isinstance(plateau_patience, int) or isinstance(plateau_patience, bool)
            or plateau_patience <= 0
        ):
            raise ValueError("plateau_patience must be a positive integer or None")
        if early_stopping_patience is not None and (
            not isinstance(early_stopping_patience, int)
            or isinstance(early_stopping_patience, bool)
            or early_stopping_patience <= 0
        ):
            raise ValueError("early_stopping_patience must be a positive integer or None")
        if (
            not isinstance(plateau_factor, (int, float))
            or isinstance(plateau_factor, bool)
            or not math.isfinite(float(plateau_factor))
            or not 0.0 < plateau_factor < 1.0
        ):
            raise ValueError("plateau_factor must be finite and between 0 and 1")
        if (
            not isinstance(min_learning_rate, (int, float))
            or isinstance(min_learning_rate, bool)
            or not math.isfinite(float(min_learning_rate))
            or min_learning_rate <= 0
            or min_learning_rate > rate
        ):
            raise ValueError("min_learning_rate must be finite, positive and no greater than learning_rate")
        if (
            not isinstance(min_delta, (int, float))
            or isinstance(min_delta, bool)
            or not math.isfinite(float(min_delta))
            or min_delta < 0
        ):
            raise ValueError("min_delta must be finite and non-negative")
        if max_gradient_norm is not None and (
            not isinstance(max_gradient_norm, (int, float))
            or isinstance(max_gradient_norm, bool)
            or not math.isfinite(float(max_gradient_norm))
            or max_gradient_norm <= 0
        ):
            raise ValueError("max_gradient_norm must be finite and positive or None")
        if not isinstance(restore_best, bool):
            raise TypeError("restore_best must be a boolean")

        training_data = [(list(context), target) for context, target in train_samples]
        validation_data = [(list(context), target) for context, target in validation_samples]
        if not training_data:
            raise ValueError("training samples must not be empty")
        if not validation_data:
            raise ValueError("validation samples must not be empty")
        # Validate both datasets before the first parameter update.
        for context, target in training_data + validation_data:
            self._validate_context(context)
            if not isinstance(target, int) or isinstance(target, bool):
                raise TypeError("target token ID must be an integer")
            if not 0 <= target < self.vocabulary_size:
                raise ValueError("target token ID out of range")

        parameter_groups = self._trainable_parameter_groups()
        current_rate = rate
        best_loss = math.inf
        best_parameters = None
        best_adam_state = None
        no_improvement = 0
        no_plateau_improvement = 0
        self.training_history = []

        for epoch in range(1, epochs + 1):
            train_losses = self.train(
                training_data,
                epochs=1,
                learning_rate=current_rate,
                max_gradient_norm=max_gradient_norm,
                batch_size=batch_size,
                optimizer=optimizer,
            )
            train_loss = train_losses[-1]
            validation_metrics = self.evaluate(validation_data)
            validation_loss = float(validation_metrics["loss"])
            improved = validation_loss < best_loss - min_delta

            if improved:
                best_loss = validation_loss
                no_improvement = 0
                no_plateau_improvement = 0
                best_parameters = copy.deepcopy(parameter_groups)
                best_adam_state = copy.deepcopy(self._adam_state)
            else:
                no_improvement += 1
                no_plateau_improvement += 1

            epoch_learning_rate = current_rate
            if (
                plateau_patience is not None
                and no_plateau_improvement >= plateau_patience
                and current_rate > min_learning_rate
            ):
                current_rate = max(min_learning_rate, current_rate * plateau_factor)
                no_plateau_improvement = 0

            self.training_history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_metrics["accuracy"],
                "learning_rate": epoch_learning_rate,
                "optimizer_step": (
                    self._adam_state["step"] if self._adam_state is not None else None
                ),
                "best_validation_loss": best_loss,
            })

            if (
                early_stopping_patience is not None
                and no_improvement >= early_stopping_patience
            ):
                break

        if restore_best and best_parameters is not None:
            def restore_tree(destination, source):
                if isinstance(destination, list):
                    for index in range(len(destination)):
                        if isinstance(destination[index], list):
                            restore_tree(destination[index], source[index])
                        else:
                            destination[index] = source[index]

            for destination, source in zip(parameter_groups, best_parameters):
                restore_tree(destination, source)
            if optimizer == "adam":
                self._adam_state = best_adam_state

        if history_path is not None:
            destination = Path(history_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                json.dumps(self.training_history, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return copy.deepcopy(self.training_history)

    @staticmethod
    def _nested_lists(value):
        if isinstance(value, tuple):
            return [TransformerLanguageModel._nested_lists(item) for item in value]
        if isinstance(value, list):
            return [TransformerLanguageModel._nested_lists(item) for item in value]
        return value

    @staticmethod
    def _nested_tuples(value):
        if isinstance(value, list):
            return tuple(TransformerLanguageModel._nested_tuples(item) for item in value)
        return value

    @staticmethod
    def _block_parameters(block: TransformerBlock) -> dict:
        attention = block.attention
        return {
            "attention_query": attention.query_weights,
            "attention_key": attention.key_weights,
            "attention_value": attention.value_weights,
            "attention_output": attention.output_weights,
            "feed_forward_in": block.feed_forward_in,
            "feed_forward_in_bias": block.feed_forward_in_bias,
            "feed_forward_out": block.feed_forward_out,
            "feed_forward_out_bias": block.feed_forward_out_bias,
            "attention_gamma": block.attention_gamma,
            "attention_beta": block.attention_beta,
            "ffn_gamma": block.ffn_gamma,
            "ffn_beta": block.ffn_beta,
        }

    @staticmethod
    def _checkpoint_digest(payload: dict) -> str:
        """Return a deterministic checksum for a checkpoint payload without integrity."""
        canonical = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def save_checkpoint(self, path: str | Path, tokenizer: TokenizerProtocol) -> None:
        """モデル全Blockを整合性付きJSONへ原子的に保存します。"""
        if tokenizer.vocabulary_size != self.vocabulary_size:
            raise ValueError("tokenizer vocabulary size does not match the model")
        first_block = self.blocks[0]
        payload = {
            "format": "origin-transformer-checkpoint",
            "version": 7,
            "tokenizer": tokenizer.to_dict(),
            "config": {
                "vocabulary_size": self.vocabulary_size,
                "context_size": self.context_size,
                "model_dimension": self.model_dimension,
                "num_heads": first_block.attention.num_heads,
                "feed_forward_dimension": first_block.feed_forward_dimension,
                "learning_rate": self.learning_rate,
                "num_layers": self.num_layers,
            },
            "vocabulary": list(tokenizer.vocabulary),
            "parameters": {
                "embeddings": self.embeddings,
                "output_weights": self.output_weights,
                "output_biases": self.output_biases,
                "blocks": [self._block_parameters(block) for block in self.blocks],
            },
            "rng_state": self._nested_lists(self._rng.getstate()),
            "training_state": {
                "optimizer_name": self._optimizer_name,
                "adam_state": self._nested_lists(self._adam_state),
            },
            "training_history": copy.deepcopy(self.training_history),
            "training_metadata": copy.deepcopy(self.training_metadata),
        }
        payload["integrity"] = {
            "algorithm": "sha256",
            "digest": self._checkpoint_digest(payload),
        }

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(
            payload, ensure_ascii=False, indent=2, allow_nan=False
        )
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                handle.write(serialized)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, destination)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> tuple["TransformerLanguageModel", TokenizerProtocol]:
        """旧形式も読み込み、v6以降ではチェックサムを検証して復元します。"""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("checkpoint payload must be a JSON object")
        version = payload.get("version")
        if payload.get("format") != "origin-transformer-checkpoint" or version not in (1, 2, 3, 4, 5, 6, 7):
            raise ValueError("unsupported or invalid ORIGIN checkpoint format")
        if version >= 6:
            integrity = payload.get("integrity")
            if (
                not isinstance(integrity, dict)
                or integrity.get("algorithm") != "sha256"
                or not isinstance(integrity.get("digest"), str)
            ):
                raise ValueError("checkpoint integrity metadata is missing or unsupported")
            unsigned_payload = dict(payload)
            unsigned_payload.pop("integrity", None)
            try:
                actual_digest = cls._checkpoint_digest(unsigned_payload)
            except (TypeError, ValueError) as error:
                raise ValueError("checkpoint payload contains invalid values") from error
            if not hmac.compare_digest(actual_digest, integrity["digest"]):
                raise ValueError("checkpoint integrity verification failed")
            history = payload.get("training_history")
            if not isinstance(history, list) or any(
                not isinstance(entry, dict) for entry in history
            ):
                raise ValueError("checkpoint training history is invalid")
            if version >= 7 and not isinstance(payload.get("training_metadata"), dict):
                raise ValueError("checkpoint training metadata is invalid")
        config = payload.get("config")
        if not isinstance(config, dict):
            raise ValueError("checkpoint configuration is invalid")
        vocabulary = payload.get("vocabulary")
        if not isinstance(vocabulary, list) or len(vocabulary) != config["vocabulary_size"]:
            raise ValueError("checkpoint vocabulary does not match its configuration")
        if not vocabulary or vocabulary[0] != "<UNK>":
            raise ValueError("checkpoint vocabulary must begin with <UNK>")
        if version >= 4:
            tokenizer_payload = payload.get("tokenizer")
            if not isinstance(tokenizer_payload, dict):
                raise ValueError("checkpoint tokenizer payload is missing")
            if tokenizer_payload.get("type") == "bpe":
                from .bpe_tokenizer import BPETokenizer
                tokenizer = BPETokenizer.from_dict(tokenizer_payload)
            elif tokenizer_payload.get("type") == "character":
                tokenizer = CharacterTokenizer.from_dict(tokenizer_payload)
            elif tokenizer_payload.get("type") == "byte_bpe":
                from .byte_bpe_tokenizer import ByteBPETokenizer
                tokenizer = ByteBPETokenizer.from_dict(tokenizer_payload)
            else:
                raise ValueError("unsupported checkpoint tokenizer type")
        else:
            tokenizer = CharacterTokenizer(["".join(vocabulary[1:])])
            if list(tokenizer.vocabulary) != vocabulary:
                raise ValueError("checkpoint vocabulary is not in canonical tokenizer order")
        if list(tokenizer.vocabulary) != vocabulary:
            raise ValueError("checkpoint tokenizer vocabulary does not match checkpoint vocabulary")

        num_layers = config.get("num_layers", 1) if version >= 2 else 1
        if not isinstance(num_layers, int) or num_layers <= 0:
            raise ValueError("checkpoint num_layers must be a positive integer")
        model = cls(
            vocabulary_size=config["vocabulary_size"],
            context_size=config["context_size"],
            model_dimension=config["model_dimension"],
            num_heads=config["num_heads"],
            feed_forward_dimension=config["feed_forward_dimension"],
            learning_rate=config["learning_rate"],
            num_layers=num_layers,
        )
        params = payload["parameters"]

        def checked_number(value, name):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"invalid checkpoint numeric value: {name}")
            return float(value)

        def matrix(name, rows, columns, source=params):
            value = source[name]
            if (not isinstance(value, list) or len(value) != rows
                    or any(not isinstance(row, list) or len(row) != columns for row in value)):
                raise ValueError(f"invalid checkpoint parameter shape: {name}")
            return [
                [checked_number(item, name) for item in row]
                for row in value
            ]

        def vector(name, size, source=params):
            value = source[name]
            if not isinstance(value, list) or len(value) != size:
                raise ValueError(f"invalid checkpoint parameter shape: {name}")
            return [checked_number(item, name) for item in value]

        dimension = model.model_dimension
        model.embeddings = matrix("embeddings", model.vocabulary_size, dimension)
        model.output_weights = matrix("output_weights", model.vocabulary_size, dimension)
        model.output_biases = vector("output_biases", model.vocabulary_size)

        if version == 1:
            block_payloads = [{
                key: params[legacy_key] for key, legacy_key in (
                    ("attention_query", "attention_query"),
                    ("attention_key", "attention_key"),
                    ("attention_value", "attention_value"),
                    ("attention_output", "attention_output"),
                    ("feed_forward_in", "feed_forward_in"),
                    ("feed_forward_in_bias", "feed_forward_in_bias"),
                    ("feed_forward_out", "feed_forward_out"),
                    ("feed_forward_out_bias", "feed_forward_out_bias"),
                    ("attention_gamma", "attention_gamma"),
                    ("attention_beta", "attention_beta"),
                    ("ffn_gamma", "ffn_gamma"),
                    ("ffn_beta", "ffn_beta"),
                )
            }]
        else:
            block_payloads = params.get("blocks")
            if not isinstance(block_payloads, list) or len(block_payloads) != num_layers:
                raise ValueError("checkpoint block count does not match num_layers")

        for block, block_params in zip(model.blocks, block_payloads):
            heads = block.attention.num_heads
            head_dimension = block.attention.head_dimension
            hidden = block.feed_forward_dimension
            block.attention.query_weights = [
                matrix_from_payload(block_params["attention_query"], h, dimension, head_dimension, "attention_query")
                for h in range(heads)
            ]
            block.attention.key_weights = [
                matrix_from_payload(block_params["attention_key"], h, dimension, head_dimension, "attention_key")
                for h in range(heads)
            ]
            block.attention.value_weights = [
                matrix_from_payload(block_params["attention_value"], h, dimension, head_dimension, "attention_value")
                for h in range(heads)
            ]
            block.attention.output_weights = matrix("attention_output", dimension, dimension, block_params)
            block.feed_forward_in = matrix("feed_forward_in", dimension, hidden, block_params)
            block.feed_forward_in_bias = vector("feed_forward_in_bias", hidden, block_params)
            block.feed_forward_out = matrix("feed_forward_out", hidden, dimension, block_params)
            block.feed_forward_out_bias = vector("feed_forward_out_bias", dimension, block_params)
            block.attention_gamma = vector("attention_gamma", dimension, block_params)
            block.attention_beta = vector("attention_beta", dimension, block_params)
            block.ffn_gamma = vector("ffn_gamma", dimension, block_params)
            block.ffn_beta = vector("ffn_beta", dimension, block_params)

        if version >= 3 and "training_state" in payload:
            training_state = payload["training_state"]
            if not isinstance(training_state, dict):
                raise ValueError("checkpoint training state is invalid")
            optimizer_name = training_state.get("optimizer_name")
            if optimizer_name not in (None, "sgd", "adam"):
                raise ValueError("invalid checkpoint optimizer name")
            model._optimizer_name = optimizer_name
            adam_state = training_state.get("adam_state")
            if adam_state is not None:
                if optimizer_name != "adam" or not isinstance(adam_state, dict):
                    raise ValueError("invalid checkpoint Adam state")
                if (
                    not isinstance(adam_state.get("step"), int)
                    or isinstance(adam_state.get("step"), bool)
                    or adam_state["step"] < 0
                ):
                    raise ValueError("invalid checkpoint Adam step")
                parameter_groups = model._trainable_parameter_groups()

                def checked_tree(template, value):
                    if isinstance(template, list):
                        if not isinstance(value, list) or len(value) != len(template):
                            raise ValueError("invalid checkpoint optimizer state shape")
                        return [checked_tree(a, b) for a, b in zip(template, value)]
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                    ):
                        raise ValueError("invalid checkpoint optimizer state value")
                    return float(value)

                if len(adam_state.get("first_moments", [])) != len(parameter_groups):
                    raise ValueError("invalid checkpoint Adam first moments")
                if len(adam_state.get("second_moments", [])) != len(parameter_groups):
                    raise ValueError("invalid checkpoint Adam second moments")
                beta1 = checked_number(adam_state.get("beta1", 0.9), "Adam beta1")
                beta2 = checked_number(adam_state.get("beta2", 0.999), "Adam beta2")
                adam_epsilon = checked_number(adam_state.get("epsilon", 1e-8), "Adam epsilon")
                if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0 or adam_epsilon <= 0.0:
                    raise ValueError("invalid checkpoint Adam hyperparameters")
                model._adam_state = {
                    "step": adam_state["step"],
                    "first_moments": [
                        checked_tree(group, state)
                        for group, state in zip(parameter_groups, adam_state["first_moments"])
                    ],
                    "second_moments": [
                        checked_tree(group, state)
                        for group, state in zip(parameter_groups, adam_state["second_moments"])
                    ],
                    "beta1": beta1,
                    "beta2": beta2,
                    "epsilon": adam_epsilon,
                }

        if "rng_state" in payload:
            model._rng.setstate(cls._nested_tuples(payload["rng_state"]))
        if version >= 6:
            model.training_history = copy.deepcopy(payload["training_history"])
        if version >= 7:
            model.training_metadata = copy.deepcopy(payload["training_metadata"])
        return model, tokenizer

    def generate(
        self,
        seed_context: Sequence[int],
        length: int = 40,
        temperature: float = 0.0,
        seed: int | None = None,
        top_k: int | None = None,
        eos_token_id: int | None = None,
        repetition_penalty: float = 1.0,
        repetition_window: int = 0,
        utf8_token_bytes: Sequence[bytes | None] | None = None,
        utf8_prefix: bytes = b"",
        utf8_final: bool = True,
        on_token: Callable[[str], None] | None = None,
    ) -> list[int]:
        """自己回帰生成。ByteBPEでは任意でUTF-8として有効な出力だけを選択します。"""
        if not isinstance(length, int) or isinstance(length, bool) or length < 0:
            raise ValueError("length must be a non-negative integer")
        if (not isinstance(temperature, (int, float)) or isinstance(temperature, bool)
                or not math.isfinite(temperature) or temperature < 0):
            raise ValueError("temperature must be a finite non-negative number")
        if top_k is not None and (
            not isinstance(top_k, int) or isinstance(top_k, bool)
            or top_k <= 0 or top_k > self.vocabulary_size
        ):
            raise ValueError("top_k must be between 1 and vocabulary_size")
        if eos_token_id is not None and (
            not isinstance(eos_token_id, int) or isinstance(eos_token_id, bool)
            or not 0 <= eos_token_id < self.vocabulary_size
        ):
            raise ValueError("eos_token_id must be a valid vocabulary ID")
        if (not isinstance(repetition_penalty, (int, float))
                or isinstance(repetition_penalty, bool)
                or not math.isfinite(repetition_penalty)
                or repetition_penalty < 1.0):
            raise ValueError("repetition_penalty must be a finite number >= 1")
        if (not isinstance(repetition_window, int)
                or isinstance(repetition_window, bool) or repetition_window < 0):
            raise ValueError("repetition_window must be a non-negative integer")
        if not isinstance(utf8_final, bool):
            raise ValueError("utf8_final must be a boolean")
        if utf8_token_bytes is not None:
            if (not isinstance(utf8_token_bytes, Sequence)
                    or len(utf8_token_bytes) != self.vocabulary_size
                    or any(item is not None and not isinstance(item, bytes)
                           for item in utf8_token_bytes)):
                raise ValueError("utf8_token_bytes must match the vocabulary and contain bytes or None")
            if not isinstance(utf8_prefix, bytes):
                raise TypeError("utf8_prefix must be bytes")
            decoder = codecs.getincrementaldecoder("utf-8")("strict")
            try:
                decoder.decode(utf8_prefix, final=False)
            except UnicodeDecodeError as error:
                raise ValueError("utf8_prefix is not a valid UTF-8 prefix") from error
        else:
            if utf8_prefix:
                raise ValueError("utf8_prefix requires utf8_token_bytes")
            decoder = None

        context = list(seed_context)
        self._validate_context(context)
        rng = random.Random(seed)
        generated: list[int] = []
        for _ in range(length):
            probabilities = self.predict_proba(context)
            adjusted = list(probabilities)
            if repetition_penalty > 1.0 and repetition_window:
                repeated = set(generated[-repetition_window:])
                for token_id in repeated:
                    adjusted[token_id] /= repetition_penalty
            candidates = list(range(self.vocabulary_size))
            if decoder is not None:
                valid_candidates = []
                final_step = utf8_final and len(generated) == length - 1
                decoder_state = decoder.getstate()
                for token_id in candidates:
                    piece = utf8_token_bytes[token_id]
                    if piece is None:
                        # Only EOS may end a UTF-8 stream, and only at a character boundary.
                        if token_id == eos_token_id and not decoder_state[0]:
                            valid_candidates.append(token_id)
                        continue
                    trial = codecs.getincrementaldecoder("utf-8")("strict")
                    trial.setstate(decoder_state)
                    try:
                        trial.decode(piece, final=final_step)
                    except UnicodeDecodeError:
                        continue
                    pending = trial.getstate()[0]
                    if pending and not final_step:
                        lead = pending[0]
                        expected_length = (
                            2 if 0xC2 <= lead <= 0xDF else
                            3 if 0xE0 <= lead <= 0xEF else
                            4 if 0xF0 <= lead <= 0xF4 else 1
                        )
                        bytes_needed = max(0, expected_length - len(pending))
                        remaining_steps = length - len(generated) - 1
                        if remaining_steps < bytes_needed:
                            continue
                    valid_candidates.append(token_id)
                candidates = valid_candidates
                if not candidates:
                    break
            if top_k is not None:
                candidates = sorted(
                    candidates, key=lambda token_id: (-adjusted[token_id], token_id)
                )[:top_k]
            if temperature == 0:
                next_id = max(candidates, key=adjusted.__getitem__)
            else:
                scaled = [
                    math.log(max(adjusted[token_id], 1e-12)) / temperature
                    for token_id in candidates
                ]
                maximum = max(scaled)
                weights = [math.exp(value - maximum) for value in scaled]
                next_id = rng.choices(candidates, weights=weights, k=1)[0]
            generated.append(next_id)
            if eos_token_id is not None and next_id == eos_token_id:
                break
            if decoder is not None:
                piece = utf8_token_bytes[next_id]
                if piece is not None:
                    visible_text = decoder.decode(
                        piece, final=(utf8_final and len(generated) == length)
                    )
                    if visible_text and on_token is not None:
                        on_token(visible_text)
            context = context[1:] + [next_id]
        return generated


def matrix_from_payload(value, index, rows, columns, name):
    if (not isinstance(value, list) or len(value) <= index
            or not isinstance(value[index], list) or len(value[index]) != rows
            or any(not isinstance(row, list) or len(row) != columns for row in value[index])):
        raise ValueError(f"invalid checkpoint parameter shape: {name}")
    result = []
    for row in value[index]:
        converted = []
        for item in row:
            if (
                isinstance(item, bool)
                or not isinstance(item, (int, float))
                or not math.isfinite(item)
            ):
                raise ValueError(f"invalid checkpoint numeric value: {name}")
            converted.append(float(item))
        result.append(converted)
    return result


def encode_contexts(
    tokenizer: CharacterTokenizer,
    text: str,
    context_size: int,
) -> list[tuple[list[int], int]]:
    """Tokenizerから次文字予測用サンプルを生成する便利関数。"""
    from .sequence_dataset import create_next_character_samples

    return create_next_character_samples(tokenizer, text, context_size)
