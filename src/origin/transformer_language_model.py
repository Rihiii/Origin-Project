"""Transformer Blockを使う小型の次文字予測モデル。

Embedding + Positional Encoding + Causal Transformer Block + Softmax head。
Embedding・Attention・FFN・出力ヘッドを誤差逆伝播で学習します。
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from collections.abc import Iterable, Sequence

from .attention import positional_encoding
from .tokenizer import CharacterTokenizer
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
        if vocabulary_size < 2:
            raise ValueError("vocabulary_size must be at least 2")
        if context_size <= 0 or model_dimension <= 0:
            raise ValueError("context_size and model_dimension must be positive")
        if model_dimension % num_heads:
            raise ValueError("model_dimension must be divisible by num_heads")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")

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

    def _train_one_sample(self, context: Sequence[int], target: int, rate: float) -> float:
        """更新前のモデル状態から1サンプル分の未クリップ勾配を適用する。"""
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
        for token_id, probability in enumerate(probabilities):
            delta = probability - (1.0 if token_id == target else 0.0)
            for d in range(self.model_dimension):
                d_features[d] += self.output_weights[token_id][d] * delta
                self.output_weights[token_id][d] -= rate * delta * features[d]
            self.output_biases[token_id] -= rate * delta

        sequence_gradients = [
            [0.0] * self.model_dimension for _ in range(self.context_size)
        ]
        sequence_gradients[-1] = d_features
        for block_index in reversed(range(self.num_layers)):
            sequence_gradients = self.blocks[block_index].train_sequence(
                layer_inputs[block_index],
                sequence_gradients,
                learning_rate=rate,
                causal=True,
                max_gradient_norm=None,
            )
        for position, token_id in enumerate(context):
            for d in range(self.model_dimension):
                self.embeddings[token_id][d] -= rate * sequence_gradients[position][d]
        return loss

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
    ) -> list[float]:
        """全モデル勾配を平均するミニバッチSGDでend-to-end学習します。

        各ミニバッチのサンプル勾配は同じ更新前パラメータから計算し、
        平均勾配を一度だけモデル全体へ適用します。
        """
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        rate = self.learning_rate if learning_rate is None else learning_rate
        if rate <= 0:
            raise ValueError("learning_rate must be positive")
        if max_gradient_norm is not None and max_gradient_norm <= 0:
            raise ValueError("max_gradient_norm must be positive or None")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        data = [(list(context), target) for context, target in samples]
        if not data:
            raise ValueError("training samples must not be empty")
        for context, target in data:
            self._validate_context(context)
            if not isinstance(target, int) or isinstance(target, bool):
                raise TypeError("target token ID must be an integer")
            if not 0 <= target < self.vocabulary_size:
                raise ValueError("target token ID out of range")

        def accumulate(base, candidate, total):
            if isinstance(base, list):
                for index in range(len(base)):
                    accumulate(base[index], candidate[index], total[index])
            else:
                total[0] += (base - candidate) / rate

        def add_scaled(parameters, gradients, scale):
            for index in range(len(parameters)):
                if isinstance(parameters[index], list):
                    add_scaled(parameters[index], gradients[index], scale)
                else:
                    parameters[index] -= rate * scale * gradients[index][0]

        def squared_norm(value):
            if isinstance(value, list) and len(value) == 1 and not isinstance(value[0], list):
                return value[0] * value[0]
            if isinstance(value, list):
                return sum(squared_norm(item) for item in value)
            return value * value

        def zero_tree(value):
            if isinstance(value, list):
                return [zero_tree(item) for item in value]
            return [0.0]

        history: list[float] = []
        for _ in range(epochs):
            self._rng.shuffle(data)
            total_loss = 0.0
            for batch_start in range(0, len(data), batch_size):
                batch = data[batch_start:batch_start + batch_size]
                base_groups = self._trainable_parameter_groups()
                accumulated = [zero_tree(group) for group in base_groups]
                def clone_tree(value):
                    if isinstance(value, list):
                        return [clone_tree(item) for item in value]
                    return value

                def restore_tree(destination, source):
                    if isinstance(destination, list):
                        for index in range(len(destination)):
                            restore_tree(destination[index], source[index])
                    else:
                        # The parent list owns scalar replacement.
                        return

                def restore_parameters(destination, source):
                    for index in range(len(destination)):
                        if isinstance(destination[index], list):
                            restore_parameters(destination[index], source[index])
                        else:
                            destination[index] = source[index]

                for context, target in batch:
                    # Snapshot only trainable arrays; do not clone the model,
                    # its blocks, RNG, or other Python object graph.
                    snapshot = clone_tree(base_groups)
                    total_loss += self._train_one_sample(context, target, rate)
                    sample_groups = self._trainable_parameter_groups()
                    for base, candidate, total in zip(
                        snapshot, sample_groups, accumulated
                    ):
                        accumulate(base, candidate, total)
                    for destination, source in zip(base_groups, snapshot):
                        restore_parameters(destination, source)

                divisor = float(len(batch))
                for group in accumulated:
                    def divide(tree):
                        if isinstance(tree, list) and len(tree) == 1 and not isinstance(tree[0], list):
                            tree[0] /= divisor
                        elif isinstance(tree, list):
                            for item in tree:
                                divide(item)
                    divide(group)

                norm = math.sqrt(sum(squared_norm(group) for group in accumulated))
                clip_scale = 1.0
                if max_gradient_norm is not None and norm > max_gradient_norm:
                    clip_scale = max_gradient_norm / (norm + 1e-12)

                for parameters, gradients in zip(base_groups, accumulated):
                    add_scaled(parameters, gradients, clip_scale)

            history.append(total_loss / len(data))
        return history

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

    def save_checkpoint(self, path: str | Path, tokenizer: CharacterTokenizer) -> None:
        """モデル全Blockのパラメータと語彙をJSONへ保存します。"""
        if tokenizer.vocabulary_size != self.vocabulary_size:
            raise ValueError("tokenizer vocabulary size does not match the model")
        first_block = self.blocks[0]
        payload = {
            "format": "origin-transformer-checkpoint",
            "version": 2,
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
        }
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> tuple["TransformerLanguageModel", CharacterTokenizer]:
        """version 1の単一Blockとversion 2の複数Block checkpointを復元します。"""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        version = payload.get("version")
        if payload.get("format") != "origin-transformer-checkpoint" or version not in (1, 2):
            raise ValueError("unsupported or invalid ORIGIN checkpoint format")
        config = payload["config"]
        vocabulary = payload["vocabulary"]
        if not isinstance(vocabulary, list) or len(vocabulary) != config["vocabulary_size"]:
            raise ValueError("checkpoint vocabulary does not match its configuration")
        if not vocabulary or vocabulary[0] != "<UNK>":
            raise ValueError("checkpoint vocabulary must begin with <UNK>")
        tokenizer = CharacterTokenizer(["".join(vocabulary[1:])])
        if list(tokenizer.vocabulary) != vocabulary:
            raise ValueError("checkpoint vocabulary is not in canonical tokenizer order")

        num_layers = config.get("num_layers", 1) if version == 2 else 1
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

        def matrix(name, rows, columns, source=params):
            value = source[name]
            if (not isinstance(value, list) or len(value) != rows
                    or any(not isinstance(row, list) or len(row) != columns for row in value)):
                raise ValueError(f"invalid checkpoint parameter shape: {name}")
            return [[float(item) for item in row] for row in value]

        def vector(name, size, source=params):
            value = source[name]
            if not isinstance(value, list) or len(value) != size:
                raise ValueError(f"invalid checkpoint parameter shape: {name}")
            return [float(item) for item in value]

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

        if "rng_state" in payload:
            model._rng.setstate(cls._nested_tuples(payload["rng_state"]))
        return model, tokenizer

    def generate(
        self,
        seed_context: Sequence[int],
        length: int = 40,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> list[int]:
        """自己回帰的に次文字を生成します。"""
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


def matrix_from_payload(value, index, rows, columns, name):
    if (not isinstance(value, list) or len(value) <= index
            or not isinstance(value[index], list) or len(value[index]) != rows
            or any(not isinstance(row, list) or len(row) != columns for row in value[index])):
        raise ValueError(f"invalid checkpoint parameter shape: {name}")
    return [[float(item) for item in row] for row in value[index]]


def encode_contexts(
    tokenizer: CharacterTokenizer,
    text: str,
    context_size: int,
) -> list[tuple[list[int], int]]:
    """Tokenizerから次文字予測用サンプルを生成する便利関数。"""
    from .sequence_dataset import create_next_character_samples

    return create_next_character_samples(tokenizer, text, context_size)
