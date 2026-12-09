"""Transformer Blockを使う小型の次文字予測モデル。

Embedding + Positional Encoding + Causal Transformer Block + Softmax head。
Phase 9では出力分類ヘッドを交差エントロピーで学習します。
Transformer内部（Embedding/Attention/FFN）は初期化後固定です。
"""
from __future__ import annotations

import math
import random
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
    ) -> None:
        if vocabulary_size < 2:
            raise ValueError("vocabulary_size must be at least 2")
        if context_size <= 0 or model_dimension <= 0:
            raise ValueError("context_size and model_dimension must be positive")
        if model_dimension % num_heads:
            raise ValueError("model_dimension must be divisible by num_heads")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        self.vocabulary_size = vocabulary_size
        self.context_size = context_size
        self.model_dimension = model_dimension
        self.learning_rate = learning_rate
        self._rng = random.Random(seed)

        embedding_scale = 1.0 / math.sqrt(model_dimension)
        self.embeddings = [
            [self._rng.uniform(-embedding_scale, embedding_scale) for _ in range(model_dimension)]
            for _ in range(vocabulary_size)
        ]
        self.block = TransformerBlock(
            model_dimension=model_dimension,
            num_heads=num_heads,
            feed_forward_dimension=feed_forward_dimension,
            seed=seed + 1,
        )

        output_scale = 1.0 / math.sqrt(model_dimension)
        self.output_weights = [
            [self._rng.uniform(-output_scale, output_scale) for _ in range(model_dimension)]
            for _ in range(vocabulary_size)
        ]
        self.output_biases = [0.0] * vocabulary_size
        self.position_vectors = positional_encoding(context_size, model_dimension)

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
        encoded = self.block.forward(embedded, causal=True)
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

    def train(
        self,
        samples: Iterable[tuple[Sequence[int], int]],
        epochs: int = 100,
        learning_rate: float | None = None,
    ) -> list[float]:
        """Embedding・Transformer Block・出力ヘッドをSGDでend-to-end学習します。"""
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        rate = self.learning_rate if learning_rate is None else learning_rate
        if rate <= 0:
            raise ValueError("learning_rate must be positive")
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
        for _ in range(epochs):
            self._rng.shuffle(data)
            total_loss = 0.0
            for context, target in data:
                embedded = [
                    [self.embeddings[token_id][d] + self.position_vectors[position][d]
                     for d in range(self.model_dimension)]
                    for position, token_id in enumerate(context)
                ]
                encoded = self.block.forward(embedded, causal=True)
                features = encoded[-1]
                probabilities = self._probabilities_from_features(features)
                total_loss -= math.log(max(probabilities[target], 1e-12))

                # Softmax + cross-entropy derivative.
                d_features = [0.0] * self.model_dimension
                for token_id, probability in enumerate(probabilities):
                    delta = probability - (1.0 if token_id == target else 0.0)
                    for d in range(self.model_dimension):
                        d_features[d] += self.output_weights[token_id][d] * delta
                        self.output_weights[token_id][d] -= rate * delta * features[d]
                    self.output_biases[token_id] -= rate * delta

                # Backpropagate through the entire block and update token embeddings.
                input_gradients = self.block.train_last(embedded, d_features, rate, causal=True)
                for position, token_id in enumerate(context):
                    for d in range(self.model_dimension):
                        self.embeddings[token_id][d] -= rate * input_gradients[position][d]

            history.append(total_loss / len(data))
        return history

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


def encode_contexts(
    tokenizer: CharacterTokenizer,
    text: str,
    context_size: int,
) -> list[tuple[list[int], int]]:
    """Tokenizerから次文字予測用サンプルを生成する便利関数。"""
    from .sequence_dataset import create_next_character_samples

    return create_next_character_samples(tokenizer, text, context_size)
