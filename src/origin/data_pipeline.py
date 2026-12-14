"""大きなテキストコーパス向けの軽量データパイプライン。"""
from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TypeAlias

from .tokenizer import TokenizerProtocol

Sample: TypeAlias = tuple[list[int], int]


def normalize_text_document(document: str) -> str:
    """Apply the canonical whitespace and control-character normalization."""
    if not isinstance(document, str):
        raise TypeError("documents must contain only strings")
    normalized = document.replace("\r\n", "\n").replace("\r", "\n")
    normalized = "".join(
        character for character in normalized
        if character in "\n\t" or ord(character) >= 32
    )
    return "\n".join(line.strip() for line in normalized.split("\n")).strip()


def clean_text_documents(
    documents: Iterable[str],
    min_characters: int = 2,
    deduplicate: bool = True,
) -> list[str]:
    """空行・制御文字・重複文書を整理し、利用可能な文書だけを返す。"""
    if not isinstance(min_characters, int) or isinstance(min_characters, bool) or min_characters < 1:
        raise ValueError("min_characters must be a positive integer")
    cleaned: list[str] = []
    seen: set[str] = set()
    for document in documents:
        normalized = normalize_text_document(document)
        if len(normalized) < min_characters:
            continue
        key = normalized.casefold()
        if deduplicate and key in seen:
            continue
        seen.add(key)
        cleaned.append(normalized)
    return cleaned


def split_document_corpus(
    documents: Sequence[str],
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
) -> tuple[list[str], list[str], list[str]]:
    """文書単位で分割し、同じ文書が複数splitへ混入するのを防ぐ。"""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0 and 1")
    if train_ratio + validation_ratio >= 1.0:
        raise ValueError("train_ratio + validation_ratio must be less than 1")
    if len(documents) < 3:
        raise ValueError("at least three documents are required")
    train_end = min(max(1, int(len(documents) * train_ratio)), len(documents) - 2)
    validation_end = min(
        max(train_end + 1, train_end + int(len(documents) * validation_ratio)),
        len(documents) - 1,
    )
    return (
        list(documents[:train_end]),
        list(documents[train_end:validation_end]),
        list(documents[validation_end:]),
    )


def iter_next_character_samples(
    tokenizer: TokenizerProtocol,
    documents: Iterable[str],
    context_size: int,
) -> Iterator[Sample]:
    """文書境界を越えず、次文字予測サンプルを逐次生成する。"""
    if not isinstance(context_size, int) or isinstance(context_size, bool) or context_size <= 0:
        raise ValueError("context_size must be a positive integer")
    for document in documents:
        if not isinstance(document, str):
            raise TypeError("documents must contain only strings")
        token_ids = tokenizer.encode(document)
        for index in range(context_size, len(token_ids)):
            yield token_ids[index - context_size:index], token_ids[index]


class TextBatchLoader:
    """全サンプルを一括保持せず、固定サイズのミニバッチを逐次生成する。

    shuffle_buffer_sizeが0なら元の順序を維持します。正数ならその件数
    だけをメモリに保持するbounded shuffleを行います。
    """

    def __init__(
        self,
        documents: Iterable[str] | Callable[[], Iterable[str]],
        tokenizer: TokenizerProtocol,
        context_size: int,
        batch_size: int,
        shuffle_buffer_size: int = 0,
        seed: int = 42,
    ) -> None:
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if not isinstance(shuffle_buffer_size, int) or isinstance(shuffle_buffer_size, bool) or shuffle_buffer_size < 0:
            raise ValueError("shuffle_buffer_size must be a non-negative integer")
        if not isinstance(context_size, int) or isinstance(context_size, bool) or context_size <= 0:
            raise ValueError("context_size must be a positive integer")

        self.tokenizer = tokenizer
        self.context_size = context_size
        self.batch_size = batch_size
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed

        if callable(documents):
            # A factory is the bounded-memory path: it must return a fresh
            # iterable for every epoch, so the loader can reopen JSONL files.
            self.documents: tuple[str, ...] | None = None
            self._document_factory = documents
            first_source = documents()
            second_source = documents()
            first_iterator = iter(first_source)
            second_iterator = iter(second_source)
            if first_iterator is second_iterator:
                raise ValueError(
                    "document factory must return a fresh iterable each time"
                )
            found_document = False
            found_long_document = False
            try:
                for document in first_iterator:
                    if not isinstance(document, str):
                        raise TypeError("documents must contain only strings")
                    found_document = True
                    if len(document) > context_size:
                        found_long_document = True
                        break
            finally:
                for source in (first_iterator, second_iterator):
                    close = getattr(source, "close", None)
                    if callable(close):
                        close()
            if not found_document:
                raise ValueError("documents must not be empty")
            if not found_long_document:
                raise ValueError("documents must contain text longer than context_size")
        else:
            # Preserve the historical reusable-iterable API. Large files should
            # be passed as a callable factory instead of a one-shot generator.
            self.documents = tuple(documents)
            if not self.documents:
                raise ValueError("documents must not be empty")
            if any(not isinstance(document, str) for document in self.documents):
                raise TypeError("documents must contain only strings")
            if not any(len(document) > context_size for document in self.documents):
                raise ValueError("documents must contain text longer than context_size")
            self._document_factory = lambda: iter(self.documents or ())

    def iter_samples(self) -> Iterator[Sample]:
        """Stream samples from a fresh document iterator."""
        return iter_next_character_samples(
            self.tokenizer, self._document_factory(), self.context_size
        )

    def _iter_shuffled_samples(self) -> Iterator[Sample]:
        rng = random.Random(self.seed)
        buffer: list[Sample] = []
        for sample in self.iter_samples():
            if len(buffer) < self.shuffle_buffer_size:
                buffer.append(sample)
                continue
            index = rng.randrange(len(buffer))
            selected = buffer[index]
            buffer[index] = sample
            yield selected
        rng.shuffle(buffer)
        yield from buffer

    def __iter__(self) -> Iterator[list[Sample]]:
        samples = (
            self._iter_shuffled_samples()
            if self.shuffle_buffer_size else self.iter_samples()
        )
        batch: list[Sample] = []
        for sample in samples:
            batch.append(sample)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def batches(self) -> Iterator[list[Sample]]:
        """後方互換のため、__iter__と同じバッチ列を返す。"""
        yield from self
