"""学習コーパスからBPEサブワード語彙を構築するTokenizer。"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable


UNKNOWN_TOKEN = "<UNK>"
UNKNOWN_TEXT = "�"
EOS_TOKEN = "<|end_turn|>"


class BPETokenizer:
    """Unicode文字を初期記号として、頻出ペアを段階的に結合するBPE。"""

    def __init__(
        self,
        texts: Iterable[str],
        vocab_size: int = 1000,
        min_frequency: int = 2,
    ) -> None:
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size < 2:
            raise ValueError("vocab_size must be an integer of at least 2")
        if not isinstance(min_frequency, int) or isinstance(min_frequency, bool) or min_frequency < 1:
            raise ValueError("min_frequency must be a positive integer")

        corpus = list(texts)
        if not corpus:
            raise ValueError("at least one non-empty training text is required")
        if any(not isinstance(text, str) for text in corpus):
            raise TypeError("texts must contain only strings")
        characters = sorted({character for text in corpus for character in text})
        if not characters:
            raise ValueError("at least one non-empty training text is required")
        if vocab_size < len(characters) + 1:
            raise ValueError("vocab_size must fit the unknown token and all base characters")

        self._id_to_token = [UNKNOWN_TOKEN, *characters]
        sequences = [
            [self._token_to_id_base(character) for character in text]
            for text in corpus
        ]
        self._merges: list[tuple[int, int]] = []

        while len(self._id_to_token) < vocab_size:
            pair_counts: Counter[tuple[int, int]] = Counter()
            for sequence in sequences:
                pair_counts.update(
                    (left, right)
                    for left, right in zip(sequence, sequence[1:])
                    if left != 0 and right != 0
                )
            if not pair_counts:
                break
            highest = max(pair_counts.values())
            if highest < min_frequency:
                break
            pair = min(pair for pair, count in pair_counts.items() if count == highest)
            left, right = pair
            new_id = len(self._id_to_token)
            self._id_to_token.append(self._id_to_token[left] + self._id_to_token[right])
            self._merges.append(pair)
            sequences = [self._merge_sequence(sequence, pair, new_id) for sequence in sequences]

        self._special_tokens: list[str] = []
        self._token_to_id = {
            token: token_id for token_id, token in enumerate(self._id_to_token)
        }

    def _token_to_id_base(self, character: str) -> int:
        # Base IDs are stable because the initial vocabulary is sorted.
        return self._base_token_to_id[character]

    @property
    def _base_token_to_id(self) -> dict[str, int]:
        return {token: index for index, token in enumerate(self._id_to_token[:self._base_size])}

    @property
    def _base_size(self) -> int:
        return 1 + sum(1 for token in self._id_to_token[1:] if len(token) == 1)

    @staticmethod
    def _merge_sequence(sequence: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        merged: list[int] = []
        index = 0
        while index < len(sequence):
            if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
                merged.append(new_id)
                index += 2
            else:
                merged.append(sequence[index])
                index += 1
        return merged

    @property
    def vocabulary_size(self) -> int:
        return len(self._id_to_token)

    @property
    def vocabulary(self) -> tuple[str, ...]:
        return tuple(self._id_to_token)

    @property
    def merge_rules(self) -> tuple[tuple[int, int], ...]:
        return tuple(self._merges)

    @property
    def eos_token_id(self) -> int | None:
        return self._token_to_id.get(EOS_TOKEN)

    def add_special_tokens(self, tokens: Iterable[str]) -> int:
        added = 0
        for token in tokens:
            if not isinstance(token, str) or len(token) <= 1:
                raise ValueError("special tokens must be strings longer than one character")
            if token in self._token_to_id:
                if token not in self._special_tokens:
                    raise ValueError("special token conflicts with an existing token")
                continue
            self._token_to_id[token] = len(self._id_to_token)
            self._id_to_token.append(token)
            self._special_tokens.append(token)
            added += 1
        return added

    def _encode_plain(self, text: str) -> list[int]:
        base_ids = self._base_token_to_id
        token_ids = [base_ids.get(character, 0) for character in text]
        for merge_index, pair in enumerate(self._merges):
            token_ids = self._merge_sequence(token_ids, pair, self._base_size + merge_index)
        return token_ids

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not self._special_tokens:
            return self._encode_plain(text)
        result, plain, index = [], [], 0
        specials = sorted(self._special_tokens, key=len, reverse=True)
        while index < len(text):
            special = next((item for item in specials if text.startswith(item, index)), None)
            if special is None:
                plain.append(text[index])
                index += 1
                continue
            if plain:
                result.extend(self._encode_plain("".join(plain)))
                plain = []
            result.append(self._token_to_id[special])
            index += len(special)
        if plain:
            result.extend(self._encode_plain("".join(plain)))
        return result

    def decode(self, token_ids: Iterable[int]) -> str:
        decoded: list[str] = []
        for token_id in token_ids:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError("token IDs must be integers")
            if token_id < 0 or token_id >= self.vocabulary_size:
                raise ValueError(f"token ID out of range: {token_id}")
            token = self._id_to_token[token_id]
            decoded.append(UNKNOWN_TEXT if token == UNKNOWN_TOKEN else token)
        return "".join(decoded)

    def to_dict(self) -> dict:
        """Tokenizer構造をJSON互換データへ変換する。"""
        return {
            "type": "bpe",
            "vocabulary": list(self._id_to_token),
            "merges": [list(pair) for pair in self._merges],
            "special_tokens": list(self._special_tokens),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "BPETokenizer":
        """保存済みBPE語彙とmerge順序からTokenizerを復元する。"""
        if not isinstance(payload, dict) or payload.get("type") != "bpe":
            raise ValueError("invalid BPE tokenizer payload")
        vocabulary = payload.get("vocabulary")
        merges = payload.get("merges")
        if (not isinstance(vocabulary, list) or len(vocabulary) < 2
                or vocabulary[0] != UNKNOWN_TOKEN
                or any(not isinstance(token, str) or not token for token in vocabulary)):
            raise ValueError("invalid BPE vocabulary")
        base_size = 1
        while base_size < len(vocabulary) and len(vocabulary[base_size]) == 1:
            base_size += 1
        special_tokens = payload.get("special_tokens", [])
        if (not isinstance(special_tokens, list)
                or any(not isinstance(token, str) or len(token) <= 1 for token in special_tokens)
                or len(set(special_tokens)) != len(special_tokens)
                or (special_tokens and vocabulary[-len(special_tokens):] != special_tokens)):
            raise ValueError("invalid BPE special tokens")
        merge_vocab_size = len(vocabulary) - len(special_tokens)
        if not isinstance(merges, list) or len(merges) != merge_vocab_size - base_size:
            raise ValueError("BPE merge count does not match vocabulary")
        parsed: list[tuple[int, int]] = []
        for index, pair in enumerate(merges):
            expected_id = base_size + index
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(not isinstance(item, int) or isinstance(item, bool) for item in pair)):
                raise ValueError("invalid BPE merge rule")
            left, right = pair
            if left < 1 or right < 1 or left >= expected_id or right >= expected_id:
                raise ValueError("BPE merge rule references an unavailable token")
            if vocabulary[expected_id] != vocabulary[left] + vocabulary[right]:
                raise ValueError("BPE merge result does not match vocabulary")
            parsed.append((left, right))
        instance = cls.__new__(cls)
        instance._id_to_token = list(vocabulary)
        instance._merges = parsed
        instance._special_tokens = list(special_tokens)
        instance._token_to_id = {token: index for index, token in enumerate(vocabulary)}
        return instance
