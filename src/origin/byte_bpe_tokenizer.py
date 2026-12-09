"""UTF-8 byte-level BPE tokenizer with lossless unseen-character fallback.

This implementation uses only the Python standard library. Every valid Unicode
string can be encoded because the initial vocabulary covers all 256 UTF-8 bytes.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable


UNKNOWN_TOKEN = "<UNK>"
EOS_TOKEN = "<|end_turn|>"


class ByteBPETokenizer:
    """Learn frequent UTF-8 byte sequences while preserving arbitrary Unicode text."""

    def __init__(
        self,
        texts: Iterable[str],
        vocab_size: int = 1000,
        min_frequency: int = 2,
    ) -> None:
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size < 257:
            raise ValueError("vocab_size must be an integer of at least 257")
        if not isinstance(min_frequency, int) or isinstance(min_frequency, bool) or min_frequency < 1:
            raise ValueError("min_frequency must be a positive integer")
        corpus = list(texts)
        if not corpus:
            raise ValueError("at least one non-empty training text is required")
        if any(not isinstance(text, str) for text in corpus):
            raise TypeError("texts must contain only strings")
        if not any(corpus):
            raise ValueError("at least one non-empty training text is required")

        # Index 0 is reserved for compatibility with model conventions. IDs 1..256
        # represent every possible byte, so unknown Unicode characters never collapse
        # to a single UNK token.
        self._pieces: list[str | None] = [None] + [f"{value:02x}" for value in range(256)]
        sequences = [list(text.encode("utf-8")) for text in corpus]
        sequences = [[value + 1 for value in sequence] for sequence in sequences]
        self._merges: list[tuple[int, int]] = []

        while len(self._pieces) < vocab_size:
            counts: Counter[tuple[int, int]] = Counter()
            for sequence in sequences:
                counts.update(zip(sequence, sequence[1:]))
            if not counts:
                break
            highest = max(counts.values())
            if highest < min_frequency:
                break
            pair = min(pair for pair, count in counts.items() if count == highest)
            left, right = pair
            new_id = len(self._pieces)
            self._pieces.append(self._pieces[left] + self._pieces[right])
            self._merges.append(pair)
            sequences = [self._merge_sequence(seq, pair, new_id) for seq in sequences]

        self._special_tokens: list[str] = []
        self._special_ids: dict[str, int] = {}

    @staticmethod
    def _merge_sequence(sequence: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        result: list[int] = []
        index = 0
        while index < len(sequence):
            if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
                result.append(new_id)
                index += 2
            else:
                result.append(sequence[index])
                index += 1
        return result

    @property
    def vocabulary_size(self) -> int:
        return len(self._pieces) + len(self._special_tokens)

    @property
    def vocabulary(self) -> tuple[str, ...]:
        base = [UNKNOWN_TOKEN]
        base.extend(f"<0x{value:02X}>" for value in range(256))
        base.extend(f"<BPE:{piece}>" for piece in self._pieces[257:])
        return tuple(base + self._special_tokens)

    @property
    def merge_rules(self) -> tuple[tuple[int, int], ...]:
        return tuple(self._merges)

    @property
    def eos_token_id(self) -> int | None:
        return self._special_ids.get(EOS_TOKEN)

    @property
    def generation_byte_pieces(self) -> tuple[bytes | None, ...]:
        """生成時のUTF-8検証用。通常トークンはバイト列、特殊/未知IDはNone。"""
        pieces: list[bytes | None] = [None]
        pieces.extend(bytes.fromhex(piece) for piece in self._pieces[1:])
        pieces.extend([None] * len(self._special_tokens))
        return tuple(pieces)

    def add_special_tokens(self, tokens: Iterable[str]) -> int:
        added = 0
        for token in tokens:
            if not isinstance(token, str) or len(token) <= 1:
                raise ValueError("special tokens must be strings longer than one character")
            if token in self._special_ids:
                continue
            if token in self.vocabulary:
                raise ValueError("special token conflicts with an existing token")
            token_id = len(self._pieces) + len(self._special_tokens)
            self._special_tokens.append(token)
            self._special_ids[token] = token_id
            added += 1
        return added

    def _encode_bytes(self, text: str) -> list[int]:
        ids = [value + 1 for value in text.encode("utf-8")]
        for merge_index, merge in enumerate(self._merges):
            ids = self._merge_sequence(ids, merge, 257 + merge_index)
        return ids

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not self._special_tokens:
            return self._encode_bytes(text)
        result: list[int] = []
        plain: list[str] = []
        index = 0
        specials = sorted(self._special_tokens, key=len, reverse=True)
        while index < len(text):
            special = next((item for item in specials if text.startswith(item, index)), None)
            if special is None:
                plain.append(text[index])
                index += 1
                continue
            if plain:
                result.extend(self._encode_bytes("".join(plain)))
                plain = []
            result.append(self._special_ids[special])
            index += len(special)
        if plain:
            result.extend(self._encode_bytes("".join(plain)))
        return result

    def decode(self, token_ids: Iterable[int]) -> str:
        output: list[str] = []
        pending = bytearray()
        for token_id in token_ids:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError("token IDs must be integers")
            if token_id < 0 or token_id >= self.vocabulary_size:
                raise ValueError(f"token ID out of range: {token_id}")
            if token_id < len(self._pieces):
                if token_id == 0:
                    pending.extend("�".encode("utf-8"))
                else:
                    pending.extend(bytes.fromhex(self._pieces[token_id]))
            else:
                if pending:
                    output.append(pending.decode("utf-8", errors="replace"))
                    pending.clear()
                output.append(self._special_tokens[token_id - len(self._pieces)])
        if pending:
            output.append(pending.decode("utf-8", errors="replace"))
        return "".join(output)

    def to_dict(self) -> dict:
        return {
            "type": "byte_bpe",
            "pieces": list(self._pieces),
            "merges": [list(pair) for pair in self._merges],
            "special_tokens": list(self._special_tokens),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "ByteBPETokenizer":
        if not isinstance(payload, dict) or payload.get("type") != "byte_bpe":
            raise ValueError("invalid byte BPE tokenizer payload")
        pieces = payload.get("pieces")
        merges = payload.get("merges")
        specials = payload.get("special_tokens", [])
        if (not isinstance(pieces, list) or len(pieces) < 257 or pieces[0] is not None
                or pieces[1:257] != [f"{value:02x}" for value in range(256)]):
            raise ValueError("invalid byte BPE base vocabulary")
        if not isinstance(specials, list) or any(not isinstance(item, str) or len(item) <= 1 for item in specials):
            raise ValueError("invalid byte BPE special tokens")
        if len(set(specials)) != len(specials) or any(item in pieces for item in specials):
            raise ValueError("duplicate or conflicting byte BPE special token")
        if not isinstance(merges, list) or len(merges) != len(pieces) - 257:
            raise ValueError("byte BPE merge count does not match vocabulary")
        parsed: list[tuple[int, int]] = []
        for index, pair in enumerate(merges):
            expected_id = 257 + index
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(not isinstance(item, int) or isinstance(item, bool) for item in pair)):
                raise ValueError("invalid byte BPE merge rule")
            left, right = pair
            if left < 1 or right < 1 or left >= expected_id or right >= expected_id:
                raise ValueError("byte BPE merge references unavailable token")
            if pieces[expected_id] != pieces[left] + pieces[right]:
                raise ValueError("byte BPE merge result does not match vocabulary")
            parsed.append((left, right))
        instance = cls.__new__(cls)
        instance._pieces = list(pieces)
        instance._merges = parsed
        instance._special_tokens = list(specials)
        instance._special_ids = {
            token: len(pieces) + index for index, token in enumerate(specials)
        }
        return instance
