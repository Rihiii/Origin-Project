"""UTF-8 byte-level BPE tokenizer with lossless unseen-character fallback.

This implementation uses only the Python standard library. Every valid Unicode
string can be encoded because the initial vocabulary covers all 256 UTF-8 bytes.
"""
from __future__ import annotations

from array import array
from collections import Counter
from collections.abc import Iterable
from itertools import islice
import struct
import sqlite3
import sys
import tempfile
from pathlib import Path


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
                counts.update(zip(sequence, islice(sequence, 1, None)))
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

    @classmethod
    def from_stream(cls, texts: Iterable[str], vocab_size: int = 1000,
                    min_frequency: int = 2) -> "ByteBPETokenizer":
        """Fit BPE from a one-pass iterator using disk-backed intermediate sequences."""
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size < 257:
            raise ValueError("vocab_size must be an integer of at least 257")
        if not isinstance(min_frequency, int) or isinstance(min_frequency, bool) or min_frequency < 1:
            raise ValueError("min_frequency must be a positive integer")
        pieces: list[str | None] = [None] + [f"{value:02x}" for value in range(256)]
        merges: list[tuple[int, int]] = []
        found_nonempty = False
        with tempfile.TemporaryDirectory(prefix="origin-byte-bpe-") as directory:
            connection = sqlite3.connect(Path(directory) / "tokenizer.sqlite3")
            try:
                connection.execute("PRAGMA journal_mode=OFF")
                connection.execute("PRAGMA synchronous=OFF")
                connection.execute("PRAGMA temp_store=FILE")
                connection.execute("CREATE TABLE sequences (id INTEGER PRIMARY KEY, tokens BLOB NOT NULL)")
                connection.execute("CREATE TABLE pair_counts (left_id INTEGER NOT NULL, right_id INTEGER NOT NULL, count INTEGER NOT NULL, PRIMARY KEY(left_id, right_id))")
                pending_sequences = []
                for text in texts:
                    if not isinstance(text, str):
                        raise TypeError("texts must contain only strings")
                    if not text:
                        continue
                    found_nonempty = True
                    encoded = array("I", (value + 1 for value in text.encode("utf-8")))
                    if encoded.itemsize != 4:
                        raise RuntimeError("this platform does not provide 32-bit unsigned array items")
                    if sys.byteorder != "little":
                        encoded.byteswap()
                    pending_sequences.append((encoded.tobytes(),))
                    if len(pending_sequences) >= 512:
                        connection.executemany(
                            "INSERT INTO sequences(tokens) VALUES (?)", pending_sequences
                        )
                        pending_sequences.clear()
                if pending_sequences:
                    connection.executemany(
                        "INSERT INTO sequences(tokens) VALUES (?)", pending_sequences
                    )
                if not found_nonempty:
                    raise ValueError("at least one non-empty training text is required")
                connection.commit()

                def flush_counts(counts: Counter) -> None:
                    if counts:
                        connection.executemany(
                            "INSERT INTO pair_counts(left_id, right_id, count) VALUES (?, ?, ?) "
                            "ON CONFLICT(left_id, right_id) DO UPDATE SET count=count+excluded.count",
                            ((left, right, count) for (left, right), count in counts.items()),
                        )
                        counts.clear()

                # Build pair frequencies once. Subsequent merges update only rows
                # containing the selected pair instead of rescanning the entire corpus.
                initial_counts: Counter[tuple[int, int]] = Counter()
                for (blob,) in connection.execute("SELECT tokens FROM sequences ORDER BY id"):
                    values = array("I")
                    values.frombytes(blob)
                    if sys.byteorder != "little":
                        values.byteswap()
                    initial_counts.update(zip(values, memoryview(values)[1:]))
                    if len(initial_counts) >= 20000:
                        flush_counts(initial_counts)
                flush_counts(initial_counts)
                connection.commit()

                def apply_pair_deltas(deltas: Counter[tuple[int, int]]) -> None:
                    if not deltas:
                        return
                    connection.executemany(
                        "INSERT INTO pair_counts(left_id, right_id, count) VALUES (?, ?, ?) "
                        "ON CONFLICT(left_id, right_id) DO UPDATE SET count=count+excluded.count",
                        ((left, right, delta) for (left, right), delta in deltas.items()),
                    )
                    connection.execute("DELETE FROM pair_counts WHERE count <= 0")
                    deltas.clear()

                while len(pieces) < vocab_size:
                    best = connection.execute(
                        "SELECT left_id, right_id, count FROM pair_counts "
                        "ORDER BY count DESC, left_id ASC, right_id ASC LIMIT 1"
                    ).fetchone()
                    if best is None or best[2] < min_frequency:
                        break
                    left, right, _ = best
                    pair = (left, right)
                    new_id = len(pieces)
                    pieces.append(pieces[left] + pieces[right])
                    merges.append(pair)

                    # BLOB matching can produce harmless unaligned false positives;
                    # each candidate is checked against its decoded token sequence.
                    pair_blob = struct.pack("<II", left, right)
                    cursor = connection.execute(
                        "SELECT id, tokens FROM sequences WHERE instr(tokens, ?) > 0 ORDER BY id",
                        (pair_blob,),
                    )
                    pending_updates = []
                    pending_deltas: Counter[tuple[int, int]] = Counter()
                    while True:
                        rows = cursor.fetchmany(128)
                        if not rows:
                            break
                        for row_id, blob in rows:
                            values = array("I")
                            values.frombytes(blob)
                            if sys.byteorder != "little":
                                values.byteswap()
                            if not any(
                                values[index] == left and values[index + 1] == right
                                for index in range(len(values) - 1)
                            ):
                                continue

                            # Remove this row's old adjacent-pair contribution.
                            pending_deltas.subtract(
                                Counter(zip(values, memoryview(values)[1:]))
                            )

                            merged = array("I")
                            index = 0
                            while index < len(values):
                                if (index + 1 < len(values)
                                        and values[index] == left
                                        and values[index + 1] == right):
                                    merged.append(new_id)
                                    index += 2
                                else:
                                    merged.append(values[index])
                                    index += 1

                            # Add the updated row's adjacent-pair contribution.
                            pending_deltas.update(
                                zip(merged, memoryview(merged)[1:])
                            )
                            if sys.byteorder != "little":
                                merged.byteswap()
                            pending_updates.append((merged.tobytes(), row_id))

                        if pending_updates:
                            connection.executemany(
                                "UPDATE sequences SET tokens=? WHERE id=?", pending_updates
                            )
                            pending_updates.clear()
                        if len(pending_deltas) >= 20000:
                            apply_pair_deltas(pending_deltas)

                    apply_pair_deltas(pending_deltas)
                    connection.commit()
            finally:
                connection.close()
        instance = cls.__new__(cls)
        instance._pieces = pieces
        instance._merges = merges
        instance._special_tokens = []
        instance._special_ids = {}
        return instance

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
