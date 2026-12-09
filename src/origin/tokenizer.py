"""文字単位のトークナイザー。外部ライブラリを使わず文字と整数IDを相互変換する。"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol


class TokenizerProtocol(Protocol):
    @property
    def vocabulary_size(self) -> int: ...

    @property
    def vocabulary(self) -> tuple[str, ...]: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: Iterable[int]) -> str: ...


UNKNOWN_TOKEN = "<UNK>"
UNKNOWN_TEXT = "�"


class CharacterTokenizer:
    """学習コーパスに現れる文字へ、再現可能な整数IDを割り当てる。"""

    def __init__(self, texts: Iterable[str]) -> None:
        characters: set[str] = set()
        found_text = False
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("texts must contain only strings")
            found_text = True
            characters.update(text)

        if not found_text or not characters:
            raise ValueError("at least one non-empty training text is required")

        self._id_to_token = [UNKNOWN_TOKEN, *sorted(characters)]
        self._token_to_id = {
            token: token_id for token_id, token in enumerate(self._id_to_token)
        }

    @property
    def vocabulary_size(self) -> int:
        """未知文字用IDを含む語彙数を返す。"""
        return len(self._id_to_token)

    @property
    def vocabulary(self) -> tuple[str, ...]:
        """ID順に並んだ語彙を読み取り専用のタプルで返す。"""
        return tuple(self._id_to_token)

    def encode(self, text: str) -> list[int]:
        """文字列を文字ID列へ変換する。未知の文字はID 0になる。"""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return [self._token_to_id.get(character, 0) for character in text]

    def to_dict(self) -> dict:
        """Tokenizer構造をJSON互換データへ変換する。"""
        return {"type": "character", "vocabulary": list(self._id_to_token)}

    @classmethod
    def from_dict(cls, payload: dict) -> "CharacterTokenizer":
        """保存済みの文字語彙からTokenizerを復元する。"""
        if not isinstance(payload, dict) or payload.get("type") != "character":
            raise ValueError("invalid character tokenizer payload")
        vocabulary = payload.get("vocabulary")
        if (not isinstance(vocabulary, list) or len(vocabulary) < 2
                or vocabulary[0] != UNKNOWN_TOKEN
                or any(not isinstance(token, str) or len(token) != 1 for token in vocabulary[1:])):
            raise ValueError("invalid character tokenizer vocabulary")
        instance = cls.__new__(cls)
        instance._id_to_token = list(vocabulary)
        instance._token_to_id = {
            token: token_id for token_id, token in enumerate(vocabulary)
        }
        if list(instance.vocabulary) != [UNKNOWN_TOKEN, *sorted(vocabulary[1:])]:
            raise ValueError("character vocabulary is not canonical")
        return instance

    def decode(self, token_ids: Iterable[int]) -> str:
        """文字ID列を文字列へ戻す。未知IDは置換文字として表示する。"""
        decoded: list[str] = []
        for token_id in token_ids:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError("token IDs must be integers")
            if token_id < 0 or token_id >= self.vocabulary_size:
                raise ValueError(f"token ID out of range: {token_id}")
            token = self._id_to_token[token_id]
            decoded.append(UNKNOWN_TEXT if token == UNKNOWN_TOKEN else token)
        return "".join(decoded)
