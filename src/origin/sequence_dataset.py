"""次トークン予測モデル向けの学習サンプル作成。"""

from __future__ import annotations

from .tokenizer import TokenizerProtocol


def create_next_character_samples(
    tokenizer: TokenizerProtocol,
    text: str,
    context_size: int,
) -> list[tuple[list[int], int]]:
    """直前context_sizeトークンのID列と、その次のトークンIDを組にして返す。

    例: context_size=3 の場合、"ABCDE" から
    ([A, B, C], D), ([B, C, D], E) を作る。
    """
    if not callable(getattr(tokenizer, "encode", None)):
        raise TypeError("tokenizer must provide an encode(text) method")
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(context_size, int) or isinstance(context_size, bool):
        raise TypeError("context_size must be an integer")
    if context_size <= 0:
        raise ValueError("context_size must be greater than zero")

    token_ids = tokenizer.encode(text)
    if len(token_ids) <= context_size:
        raise ValueError("text must contain more characters than context_size")

    return [
        (token_ids[index - context_size:index], token_ids[index])
        for index in range(context_size, len(token_ids))
    ]
