"""文字コーパスを順序を保ったままtrain/validation/testへ分割する。"""
from __future__ import annotations


def split_text_corpus(
    text: str,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
) -> tuple[str, str, str]:
    """文書順を維持して3分割する。境界をまたぐ学習サンプルは作らない。

    語彙辞書は返されたtrain_textだけから作成してください。
    validation/testは独立した文字列としてサンプル化し、未知文字は
    tokenizerのUNK IDへ写像します。
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0 and 1")
    if train_ratio + validation_ratio >= 1.0:
        raise ValueError("train_ratio + validation_ratio must be less than 1")
    if len(text) < 3:
        raise ValueError("text must contain at least 3 characters")

    train_end = int(len(text) * train_ratio)
    validation_end = train_end + int(len(text) * validation_ratio)
    if train_end < 1 or validation_end <= train_end or validation_end >= len(text):
        raise ValueError("text is too short for the requested split ratios")
    return text[:train_end], text[train_end:validation_end], text[validation_end:]
