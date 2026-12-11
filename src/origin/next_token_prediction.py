"""Inspect next-token candidates from ORIGIN's own checkpoint distribution.

This is model-weight inference, not lexical retrieval. Candidate pieces may be
subword or UTF-8 byte fragments rather than complete words.
"""
from __future__ import annotations

import math
from typing import Any


def predict_next_tokens(model: Any, tokenizer: Any, prefix: str, *, top_k: int = 10) -> dict:
    """Return top next-token candidates and checkpoint probabilities for a text prefix."""
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("prefix must be non-empty text")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 100:
        raise ValueError("top_k must be between 1 and 100")
    encode = getattr(tokenizer, "encode", None)
    pieces = getattr(tokenizer, "generation_byte_pieces", None)
    predict = getattr(model, "predict_proba", None)
    if not callable(encode) or not callable(predict) or pieces is None:
        raise TypeError("model/tokenizer must support predict_proba, encode, and generation_byte_pieces")
    if len(pieces) != model.vocabulary_size:
        raise ValueError("tokenizer vocabulary does not match model vocabulary")
    token_ids = encode(prefix)
    if not token_ids:
        raise ValueError("prefix produced no tokens")
    context_size = model.context_size
    context = token_ids[-context_size:]
    if len(context) < context_size:
        context = [0] * (context_size - len(context)) + context
    probabilities = predict(context)
    if len(probabilities) != model.vocabulary_size:
        raise ValueError("model returned an invalid probability vector")

    ranked = []
    for token_id, probability in enumerate(probabilities):
        if not isinstance(probability, (int, float)) or not math.isfinite(probability) or probability < 0:
            raise ValueError("model returned an invalid token probability")
        piece = pieces[token_id]
        if piece is None:
            continue
        try:
            display = piece.decode("utf-8", errors="strict")
            complete_utf8 = True
        except UnicodeDecodeError:
            display = "<UTF-8 fragment: " + piece.hex() + ">"
            complete_utf8 = False
        ranked.append((float(probability), token_id, display, piece.hex(), complete_utf8))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    candidates = [
        {
            "token_id": token_id,
            "token": display,
            "token_bytes_hex": hex_value,
            "utf8_complete": complete_utf8,
            "probability": round(probability, 10),
        }
        for probability, token_id, display, hex_value, complete_utf8 in ranked[:top_k]
    ]
    return {
        "prefix": prefix,
        "context_tokens_used": len(context),
        "candidates": candidates,
        "probability_semantics": (
            "Conditional probabilities over this checkpoint's tokenizer tokens. "
            "Tokens may be subword or byte fragments; these are not calibrated whole-word probabilities."
        ),
        "retrieval_used": False,
    }
