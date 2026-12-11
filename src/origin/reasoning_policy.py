"""Intent routing that keeps ORIGIN reasoning independent from retrieval."""
from __future__ import annotations

import re

_REFERENCE_PATTERNS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"(?:とは何|とは|について|の意味|意味は|定義|何ですか|何？|何\?|教えて|説明して)",
    r"(?:仕様|文法|構文|API|ライブラリ|コマンド|公式(?:情報|ドキュメント)?)",
    r"\b(?:what is|define|definition|meaning|syntax|documentation|api|library|command)\b",
    r"\b(?:latest|current version|official documentation|reference)\b",
))
_REASONING_PATTERNS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"(?:なぜ|どうして|考察|比較|検討|解決|推論|仮説|反証|反例|証明|計算|判断|戦略|どう思う|可能性)",
    r"(?:メリット|デメリット|長所|短所|原因|本質|仕組みを考|最適な方法)",
    r"\b(?:why|analy[sz]e|reason(?:ing)?|compare|solve|prove|evaluate|hypothesis|counterexample|trade-?off)\b",
))

def classify_response_mode(message: str) -> str:
    """Return reasoning, reference, or conversation."""
    if not isinstance(message, str) or not message.strip():
        raise ValueError("message must be non-empty text")
    if any(pattern.search(message) for pattern in _REASONING_PATTERNS):
        return "reasoning"
    if any(pattern.search(message) for pattern in _REFERENCE_PATTERNS):
        return "reference"
    return "conversation"
