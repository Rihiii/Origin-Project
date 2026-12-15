"""Deterministic conversational intent cues shared by ORIGIN backends.

These cues guide retrieval and prompt instructions. They are not semantic
understanding and must never be treated as proof of facts or user intent.
"""
from __future__ import annotations

import re


_CONTEXT_REFERENCE = re.compile(
    r"それ|その|あれ|あの|さっき|先ほど|前の|前回|前者|後者|"
    r"どっち|どちら|どれ|なぜ|どうして|どういう|もう少し|"
    r"具体的|続き|引き続き|再開|同じ|その場合|その考え|この案|その案|"
    r"その方法|その点|何日|何時|どの部分|一つ目|二つ目"
)
_CORRECTION = re.compile(
    r"訂正|修正|変更|更新|ではなく|じゃなく|ではありません|"
    r"やっぱり|取り消し|代わりに|置き換え|前の条件を|間違いを直"
)
_CONSTRAINT_UPDATE = re.compile(
    r"条件を追加|条件を変更|条件を訂正|制約を追加|制約を変更|"
    r"要件を追加|優先順位を変更|人数を変更|期限を変更|形式を変更|"
    r"予算を変更|条件を増や|条件を減ら|対象を変更|除外して|"
    r"含めないで|使わないで|必須にして"
)
_TOPIC_CHANGE = re.compile(
    r"話は変わ|話題を変|別件|別の話|ところで|それとは別|"
    r"新しい話題|別の質問|話を変え"
)


def analyze_dialogue_signals(text: str) -> dict[str, bool]:
    """Classify explicit conversational cues without inferring hidden facts."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return {
        "contextual_reference": bool(_CONTEXT_REFERENCE.search(text)),
        "correction": bool(_CORRECTION.search(text)),
        "constraint_update": bool(_CONSTRAINT_UPDATE.search(text)),
        "topic_change": bool(_TOPIC_CHANGE.search(text)),
    }


def build_dialogue_guidance(signals: dict[str, bool]) -> str:
    """Return short prompt guidance for cues present in the current turn."""
    guidance = []
    if signals.get("topic_change"):
        guidance.append(
            "ユーザーが明示的に話題を切り替えています。無関係な古い話題や条件を持ち込まず、"
            "今回の新しい話題を中心に答えてください。"
        )
    if signals.get("correction"):
        guidance.append(
            "ユーザーが訂正・変更を伝えています。最新の訂正内容を古い発言より優先し、"
            "以前の条件と混同しないでください。変更点が明確なら古い条件を繰り返さず、"
            "必要な場合だけ変更後の内容を短く確認してください。"
        )
    if signals.get("constraint_update"):
        guidance.append(
            "追加・変更された条件を回答に反映し、すでに示された他の条件と両立するか確認してください。"
            "両立しない場合は矛盾点を明示してください。"
        )
    if signals.get("contextual_reference") and not signals.get("topic_change"):
        guidance.append(
            "指示語や省略された参照先は会話履歴から判断してください。"
            "候補が複数あり回答が変わる場合だけ、一点を確認してください。"
        )
    return "".join(guidance)
