"""Deterministic conversational intent cues shared by ORIGIN backends.

These cues guide retrieval and prompt instructions. They are not semantic
understanding and must never be treated as proof of facts or user intent.
"""
from __future__ import annotations

import re
import unicodedata


def _normalize_history_text(text: str) -> str:
    """Normalize width variants and case before deterministic lexical matching."""
    return unicodedata.normalize("NFKC", text).casefold()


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
    normalized = _normalize_history_text(text)
    return {
        "contextual_reference": bool(_CONTEXT_REFERENCE.search(normalized)),
        "correction": bool(_CORRECTION.search(normalized)),
        "constraint_update": bool(_CONSTRAINT_UPDATE.search(normalized)),
        "topic_change": bool(_TOPIC_CHANGE.search(normalized)),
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
    return "".join(guidance)


_RESPONSE_DETAIL = re.compile(r"詳しく|詳細に|掘り下げ|丁寧に|手順|ステップ|比較して|理由も含め")
_RESPONSE_BRIEF = re.compile(r"簡潔に|短く|一言で|要点だけ|結論だけ|ざっくり")
_RESPONSE_EMPATHY = re.compile(r"疲れた|つらい|辛い|不安|悲しい|困って|心配|焦って|落ち込ん")


def build_response_style_guidance(text: str) -> str:
    """Adapt answer depth and tone to explicit wording and clear emotional cues."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = _normalize_history_text(text)
    guidance = []
    if _RESPONSE_DETAIL.search(normalized):
        guidance.append("今回は詳しい説明を求めています。背景・理由・具体例や手順を含め、必要な深さで説明してください。")
    elif _RESPONSE_BRIEF.search(normalized):
        guidance.append("今回は簡潔な回答を求めています。結論と重要な要点に絞り、不要な前置きは省いてください。")
    if _RESPONSE_EMPATHY.search(normalized):
        guidance.append("困りごとや感情が含まれています。まず気持ちや状況を自然に受け止め、決めつけずに実行しやすい支援をしてください。")
    return "".join(guidance)


_HISTORY_CJK_RUN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]+")
_HISTORY_ENGLISH_WORD = re.compile(r"[a-z0-9_]{3,}", re.IGNORECASE)
_HISTORY_STOP_TERMS = {
    "です", "ます", "した", "する", "こと", "から", "して", "ので",
    "その", "これ", "それ", "あれ", "など", "ため", "ように", "もの",
    "と思", "でき", "あり", "くだ", "お願い", "教え", "ください",
    "ですか", "ますか", "れは", "のは", "とは", "には", "では", "ますね",
}
_MIN_HISTORY_RELEVANCE_SCORE = 0.05

_HISTORY_QUERY_SLOTS = (
    (
        "date",
        re.compile(r"いつ|何日|何月|何年|何時|何曜日|日付|日程"),
        re.compile(r"\d{1,4}年|\d{1,2}月|\d{1,2}日|\d{1,2}時|開催日|予定日|日程|日時|曜日"),
        0.70,
    ),
    (
        "amount",
        re.compile(r"いくら|何円|何万円|予算|値段|価格|金額|費用|料金"),
        re.compile(r"\d+(?:,\d{3})*(?:円|万円|億円)|予算|価格|値段|金額|費用|料金"),
        0.65,
    ),
    (
        "location",
        re.compile(r"どこ|どちら|何処|場所|会場|住所"),
        re.compile(r"場所|会場|住所|駅前|最寄り|所在地|集合場所"),
        0.60,
    ),
    (
        "quantity",
        re.compile(
            r"何人|何個|何回|何枚|何本|何台|何時間|何分|何件|何冊|"
            r"何文字|いくつ|どれくらい|どのくらい"
        ),
        re.compile(
            r"\d+(?:\.\d+)?(?:人|個|回|枚|本|台|時間|分|件|冊|文字|週間)|"
            r"人数|数量|回数|冊数|枚数|本数|台数"
        ),
        0.65,
    ),
    (
        "version",
        re.compile(r"バージョン|どの版|何版|版数|新版|旧版"),
        re.compile(r"\d{4}年版|v\d+(?:\.\d+)*|バージョン|版数|新版|旧版"),
        0.60,
    ),
)


def _history_terms(text: str) -> set[str]:
    normalized = _normalize_history_text(text)
    terms = set(_HISTORY_ENGLISH_WORD.findall(normalized))
    for run in _HISTORY_CJK_RUN.findall(normalized):
        if len(run) == 1:
            terms.add(run)
        else:
            terms.update(run[index:index + 2] for index in range(len(run) - 1))
    return terms - _HISTORY_STOP_TERMS


def history_retrieval_limit(context_size: int) -> int:
    """Scale old-history retrieval candidates with the model's context capacity.

    The prompt builders still enforce the exact token budget and remove the
    lowest-ranked exchanges first. This limit only prevents the selector from
    overlooking useful candidates before prompt fitting begins.
    """
    if (
        not isinstance(context_size, int)
        or isinstance(context_size, bool)
        or context_size <= 0
    ):
        raise ValueError("context_size must be a positive integer")
    return min(12, max(3, context_size // 64))


def select_relevant_history(
    turns: list[dict[str, str]],
    user_message: str,
    *,
    recent_pairs: int = 2,
    max_retrieved_pairs: int = 3,
) -> dict:
    """Select recent and lexically relevant exchanges for a bounded prompt.

    This intentionally conservative retrieval runs for both native and PyTorch
    backends. It is a context selector, not a semantic understanding guarantee.
    """
    if not isinstance(turns, list) or len(turns) % 2:
        raise ValueError("conversation history must contain complete user/assistant pairs")
    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("user_message must be a non-empty string")
    if (
        not isinstance(recent_pairs, int) or isinstance(recent_pairs, bool)
        or recent_pairs < 0
    ):
        raise ValueError("recent_pairs must be a non-negative integer")
    if (
        not isinstance(max_retrieved_pairs, int)
        or isinstance(max_retrieved_pairs, bool)
        or max_retrieved_pairs < 0
    ):
        raise ValueError("max_retrieved_pairs must be a non-negative integer")

    pairs = [
        (index // 2, turns[index], turns[index + 1])
        for index in range(0, len(turns), 2)
    ]
    signals = analyze_dialogue_signals(user_message)
    recent_count = min(recent_pairs, len(pairs))
    recent = pairs[-recent_count:] if recent_count else []
    recent_indices = {pair[0] for pair in recent}
    normalized_user_message = _normalize_history_text(user_message)
    query_terms = _history_terms(user_message)
    contextual_reference = (
        signals["contextual_reference"]
        or signals["correction"]
        or signals["constraint_update"]
    )
    contextual_terms: set[str] = set()
    if contextual_reference and not signals["topic_change"]:
        for _index, user_turn, assistant_turn in recent:
            contextual_terms.update(
                _history_terms(user_turn["content"] + "\n" + assistant_turn["content"])
            )
        contextual_terms.difference_update(query_terms)

    query_slots = [
        (name, evidence, weight)
        for name, query, evidence, weight in _HISTORY_QUERY_SLOTS
        if query.search(normalized_user_message)
    ]
    if signals["constraint_update"]:
        query_slots.append((
            "constraint",
            re.compile(r"条件|制約|要件|必須|優先|対象|人数|期限|形式|追加|除外|避け|使わない|予算"),
            0.55,
        ))

    scored = []
    slot_matches: dict[int, set[str]] = {}
    for pair_index, user_turn, assistant_turn in pairs:
        pair_text = user_turn["content"] + "\n" + assistant_turn["content"]
        pair_terms = _history_terms(pair_text)
        direct_overlap = len(query_terms & pair_terms) / max(len(query_terms), 1)
        contextual_overlap = (
            len(contextual_terms & pair_terms) / max(len(contextual_terms), 1)
            if contextual_terms else 0.0
        )
        matched = {
            name for name, evidence, _weight in query_slots
            if evidence.search(_normalize_history_text(pair_text))
        }
        slot_matches[pair_index] = matched
        bonus = max(
            (weight for name, _evidence, weight in query_slots if name in matched),
            default=0.0,
        )
        scored.append((
            pair_index, user_turn, assistant_turn,
            direct_overlap
            + (0.45 * contextual_overlap if contextual_reference else 0.0)
            + bonus,
        ))

    latest_slot_indices = {
        name: max(index for index, matches in slot_matches.items() if name in matches)
        for name, _evidence, _weight in query_slots
        if any(name in matches for matches in slot_matches.values())
    }

    def superseded(index: int) -> bool:
        return signals["correction"] and any(
            latest_slot_indices.get(name, index) > index
            for name in slot_matches.get(index, set())
        )

    selected = {
        pair[0] for pair in recent if not superseded(pair[0])
    }
    candidates = [
        pair for pair in scored
        if pair[0] not in recent_indices
        and pair[3] >= _MIN_HISTORY_RELEVANCE_SCORE
        and not signals["topic_change"]
        and not superseded(pair[0])
    ]
    candidates.sort(key=lambda item: (item[3], item[0]), reverse=True)
    selected.update(pair[0] for pair in candidates[:max_retrieved_pairs])
    by_index = {pair[0]: pair for pair in pairs}
    history = [
        dict(turn)
        for index in sorted(selected)
        for turn in by_index[index][1:3]
    ]
    return {
        "history": history,
        "history_turns_available": len(pairs),
        "history_turns_in_prompt": len(selected),
        "history_turns_retrieved": sum(1 for index in selected if index not in recent_indices),
        "contextual_reference_detected": contextual_reference,
        "topic_change_detected": signals["topic_change"],
        "correction_detected": signals["correction"],
        "constraint_update_detected": signals["constraint_update"],
        "context_retrieval_suppressed": signals["topic_change"],
        "latest_slot_history_matches": dict(latest_slot_indices),
        "selected_pair_indices": sorted(selected),
        "recent_pair_indices": sorted(recent_indices),
        "pair_scores": {index: score for index, _user, _assistant, score in scored},
        "contextual_terms_used": len(contextual_terms),
        "query_slots_detected": [name for name, _evidence, _weight in query_slots],
        "intent_slot_history_matches": sum(1 for matches in slot_matches.values() if matches),
    }
