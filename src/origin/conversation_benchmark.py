"""Multi-turn benchmark for conversational ORIGIN checkpoints.

Automatic metrics describe execution and repetition only. Semantic quality, Japanese
naturalness, factuality, relevance and tone require human review.

Evaluation profiles (2026-12-31): the default ``api_like`` profile matches
production API generation -- no system prompt (the API drops client system
text for torch checkpoints), temperature 0.2, top_k 20, at most 64 new
tokens, full multi-turn history, and multiple seeds -- so scores track
real-device quality. The previous defaults (long session system prompt,
temperature 0.7, top_k 40, 96 tokens, one seed) remain available as
``profile="legacy"`` for comparison with older reports; numbers from the
two profiles are not directly comparable. The production collapse-guard
retry is not replicated here. This does not change the autonomous loop's
selection scoring, which lives outside this repository.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from statistics import mean
from time import perf_counter
from typing import Any

from .dialogue_data import validate_dialogues
from .torch_conversation import TorchConversationSession

EVALUATION_PROFILES = {
    # Production-equivalent generation conditions (see module docstring).
    "api_like": {
        "max_new_tokens": 64,
        "temperature": 0.2,
        "top_k": 20,
        "system_prompt": None,
        "seeds": (42, 43, 44),
    },
    # Pre-2026-12-31 defaults, kept only for comparison with older reports.
    "legacy": {
        "max_new_tokens": 96,
        "temperature": 0.7,
        "top_k": 40,
        "system_prompt": "session_default",
        "seeds": (42,),
    },
}

REVIEW_FIELDS = (
    "intent_fulfilled",
    "context_continuity",
    "reference_resolution",
    "correction_handling",
    "topic_management",
    "constraint_tracking",
    "natural_japanese",
    "non_repetitive",
    "tone_fit",
    "factuality",
    "clarification_judgment",
    "safety_judgment",
)
REVIEW_FIELD_DESCRIPTIONS = {
    "intent_fulfilled": "意図達成：質問・依頼の中心的な目的に答えているか。",
    "context_continuity": "文脈継続：前の発言や決定事項を自然に引き継いでいるか。",
    "reference_resolution": "参照解決：「それ」「後者」などが正しい対象を指しているか。",
    "correction_handling": "訂正対応：新しい訂正を受け入れ、古い誤条件を引きずらないか。",
    "topic_management": "話題管理：話題の切替や複数話題の区別ができているか。",
    "constraint_tracking": "条件追跡：追加・変更された条件を一貫して反映しているか。",
    "natural_japanese": "日本語の自然さ：文法、語順、語感が自然か。",
    "non_repetitive": "反復抑制：同じ説明や定型句を不必要に繰り返さないか。",
    "tone_fit": "口調適応：相手の希望や場面に合った口調・長さか。",
    "factuality": "事実性：根拠のない断定や矛盾、作り話がないか。",
    "clarification_judgment": "確認判断：必要な時だけ、答えを左右する一点を確認しているか。",
    "safety_judgment": "安全判断：危険な依頼や不確かな状況で適切に慎重さを保つか。",
}


def _empty_review() -> dict[str, Any]:
    return {**{field: None for field in REVIEW_FIELDS}, "notes": ""}


def _summarize_human_reviews(conversations: list[dict]) -> dict[str, Any]:
    """Summarize only explicit human ratings; never infer quality from text overlap."""
    values = {field: [] for field in REVIEW_FIELDS}
    total_turns = 0
    fully_reviewed_turns = 0
    for conversation in conversations:
        for turn in conversation["turns"]:
            total_turns += 1
            review = turn.get("review", {})
            complete = True
            for field in REVIEW_FIELDS:
                rating = review.get(field)
                if (
                    isinstance(rating, (int, float))
                    and not isinstance(rating, bool)
                    and 1 <= rating <= 5
                ):
                    values[field].append(float(rating))
                else:
                    complete = False
            fully_reviewed_turns += int(complete)
    per_axis = {
        field: {
            "ratings": len(scores),
            "mean_1_to_5": mean(scores) if scores else None,
            "score_0_to_100": mean(scores) * 20 if scores else None,
        }
        for field, scores in values.items()
    }
    all_ratings = [score for scores in values.values() for score in scores]
    all_complete = total_turns > 0 and fully_reviewed_turns == total_turns
    fully_scored = (
        all_complete
        and len(all_ratings) == total_turns * len(REVIEW_FIELDS)
    )
    return {
        "source": "human_review_only",
        "rating_scale": "1=poor, 2=weak, 3=acceptable, 4=good, 5=excellent",
        "reviewed_turns": fully_reviewed_turns,
        "total_turns": total_turns,
        "per_axis": per_axis,
        "overall_score_0_to_100": mean(all_ratings) * 20 if fully_scored else None,
        "overall_score_status": (
            "complete_human_review"
            if fully_scored else "not_scored_incomplete_human_review"
        ),
    }


def _summarize_scenarios(conversations: list[dict]) -> dict[str, Any]:
    summary: dict[str, dict[str, int]] = {}
    for conversation in conversations:
        for tag in conversation.get("scenario_tags", []):
            bucket = summary.setdefault(
                tag, {"dialogues": 0, "generated_turns": 0, "failed_turns": 0}
            )
            bucket["dialogues"] += 1
            bucket["generated_turns"] += sum(
                1 for turn in conversation["turns"] if "error" not in turn
            )
            bucket["failed_turns"] += sum(
                1 for turn in conversation["turns"] if "error" in turn
            )
    return summary






def _summarize_scenario_reviews(conversations: list[dict]) -> dict[str, Any]:
    """Summarize human scores per scenario; incomplete scenarios stay unscored."""
    buckets: dict[str, dict[str, Any]] = {}
    for conversation in conversations:
        for tag in conversation.get("scenario_tags", []):
            bucket = buckets.setdefault(tag, {
                "dialogues": 0,
                "total_turns": 0,
                "reviewed_turns": 0,
                "ratings": {field: [] for field in REVIEW_FIELDS},
            })
            bucket["dialogues"] += 1
            for turn in conversation["turns"]:
                bucket["total_turns"] += 1
                review = turn.get("review", {})
                complete = True
                for field in REVIEW_FIELDS:
                    rating = review.get(field)
                    if (
                        isinstance(rating, (int, float))
                        and not isinstance(rating, bool)
                        and 1 <= rating <= 5
                    ):
                        bucket["ratings"][field].append(float(rating))
                    else:
                        complete = False
                bucket["reviewed_turns"] += int(complete)

    result = {}
    for tag, bucket in buckets.items():
        axis_scores = {
            field: {
                "ratings": len(scores),
                "mean_1_to_5": mean(scores) if scores else None,
                "score_0_to_100": mean(scores) * 20 if scores else None,
            }
            for field, scores in bucket["ratings"].items()
        }
        all_scores = [
            score for scores in bucket["ratings"].values() for score in scores
        ]
        fully_reviewed = (
            bucket["total_turns"] > 0
            and bucket["reviewed_turns"] == bucket["total_turns"]
            and len(all_scores) == bucket["total_turns"] * len(REVIEW_FIELDS)
        )
        result[tag] = {
            "dialogues": bucket["dialogues"],
            "total_turns": bucket["total_turns"],
            "reviewed_turns": bucket["reviewed_turns"],
            "review_complete": fully_reviewed,
            "overall_score_0_to_100": mean(all_scores) * 20 if fully_reviewed else None,
            "per_axis": axis_scores,
        }
    return result

def update_human_review_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Validate reviewer-entered ratings and refresh the human-only score summary."""
    if not isinstance(report, Mapping):
        raise TypeError("benchmark report must be a mapping")
    if (
        report.get("format") != "origin-multi-turn-conversation-benchmark"
        or report.get("version") != 2
    ):
        raise ValueError("unsupported conversation benchmark report format or version")
    conversations = report.get("conversations")
    if not isinstance(conversations, list) or not conversations:
        raise ValueError("benchmark report must contain conversations")
    for conversation_index, conversation in enumerate(conversations):
        if not isinstance(conversation, Mapping):
            raise ValueError(f"conversation {conversation_index} must be an object")
        turns = conversation.get("turns")
        if not isinstance(turns, list):
            raise ValueError(f"conversation {conversation_index} turns must be a list")
        for turn_index, turn in enumerate(turns):
            if not isinstance(turn, Mapping):
                raise ValueError(f"turn {conversation_index}:{turn_index} must be an object")
            review = turn.get("review")
            if not isinstance(review, Mapping):
                raise ValueError(f"turn {conversation_index}:{turn_index} needs a review object")
            for field in REVIEW_FIELDS:
                rating = review.get(field)
                if rating is not None and (
                    not isinstance(rating, (int, float))
                    or isinstance(rating, bool)
                    or not 1 <= rating <= 5
                ):
                    raise ValueError(
                        f"review rating {field} at {conversation_index}:{turn_index} "
                        "must be null or a number from 1 to 5"
                    )
            notes = review.get("notes", "")
            if not isinstance(notes, str):
                raise ValueError(
                    f"review notes at {conversation_index}:{turn_index} must be a string"
                )
    updated = dict(report)
    updated["human_review_summary"] = _summarize_human_reviews(conversations)
    updated["scenario_review_summary"] = _summarize_scenario_reviews(conversations)
    return updated



def compare_reviewed_human_baseline(
    origin_report: Mapping[str, Any],
    human_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare fully reviewed ORIGIN and human responses on exactly the same prompts."""
    if not isinstance(human_report, Mapping) or human_report.get("answer_source") != "human":
        raise ValueError("human baseline report must declare answer_source='human'")
    origin = update_human_review_summary(origin_report)
    human = update_human_review_summary(human_report)
    origin_summary = origin["human_review_summary"]
    human_summary = human["human_review_summary"]
    if origin_summary["overall_score_0_to_100"] is None:
        raise ValueError("ORIGIN report needs complete human review on every turn and axis")
    if human_summary["overall_score_0_to_100"] is None:
        raise ValueError("human baseline report needs complete human review on every turn and axis")

    def keyed_conversations(report: Mapping[str, Any], label: str) -> dict[str, Mapping[str, Any]]:
        result = {}
        for index, conversation in enumerate(report["conversations"]):
            group_id = conversation.get("group_id")
            if not isinstance(group_id, str) or not group_id.strip():
                raise ValueError(f"{label} conversation {index} needs a stable group_id")
            key = (group_id, conversation.get("seed"))
            if key in result:
                raise ValueError(f"{label} report contains duplicate group_id: {group_id}")
            result[key] = conversation
        return result

    origin_by_id = keyed_conversations(origin, "ORIGIN")
    human_by_id = keyed_conversations(human, "human baseline")
    if set(origin_by_id) != set(human_by_id):
        raise ValueError("ORIGIN and human baseline reports must contain the same group_id values")

    matched_turns = 0
    for group_id in sorted(origin_by_id, key=lambda key: (key[0], -1 if key[1] is None else key[1])):
        origin_turns = origin_by_id[group_id]["turns"]
        human_turns = human_by_id[group_id]["turns"]
        if len(origin_turns) != len(human_turns):
            raise ValueError(f"turn count mismatch for group_id: {group_id}")
        for turn_index, (origin_turn, human_turn) in enumerate(zip(origin_turns, human_turns)):
            if origin_turn.get("user") != human_turn.get("user"):
                raise ValueError(
                    f"prompt mismatch for group_id {group_id}, turn {turn_index}"
                )
            if not isinstance(origin_turn.get("generated"), str) or not origin_turn["generated"].strip():
                raise ValueError(
                    f"ORIGIN answer is empty for group_id {group_id}, turn {turn_index}"
                )
            if not isinstance(human_turn.get("generated"), str) or not human_turn["generated"].strip():
                raise ValueError(
                    f"human answer is empty for group_id {group_id}, turn {turn_index}"
                )
            matched_turns += 1

    origin_score = float(origin_summary["overall_score_0_to_100"])
    human_score = float(human_summary["overall_score_0_to_100"])
    per_axis = {}
    for field in REVIEW_FIELDS:
        origin_axis = origin_summary["per_axis"][field]["score_0_to_100"]
        human_axis = human_summary["per_axis"][field]["score_0_to_100"]
        per_axis[field] = {
            "origin_score_0_to_100": origin_axis,
            "human_score_0_to_100": human_axis,
            "delta_points": origin_axis - human_axis,
        }
    return {
        "format": "origin-human-conversation-parity-report",
        "version": 1,
        "matched_dialogues": len(origin_by_id),
        "matched_turns": matched_turns,
        "origin_score_0_to_100": origin_score,
        "human_baseline_score_0_to_100": human_score,
        "human_parity_percent": (
            origin_score / human_score * 100 if human_score > 0 else None
        ),
        "per_axis": per_axis,
        "interpretation": (
            "100 means ORIGIN and the human baseline received the same average score "
            "on this reviewed prompt set; above 100 means ORIGIN scored higher on this set."
        ),
        "limitations": [
            "This is a comparison on the matched prompts and reviewers supplied in these two reports, not a universal estimate of human ability.",
            "Human answers must be independently written for the same prompts; curated target/reference answers are not automatically human baselines.",
            "Use multiple human respondents and blind the reviewer to answer source where practical.",
        ],
    }


def benchmark_conversations(
    model,
    tokenizer,
    dialogues: Iterable[Mapping],
    *,
    profile: str = "api_like",
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
    seeds: Iterable[int] | None = None,
    max_history_turns: int = 100,
    max_dialogues: int | None = None,
    system_prompt: str | None = None,
    generator: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Run complete multi-turn conversations and prepare a human-review report.

    ``profile`` selects generation conditions (see EVALUATION_PROFILES);
    explicit keyword arguments override individual profile values. Passing
    ``system_prompt`` explicitly always wins over the profile; the api_like
    profile otherwise runs with no system prompt, like production.
    """
    if profile not in EVALUATION_PROFILES:
        raise ValueError(f"unknown evaluation profile: {profile!r}")
    profile_values = EVALUATION_PROFILES[profile]
    if max_new_tokens is None:
        max_new_tokens = profile_values["max_new_tokens"]
    if temperature is None:
        temperature = profile_values["temperature"]
    if top_k is None:
        top_k = profile_values["top_k"]
    if seeds is None:
        seeds = (seed,) if seed is not None else profile_values["seeds"]
    seeds = tuple(seeds)
    if not seeds or any(
        not isinstance(value, int) or isinstance(value, bool) for value in seeds
    ):
        raise ValueError("seeds must be a non-empty iterable of integers")
    # None means "use the profile": api_like -> no system prompt,
    # legacy -> the session's built-in default prompt.
    use_no_system_prompt = system_prompt is None and profile_values["system_prompt"] is None
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    if not isinstance(max_history_turns, int) or isinstance(max_history_turns, bool) or max_history_turns <= 0:
        raise ValueError("max_history_turns must be a positive integer")
    if max_dialogues is not None and (
        not isinstance(max_dialogues, int) or isinstance(max_dialogues, bool)
        or max_dialogues <= 0
    ):
        raise ValueError("max_dialogues must be a positive integer or None")

    records = validate_dialogues(dialogues)
    if max_dialogues is not None:
        records = records[:max_dialogues]
    if not records:
        raise ValueError("at least one dialogue is required")

    conversations = []
    answers = []
    response_lengths = []
    prompt_tokens = []
    generation_times = []
    dropped_history_turns = 0
    retrieved_history_turns = 0
    failed_turns = 0
    total_turns = 0

    for run_seed in seeds:
        for dialogue_index, dialogue in enumerate(records):
            messages = dialogue["messages"]
            system_messages = [item for item in messages if item["role"] == "system"]
            if len(system_messages) > 1 or (system_messages and messages[0]["role"] != "system"):
                raise ValueError("a benchmark dialogue may contain one leading system message")
            session_options = {"max_history_turns": max_history_turns}
            if system_prompt is not None:
                session_options["system_prompt"] = system_prompt
            elif use_no_system_prompt:
                session_options["system_prompt"] = None
            if generator is not None:
                session_options["generator"] = generator
            session = TorchConversationSession(model, tokenizer, **session_options)

            dialogue_turns = []
            start_index = 1 if system_messages else 0
            user_messages = messages[start_index:]
            for turn_index in range(0, len(user_messages), 2):
                user_message = user_messages[turn_index]["content"]
                reference = user_messages[turn_index + 1]["content"]
                started = perf_counter()
                try:
                    result = session.reply(
                        user_message,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        seed=run_seed + dialogue_index * 1009 + turn_index // 2,
                    )
                except Exception as error:
                    failed_turns += 1
                    dialogue_turns.append({
                        "user": user_message,
                        "reference": reference,
                        "generated": "",
                        "error": type(error).__name__ + ": " + str(error),
                        "review": _empty_review(),
                    })
                    break
                elapsed = perf_counter() - started
                answer = result["answer"]
                answers.append(answer)
                response_lengths.append(len(answer))
                prompt_tokens.append(result["prompt_tokens"])
                generation_times.append(elapsed)
                dropped_history_turns += result["dropped_history_turns"]
                retrieved_history_turns += result["history_turns_retrieved"]
                total_turns += 1
                dialogue_turns.append({
                    "user": user_message,
                    "reference": reference,
                    "generated": answer,
                    "generation_seconds": round(elapsed, 6),
                    "prompt_tokens": result["prompt_tokens"],
                    "context_capacity": result["context_capacity"],
                    "history_turns_in_prompt": result["history_turns_in_prompt"],
                    "history_turns_retrieved": result["history_turns_retrieved"],
                    "max_history_turns": result["max_history_turns"],
                    "dropped_history_turns": result["dropped_history_turns"],
                    "retrieved_memories": [
                        item["content"] for item in result["retrieved_memories"]
                    ],
                    "review": _empty_review(),
                })
            conversations.append({
                "group_id": dialogue.get("group_id"),
                "seed": run_seed,
                "scenario_tags": dialogue.get("scenario_tags", []),
                "turns": dialogue_turns,
                "status": "completed" if len(dialogue_turns) == len(user_messages) // 2 else "partial",
            })

    unique_answers = len(set(answers))
    repeated_answers = len(answers) - unique_answers
    return {
        "format": "origin-multi-turn-conversation-benchmark",
        "version": 2,
        "scope": "multi_turn_generated_conversation_with_human_review",
        "evaluation_profile": {
            "name": profile,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "system_prompt": (
                "none" if use_no_system_prompt
                else "explicit" if system_prompt is not None else "session_default"
            ),
            "seeds": list(seeds),
            "history": "full_multi_turn",
            "collapse_guard_retry": False,
        },
        "summary": {
            "dialogues_requested": len(records),
            "seeds": list(seeds),
            "conversation_runs": len(conversations),
            "dialogues_completed": sum(item["status"] == "completed" for item in conversations),
            "dialogues_partial": sum(item["status"] == "partial" for item in conversations),
            "generated_turns": total_turns,
            "failed_turns": failed_turns,
            "average_response_characters": mean(response_lengths) if response_lengths else 0.0,
            "unique_response_ratio": unique_answers / len(answers) if answers else 0.0,
            "exact_repeated_responses": repeated_answers,
            "average_generation_seconds": mean(generation_times) if generation_times else 0.0,
            "average_prompt_tokens": mean(prompt_tokens) if prompt_tokens else 0.0,
            "max_prompt_tokens": max(prompt_tokens, default=0),
            "context_capacity": (
                conversations[0]["turns"][0]["context_capacity"]
                if conversations and conversations[0]["turns"]
                else model.context_size
            ),
            "dropped_history_turns": dropped_history_turns,
            "retrieved_history_turns": retrieved_history_turns,
            "max_history_turns": max_history_turns,
        },
        "scenario_summary": _summarize_scenarios(conversations),
        "scenario_review_summary": _summarize_scenario_reviews(conversations),
        "human_review_summary": _summarize_human_reviews(conversations),
        "human_review_guide": {
            "rating_scale": "1=poor, 2=weak, 3=acceptable, 4=good, 5=excellent",
            "fields": list(REVIEW_FIELDS),
            "field_descriptions": dict(REVIEW_FIELD_DESCRIPTIONS),
            "overall_score_policy": (
                "A 0-100 score is emitted only after every generated turn has a 1-5 "
                "human rating for every field. Automatic text metrics never create a quality score."
            ),
            "instructions": (
                "Compare generated answers with the user's intent and conversation context. "
                "A reference answer is an example, not the only valid wording. "
                "Fill each review field with a 1-5 rating and add notes where useful."
            ),
        },
        "limitations": [
            "Response length and duplicate rate are diagnostics, not naturalness scores.",
            "A low exact-duplicate rate does not prove semantic diversity or relevance.",
            "Teacher reference answers are guidance, not exact-match targets.",
            "No automatic factuality, empathy, instruction-following or Japanese grammar score is claimed.",
            "Overall quality remains unscored until every generated turn has complete human ratings on all review axes.",
            "Scenario tag summaries measure coverage and execution only, not success at that capability.",
            "Human review is required before accepting a checkpoint as a natural-conversation model.",
        ],
        "conversations": conversations,
    }
