"""Model-family definitions for independently trained ORIGIN specialists.

A profile describes a specialization target; it is not evidence that a trained
checkpoint exists. Each specialist must pass its own evaluation before being
advertised as available by the API.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    display_name: str
    specialization: str
    strengths: tuple[str, ...]
    training_focus: tuple[str, ...]
    evaluation_focus: tuple[str, ...]
    status: str


MODEL_PROFILES: tuple[ModelProfile, ...] = (
    ModelProfile(
        model_id="origin-architect",
        display_name="Origin Architect",
        specialization="Programming and software engineering",
        strengths=(
            "code_generation",
            "debugging",
            "multi_file_projects",
            "game_and_app_architecture",
            "test_driven_repair",
        ),
        training_focus=(
            "Python, Swift, and JavaScript",
            "algorithms and data structures",
            "error diagnosis and code repair",
            "multi-file repository changes",
            "unit tests and executable verification",
            "Japanese software requirements and technical dialogue",
        ),
        evaluation_focus=(
            "held-out coding tasks",
            "unit-test pass rate",
            "bug localization and repair",
            "multi-file change correctness",
            "explanation accuracy",
            "multi-turn requirement retention",
        ),
        status="first_specialist",
    ),
    ModelProfile(
        model_id="origin-oracle",
        display_name="Origin Oracle",
        specialization="Natural conversation, long-form generation, and deep analytical discussion",
        strengths=(
            "natural_multi_turn_conversation",
            "long_form_writing",
            "deep_analysis",
            "argument_synthesis",
            "context_and_nuance_retention",
        ),
        training_focus=(
            "high-quality multi-turn Japanese and multilingual dialogue",
            "long-form structured writing and coherent essay generation",
            "careful analysis of complex questions and competing viewpoints",
            "evidence-aware explanations with explicit uncertainty",
            "summarization and synthesis across long contexts",
            "conversation context, tone, and user-intent retention",
        ),
        evaluation_focus=(
            "multi-turn conversational coherence",
            "long-form factual consistency and structure",
            "depth and completeness of analysis",
            "faithfulness to supplied source material",
            "context retention over long conversations",
            "calibration and uncertainty handling",
        ),
        status="second_specialist",
    ),
    ModelProfile(
        model_id="origin-scholar",
        display_name="Origin Scholar",
        specialization="Education and knowledge explanation",
        strengths=("tutoring", "step_by_step_explanations", "knowledge_organization"),
        training_focus=("curriculum-aligned explanations", "question answering", "misconception diagnosis"),
        evaluation_focus=("answer correctness", "explanation quality", "level adaptation"),
        status="proposed",
    ),
    ModelProfile(
        model_id="origin-reasoner",
        display_name="Origin Reasoner",
        specialization="Logic, mathematics, and multi-step reasoning",
        strengths=("logical_reasoning", "mathematics", "planning"),
        training_focus=("worked solutions", "constraint reasoning", "multi-step problem solving"),
        evaluation_focus=("final answer correctness", "reasoning consistency", "robustness to distractors"),
        status="proposed",
    ),
    ModelProfile(
        model_id="origin-creator",
        display_name="Origin Creator",
        specialization="Creative writing and ideation",
        strengths=("storytelling", "ideation", "creative_planning"),
        training_focus=("narrative structure", "style control", "creative briefs"),
        evaluation_focus=("instruction adherence", "coherence", "originality review"),
        status="proposed",
    ),
    ModelProfile(
        model_id="origin-companion",
        display_name="Origin Companion",
        specialization="Natural conversation and dialogue",
        strengths=("natural_dialogue", "context_retention", "conversational_support"),
        training_focus=("multi-turn Japanese dialogue", "context tracking", "helpful responses"),
        evaluation_focus=("context retention", "relevance", "naturalness review"),
        status="proposed",
    ),
    ModelProfile(
        model_id="origin-japanese-base-12l",
        display_name="Origin Japanese Base 12L",
        specialization="Japanese 12-layer base language model; pretraining only, not SFT",
        strengths=("japanese_next_token_prediction", "12_layer_transformer", "autoregressive_generation"),
        training_focus=("Japanese text pretraining", "next-token prediction", "12-layer cached Transformer"),
        evaluation_focus=("held-out Japanese language-model loss", "next-token accuracy", "generation stability"),
        status="available",
    ),
    ModelProfile(
        model_id="origin-general",
        display_name="Origin General",
        specialization="Broad general-purpose intelligence",
        strengths=("general_knowledge", "cross_domain_reasoning", "tool_use"),
        training_focus=("balanced multi-domain instruction data", "cross-domain tasks", "tool workflows"),
        evaluation_focus=("broad capability coverage", "reliability", "safety", "generalization"),
        status="long_term",
    ),
)

_PROFILE_BY_ID = {profile.model_id: profile for profile in MODEL_PROFILES}


def list_model_profiles() -> list[dict]:
    """Return JSON-serializable model-family metadata in stable order."""
    return [
        {
            "id": profile.model_id,
            "display_name": profile.display_name,
            "specialization": profile.specialization,
            "strengths": list(profile.strengths),
            "training_focus": list(profile.training_focus),
            "evaluation_focus": list(profile.evaluation_focus),
            "status": profile.status,
        }
        for profile in MODEL_PROFILES
    ]


def get_model_profile(model_id: str) -> ModelProfile:
    """Return a profile by API-safe ID."""
    try:
        return _PROFILE_BY_ID[model_id]
    except KeyError as error:
        raise KeyError(f"Unknown ORIGIN model profile: {model_id}") from error


def validate_model_profiles(profiles: Iterable[ModelProfile] = MODEL_PROFILES) -> None:
    """Validate IDs, statuses, and non-empty specialist specifications."""
    seen: set[str] = set()
    allowed_statuses = {"first_specialist", "second_specialist", "proposed", "long_term", "trained", "available"}
    for profile in profiles:
        if not profile.model_id.startswith("origin-"):
            raise ValueError(f"model ID must start with 'origin-': {profile.model_id}")
        if profile.model_id in seen:
            raise ValueError(f"duplicate model ID: {profile.model_id}")
        seen.add(profile.model_id)
        if profile.status not in allowed_statuses:
            raise ValueError(f"invalid model status for {profile.model_id}: {profile.status}")
        if not profile.display_name.strip() or not profile.specialization.strip():
            raise ValueError(f"model name and specialization are required: {profile.model_id}")
        if not profile.strengths or not profile.training_focus or not profile.evaluation_focus:
            raise ValueError(f"specialist focus lists must not be empty: {profile.model_id}")


validate_model_profiles()
