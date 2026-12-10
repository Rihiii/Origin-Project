"""Top-level ORIGIN dispatcher for conversation and Architect requests.

Architect execution is injected by the host application. This keeps model
loading, project policy, and sandbox configuration outside the conversation
router while sharing one persistent transcript.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .conversation import ConversationSession
from .generation import generate_text
from .instruction_tuning import format_instruction_prompt
from .request_router import route_request



def create_architect_handler(
    model,
    tokenizer,
    *,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
    top_k: int | None = 1,
    seed: int | None = 42,
    generator: Callable[..., str] = generate_text,
) -> Callable[..., dict[str, Any]]:
    """Create a real model-backed Architect handler for single-response coding.

    This generates source text only. It does not compile, execute, or repair code;
    callers needing verification should connect the polyglot sandbox/repair loop.
    The generator argument is injectable for tests and custom inference backends.
    """
    if not callable(generator):
        raise TypeError("generator must be callable")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 1 <= max_new_tokens <= 8192:
        raise ValueError("max_new_tokens must be an integer between 1 and 8192")
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or temperature < 0:
        raise ValueError("temperature must be a non-negative number")
    if top_k is not None and (
        not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0
        or top_k > model.vocabulary_size
    ):
        raise ValueError("top_k must be between 1 and model vocabulary size")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise TypeError("seed must be an integer or None")

    def handle(message: str, *, language: str | None, history: list[dict[str, str]]):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string")
        if language not in {None, "python", "java", "csharp", "cpp"}:
            raise ValueError("unsupported Architect language")
        if not isinstance(history, list):
            raise TypeError("history must be a list")
        display_language = {
            "python": "Python", "java": "Java", "csharp": "C#", "cpp": "C++",
        }.get(language, "要件に最適な言語。指定が必要なら先に質問")
        system = (
            "You are ORIGIN Architect, a careful programming assistant. "
            "Write correct, maintainable code and preserve existing interfaces. "
            "Use the requested language exactly. If the language or requirements are "
            "ambiguous, ask a concise clarification instead of inventing requirements. "
            "Do not claim that code was compiled, executed, tested, or verified. "
            "When returning code, include complete source and any necessary imports."
        )
        instruction = (
            f"プログラミング依頼に対応してください。指定言語: {display_language}。"
            "共有会話履歴と最新の依頼を確認し、必要な場合は確認質問をしてください。"
        )
        recent = history[-8:]
        def compose(turns):
            transcript = []
            for turn in turns:
                role = "ユーザー" if turn.get("role") == "user" else "ORIGIN"
                transcript.append(f"### {role}:\n{turn.get('content', '')}")
            context = "### システム指示:\n" + system
            if transcript:
                context += "\n### 共有履歴:\n" + "\n".join(transcript)
            return format_instruction_prompt(instruction, context) + (
                f"### 最新の依頼:\n{message.strip()}\n### ORIGIN Architect:\n"
            )
        prompt = compose(recent)
        trimmed = False
        while recent and len(tokenizer.encode(prompt)) > model.context_size:
            recent = recent[2:] if len(recent) >= 2 else []
            trimmed = True
            prompt = compose(recent)
        generated = generator(
            model, tokenizer, prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=seed,
        )
        if not isinstance(generated, str):
            raise TypeError("Architect generator must return text")
        answer = generated[len(prompt):].strip() if generated.startswith(prompt) else generated.strip()
        if not answer:
            answer = "コードを生成できませんでした。要件をもう少し詳しく教えてください。"
        return {
            "answer": answer,
            "engine": "origin_architect_model",
            "language": language,
            "execution_status": "not_run",
            "prompt_was_truncated": trimmed or len(tokenizer.encode(prompt)) > model.context_size,
            "verification_note": "この回答のコードは自動コンパイル・実行・テストされていません。",
        }

    return handle

class OriginAssistant:
    """Route messages to a conversation model or an injected Architect handler.

    The Architect handler contract is:
        handler(message, *, language, history) -> str | mapping with an "answer"

    The history passed to Architect is a snapshot from the same ConversationSession
    used by normal chat. Successful Architect replies are written back to that
    session so subsequent conversation turns retain the shared context.
    """

    def __init__(
        self,
        conversation: ConversationSession,
        *,
        architect_handler: Callable[..., str | Mapping[str, Any]] | None = None,
    ) -> None:
        if not isinstance(conversation, ConversationSession):
            raise TypeError("conversation must be a ConversationSession")
        if architect_handler is not None and not callable(architect_handler):
            raise TypeError("architect_handler must be callable")
        self.conversation = conversation
        self.architect_handler = architect_handler

    def handle(self, message: str, **conversation_options: Any) -> dict[str, Any]:
        """Handle one user message and return routing plus execution metadata."""
        route = route_request(message)
        if route["target"] == "conversation":
            result = self.conversation.reply(message, **conversation_options)
            return {
                "status": "completed",
                "mode": "conversation",
                "route": route,
                **result,
            }

        if self.architect_handler is None:
            return {
                "status": "architect_unavailable",
                "mode": "architect",
                "route": route,
                "answer": None,
                "message": (
                    "Architectの実行ハンドラーが接続されていません。"
                    "モデルと安全な実行環境を設定してください。"
                ),
            }

        # A code request must never accidentally consume chat-only generation options.
        if conversation_options:
            unexpected = ", ".join(sorted(conversation_options))
            raise TypeError(
                "conversation options cannot be passed to Architect requests: "
                + unexpected
            )

        generated = self.architect_handler(
            message,
            language=route["language"],
            history=self.conversation.export_history(),
        )
        if isinstance(generated, str):
            answer = generated
            details: dict[str, Any] = {}
        elif isinstance(generated, Mapping):
            answer = generated.get("answer")
            details = dict(generated)
        else:
            raise TypeError("architect_handler must return text or a mapping")

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("architect_handler must return a non-empty answer")

        self.conversation.record_exchange(message, answer)
        return {
            "status": "completed",
            "mode": "architect",
            "route": route,
            **details,
            "answer": answer.strip(),
            "shared_history_turns": len(self.conversation.turns) // 2,
        }

    def clear_history(self) -> None:
        """Clear the shared transcript used by both conversation and Architect."""
        self.conversation.clear()
