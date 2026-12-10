"""Top-level ORIGIN dispatcher for conversation and Architect requests.

Architect execution is injected by the host application. This keeps model
loading, project policy, and sandbox configuration outside the conversation
router while sharing one persistent transcript.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .conversation import ConversationSession
from .request_router import route_request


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
