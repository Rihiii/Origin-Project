"""Per-API-key persistent conversation and memory storage.

Raw API keys are never used as filenames. Each key receives an isolated
conversation transcript and explicit-memory database under the configured
server data directory.
"""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any

from src.origin.conversation import ConversationSession
from src.origin.memory import MemoryStore


class APIUserRuntimeStore:
    """Create isolated persistent runtime stores for authenticated API clients."""

    def __init__(self, data_directory: str | Path = "data/api_users", *,
                 max_history_turns: int = 100, max_memory_entries: int = 500):
        if not isinstance(max_history_turns, int) or isinstance(max_history_turns, bool) or max_history_turns < 1:
            raise ValueError("max_history_turns must be a positive integer")
        if not isinstance(max_memory_entries, int) or isinstance(max_memory_entries, bool) or max_memory_entries < 1:
            raise ValueError("max_memory_entries must be a positive integer")
        self.data_directory = Path(data_directory).expanduser()
        self.max_history_turns = max_history_turns
        self.max_memory_entries = max_memory_entries
        self._lock = threading.RLock()
        self._sessions: dict[str, ConversationSession] = {}
        self._torch_sessions: dict[str, Any] = {}
        self._memories: dict[str, MemoryStore] = {}

    @staticmethod
    def _key_id(api_key: str) -> str:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("api_key must be non-empty text")
        return hashlib.sha256(api_key.encode("utf-8")).hexdigest()

    def _conversation_identity(
        self, api_key: str, conversation_id: str | None,
    ) -> tuple[str, str, str | None]:
        """Return safe per-user and per-conversation identifiers."""
        key_id = self._key_id(api_key)
        if conversation_id is None:
            return key_id, key_id, None
        if (
            not isinstance(conversation_id, str)
            or not conversation_id.strip()
            or len(conversation_id.strip()) > 128
            or any(ord(character) < 32 for character in conversation_id)
        ):
            raise ValueError(
                "conversation_id must be non-empty text of at most 128 characters "
                "without control characters"
            )
        digest = hashlib.sha256(
            conversation_id.strip().encode("utf-8")
        ).hexdigest()
        return key_id, f"{key_id}:{digest}", digest

    def memory_store(self, api_key: str) -> MemoryStore:
        """Return the persistent memory store isolated to one API key."""
        key_id = self._key_id(api_key)
        with self._lock:
            if key_id not in self._memories:
                path = self.data_directory / key_id / "memories.json"
                self._memories[key_id] = MemoryStore(
                    path, max_entries=self.max_memory_entries
                )
            return self._memories[key_id]

    def conversation(
        self, api_key: str, model: Any, tokenizer: Any, *,
        system_prompt: str | None = None,
        conversation_id: str | None = None,
    ) -> ConversationSession:
        """Return one persistent native-model conversation for this API key and thread."""
        key_id, session_key, conversation_hash = self._conversation_identity(
            api_key, conversation_id
        )
        with self._lock:
            if session_key not in self._sessions:
                user_directory = self.data_directory / key_id
                path = (
                    user_directory / "conversation.json"
                    if conversation_hash is None
                    else user_directory / "conversations" / f"{conversation_hash}.native.json"
                )
                options = {}
                if system_prompt and system_prompt.strip():
                    options["system_prompt"] = system_prompt.strip()
                self._sessions[session_key] = ConversationSession(
                    model, tokenizer, history_path=path,
                    max_history_turns=self.max_history_turns, **options,
                )
            elif system_prompt and system_prompt.strip():
                self._sessions[session_key].system_prompt = system_prompt.strip()
            return self._sessions[session_key]

    def torch_conversation(
        self,
        api_key: str,
        model: Any,
        tokenizer: Any,
        *,
        system_prompt: str | None = None,
        generator=None,
        conversation_id: str | None = None,
    ) -> Any:
        """Return one persistent PyTorch conversation with per-user shared memories."""
        from src.origin.torch_conversation import TorchConversationSession

        key_id, session_key, conversation_hash = self._conversation_identity(
            api_key, conversation_id
        )
        with self._lock:
            if session_key not in self._torch_sessions:
                user_directory = self.data_directory / key_id
                path = (
                    user_directory / "torch_conversation.json"
                    if conversation_hash is None
                    else user_directory / "conversations" / f"{conversation_hash}.torch.json"
                )
                options = {
                    "max_history_turns": self.max_history_turns,
                    "memory_store": self.memory_store(api_key),
                    "memory_limit": 3,
                }
                if system_prompt and system_prompt.strip():
                    options["system_prompt"] = system_prompt.strip()
                if generator is not None:
                    options["generator"] = generator
                self._torch_sessions[session_key] = TorchConversationSession(
                    model, tokenizer, history_path=path, **options,
                )
            elif system_prompt and system_prompt.strip():
                self._torch_sessions[session_key].system_prompt = system_prompt.strip()
            return self._torch_sessions[session_key]
