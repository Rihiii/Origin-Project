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

    def conversation(self, api_key: str, model: Any, tokenizer: Any, *,
                     system_prompt: str | None = None) -> ConversationSession:
        """Return the persistent native-model conversation for one API key."""
        key_id = self._key_id(api_key)
        with self._lock:
            if key_id not in self._sessions:
                path = self.data_directory / key_id / "conversation.json"
                options = {}
                if system_prompt and system_prompt.strip():
                    options["system_prompt"] = system_prompt.strip()
                self._sessions[key_id] = ConversationSession(
                    model, tokenizer, history_path=path,
                    max_history_turns=self.max_history_turns, **options,
                )
            elif system_prompt and system_prompt.strip():
                self._sessions[key_id].system_prompt = system_prompt.strip()
            return self._sessions[key_id]

    def torch_conversation(
        self,
        api_key: str,
        model: Any,
        tokenizer: Any,
        *,
        system_prompt: str | None = None,
        generator=None,
    ) -> Any:
        """Return the persistent PyTorch conversation and explicit memory for one API key."""
        from src.origin.torch_conversation import TorchConversationSession

        key_id = self._key_id(api_key)
        with self._lock:
            if key_id not in self._torch_sessions:
                path = self.data_directory / key_id / "torch_conversation.json"
                options = {
                    "max_history_turns": self.max_history_turns,
                    "memory_store": self.memory_store(api_key),
                    "memory_limit": 3,
                }
                if system_prompt and system_prompt.strip():
                    options["system_prompt"] = system_prompt.strip()
                if generator is not None:
                    options["generator"] = generator
                self._torch_sessions[key_id] = TorchConversationSession(
                    model, tokenizer, history_path=path, **options,
                )
            elif system_prompt and system_prompt.strip():
                self._torch_sessions[key_id].system_prompt = system_prompt.strip()
            return self._torch_sessions[key_id]
