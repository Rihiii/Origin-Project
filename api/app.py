"""Authenticated, OpenAI-compatible HTTP API for the from-scratch ORIGIN model.

The API loads only ORIGIN checkpoints. It never calls a third-party model provider.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from src.origin.conversation import ConversationSession
from src.origin.transformer_language_model import TransformerLanguageModel


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class APIKeyStore:
    """Stores only SHA-256 hashes of API keys in a small SQLite database."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._lock = threading.Lock()
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, self._connect_transaction(db):
            db.execute(
                """CREATE TABLE IF NOT EXISTS api_keys (
                    key_hash TEXT PRIMARY KEY,
                    key_prefix TEXT NOT NULL,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    revoked_at TEXT
                )"""
            )

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _connect_transaction(db):
        return db

    @staticmethod
    def _hash(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def create(self, name: str) -> dict:
        raw_key = "org_live_" + secrets.token_urlsafe(32)
        prefix = raw_key[:16]
        with self._lock, closing(self._connect()) as db, self._connect_transaction(db):
            db.execute(
                "INSERT INTO api_keys (key_hash, key_prefix, name, created_at) VALUES (?, ?, ?, ?)",
                (self._hash(raw_key), prefix, name, _utc_now()),
            )
        # The raw key is returned once and is never stored.
        return {"api_key": raw_key, "key_prefix": prefix, "name": name}

    def is_valid(self, raw_key: str) -> bool:
        digest = self._hash(raw_key)
        with self._lock, closing(self._connect()) as db:
            row = db.execute(
                "SELECT key_hash FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL",
                (digest,),
            ).fetchone()
        return row is not None and hmac.compare_digest(row["key_hash"], digest)


class ORIGINEngine:
    """Loads a locally trained ORIGIN checkpoint and serves inference."""

    def __init__(self, checkpoint_path: str | Path):
        self.model, self.tokenizer = TransformerLanguageModel.load_checkpoint(checkpoint_path)
        self._inference_lock = threading.Lock()

    def reply(self, messages: list[dict], *, max_tokens: int, temperature: float) -> str:
        system_text = "\n".join(
            item["content"] for item in messages if item["role"] == "system"
        )
        turns = [
            {"role": item["role"], "content": item["content"], "created_at": _utc_now()}
            for item in messages
            if item["role"] in {"user", "assistant"}
        ]
        if not turns or turns[-1]["role"] != "user":
            raise ValueError("the last message must have role 'user'")
        latest_user = turns[-1]["content"]
        if system_text:
            turns[-1]["content"] = (
                "### システム指示:\n" + system_text + "\n\n### ユーザー:\n" + latest_user
            )
        session = ConversationSession(self.model, self.tokenizer, max_history_turns=8)
        session.turns = turns[:-1]
        with self._inference_lock:
            result = session.reply(
                turns[-1]["content"],
                max_new_tokens=max_tokens,
                temperature=temperature,
                seed=int(time.time_ns() % (2**31)),
            )
        return result["answer"]


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=16000)


class ChatCompletionRequest(BaseModel):
    model: str = "origin"
    messages: list[ChatMessage] = Field(min_length=1, max_length=64)
    max_tokens: int = Field(default=96, ge=1, le=128)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class CreateKeyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)


def create_app(engine=None, key_store: APIKeyStore | None = None) -> FastAPI:
    checkpoint_path = os.getenv("ORIGIN_CHECKPOINT_PATH", "checkpoints/origin.json")
    database_path = os.getenv("ORIGIN_API_KEYS_DB", "data/origin_api_keys.sqlite3")
    store = key_store or APIKeyStore(database_path)
    inference_engine = engine
    engine_lock = threading.Lock()

    def get_engine():
        nonlocal inference_engine
        if inference_engine is None:
            with engine_lock:
                if inference_engine is None:
                    if not Path(checkpoint_path).is_file():
                        raise HTTPException(
                            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="ORIGIN checkpoint is not configured. Set ORIGIN_CHECKPOINT_PATH.",
                        )
                    try:
                        inference_engine = ORIGINEngine(checkpoint_path)
                    except (OSError, ValueError, KeyError) as error:
                        raise HTTPException(
                            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=f"Could not load ORIGIN checkpoint: {error}",
                        ) from error
        return inference_engine

    def require_api_key(authorization: str | None = Header(default=None)):
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not token or not store.is_valid(token):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="A valid ORIGIN API key is required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return token

    app = FastAPI(
        title="ORIGIN API",
        version="0.1.0",
        description="API for the independently developed ORIGIN language model.",
    )
    app.state.key_store = store

    @app.get("/health")
    def health():
        configured = Path(checkpoint_path).is_file() if inference_engine is None else True
        return {"status": "ok", "service": "origin-api", "checkpoint_configured": configured}

    @app.get("/v1/models")
    def list_models(_: str = Depends(require_api_key)):
        return {
            "object": "list",
            "data": [{"id": "origin", "object": "model", "owned_by": "origin"}],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(
        request: ChatCompletionRequest,
        _: str = Depends(require_api_key),
        active_engine=Depends(get_engine),
    ):
        if request.model != "origin":
            raise HTTPException(status_code=404, detail="Unknown model. Use model='origin'.")
        messages = [item.model_dump() for item in request.messages]
        if messages[-1]["role"] != "user":
            raise HTTPException(status_code=422, detail="The last message must be from the user.")
        try:
            answer = active_engine.reply(
                messages, max_tokens=request.max_tokens, temperature=request.temperature
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "origin",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop",
            }],
        }

    @app.post("/admin/v1/api-keys", status_code=201)
    def create_api_key(
        request: CreateKeyRequest,
        admin_key: str | None = Header(default=None, alias="X-ORIGIN-Admin-Key"),
    ):
        configured_admin_key = os.getenv("ORIGIN_ADMIN_KEY")
        if not configured_admin_key:
            raise HTTPException(
                status_code=503,
                detail="API key creation is disabled until ORIGIN_ADMIN_KEY is configured.",
            )
        if not admin_key or not hmac.compare_digest(admin_key, configured_admin_key):
            raise HTTPException(status_code=401, detail="Invalid admin key.")
        return store.create(request.name)

    return app


app = create_app()
