"""Authenticated, OpenAI-compatible HTTP API for the from-scratch ORIGIN model.

Only ORIGIN checkpoints are loaded; no third-party model provider is called.
"""
from __future__ import annotations

import hashlib
import json
import logging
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
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.origin.conversation import ConversationSession
from api.session_store import APIUserRuntimeStore
from api.postgres_key_store import PostgresAPIKeyStore
from api.postgres_runtime_store import PostgresAPIUserRuntimeStore
from api.architect_catalog import TrustedArchitectTaskCatalog
from src.origin.model_family import list_model_profiles
from src.origin.transformer_language_model import TransformerLanguageModel


logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class APIKeyStore:
    """Stores API-key hashes and per-key request counters in SQLite."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._lock = threading.Lock()
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            with db:
                db.execute(
                    """CREATE TABLE IF NOT EXISTS api_keys (
                        key_hash TEXT PRIMARY KEY,
                        key_prefix TEXT NOT NULL,
                        name TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        revoked_at TEXT
                    )"""
                )
                db.execute(
                    """CREATE TABLE IF NOT EXISTS api_usage (
                        key_hash TEXT PRIMARY KEY,
                        request_count INTEGER NOT NULL DEFAULT 0,
                        last_request_at TEXT,
                        FOREIGN KEY(key_hash) REFERENCES api_keys(key_hash)
                    )"""
                )
                db.execute(
                    """CREATE TABLE IF NOT EXISTS api_rate_windows (
                        key_hash TEXT NOT NULL,
                        window_start INTEGER NOT NULL,
                        request_count INTEGER NOT NULL DEFAULT 0,
                        PRIMARY KEY (key_hash, window_start)
                    )"""
                )

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _hash(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def create(self, name: str) -> dict:
        raw_key = "org_live_" + secrets.token_urlsafe(32)
        prefix = raw_key[:16]
        digest = self._hash(raw_key)
        with self._lock, closing(self._connect()) as db:
            with db:
                db.execute(
                    "INSERT INTO api_keys (key_hash, key_prefix, name, created_at) VALUES (?, ?, ?, ?)",
                    (digest, prefix, name, _utc_now()),
                )
                db.execute("INSERT INTO api_usage (key_hash) VALUES (?)", (digest,))
        return {"api_key": raw_key, "key_prefix": prefix, "name": name}

    def is_valid(self, raw_key: str) -> bool:
        digest = self._hash(raw_key)
        with self._lock, closing(self._connect()) as db:
            row = db.execute(
                "SELECT key_hash FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL",
                (digest,),
            ).fetchone()
        return row is not None and hmac.compare_digest(row["key_hash"], digest)

    def record_request(self, raw_key: str) -> None:
        digest = self._hash(raw_key)
        with self._lock, closing(self._connect()) as db:
            with db:
                db.execute(
                    """INSERT INTO api_usage (key_hash, request_count, last_request_at)
                       VALUES (?, 1, ?)
                       ON CONFLICT(key_hash) DO UPDATE SET
                       request_count = request_count + 1,
                       last_request_at = excluded.last_request_at""",
                    (digest, _utc_now()),
                )

    def allow_request(self, raw_key: str, limit_per_minute: int) -> bool:
        """Atomically consume one request in the current UTC epoch-minute window."""
        if limit_per_minute < 1:
            return True
        digest = self._hash(raw_key)
        window_start = int(time.time() // 60)
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """INSERT INTO api_rate_windows (key_hash, window_start, request_count)
                   VALUES (?, ?, 1)
                   ON CONFLICT(key_hash, window_start) DO UPDATE SET
                   request_count = request_count + 1""",
                (digest, window_start),
            )
            row = db.execute(
                "SELECT request_count FROM api_rate_windows WHERE key_hash = ? AND window_start = ?",
                (digest, window_start),
            ).fetchone()
            db.execute(
                "DELETE FROM api_rate_windows WHERE window_start < ?",
                (window_start - 2,),
            )
            db.commit()
        return row["request_count"] <= limit_per_minute

    def usage(self, raw_key: str) -> dict:
        digest = self._hash(raw_key)
        with self._lock, closing(self._connect()) as db:
            row = db.execute(
                """SELECT k.key_prefix, k.name, k.created_at, u.request_count, u.last_request_at
                   FROM api_keys k LEFT JOIN api_usage u ON u.key_hash = k.key_hash
                   WHERE k.key_hash = ? AND k.revoked_at IS NULL""",
                (digest,),
            ).fetchone()
        if row is None:
            raise KeyError("API key not found")
        return dict(row)

    def list_keys(self) -> list[dict]:
        with self._lock, closing(self._connect()) as db:
            rows = db.execute(
                """SELECT k.key_prefix, k.name, k.created_at, k.revoked_at,
                          COALESCE(u.request_count, 0) AS request_count, u.last_request_at
                   FROM api_keys k LEFT JOIN api_usage u ON u.key_hash = k.key_hash
                   ORDER BY k.created_at DESC"""
            ).fetchall()
        return [dict(row) for row in rows]

    def revoke(self, key_prefix: str) -> bool:
        with self._lock, closing(self._connect()) as db:
            with db:
                cursor = db.execute(
                    """UPDATE api_keys SET revoked_at = ?
                       WHERE key_prefix = ? AND revoked_at IS NULL""",
                    (_utc_now(), key_prefix),
                )
        return cursor.rowcount > 0


class ORIGINEngine:
    """Loads a locally trained ORIGIN checkpoint and serves inference."""

    supports_persistent_runtime = True

    def __init__(self, checkpoint_path: str | Path):
        self.model, self.tokenizer = TransformerLanguageModel.load_checkpoint(checkpoint_path)
        from src.origin.knowledge import KnowledgeStore
        configured_knowledge_path = os.getenv("ORIGIN_KNOWLEDGE_PATH")
        knowledge_path = (
            Path(configured_knowledge_path).expanduser()
            if configured_knowledge_path
            else Path(__file__).resolve().parents[1] / "knowledge" / "base_ja.jsonl"
        )
        if configured_knowledge_path and not knowledge_path.is_absolute():
            knowledge_path = Path(__file__).resolve().parents[1] / knowledge_path
        self.knowledge_store = KnowledgeStore(knowledge_path)
        self._inference_lock = threading.Lock()

    def reply_with_runtime(
        self, messages: list[dict], *, max_tokens: int, temperature: float,
        runtime_store: APIUserRuntimeStore, api_key: str,
    ) -> str:
        """Generate using the API client's server-persisted history and explicit memories."""
        system_text = "\n".join(
            item["content"] for item in messages if item["role"] == "system"
        )
        turns = [
            item for item in messages
            if item["role"] in {"user", "assistant"}
        ]
        if not turns or turns[-1]["role"] != "user":
            raise ValueError("the last message must have role 'user'")
        session = runtime_store.conversation(
            api_key, self.model, self.tokenizer,
            system_prompt=system_text or None,
        )
        # Seed a new server-side session once for clients that send prior history.
        if not session.turns and len(turns) > 1:
            session.turns = [
                {"role": item["role"], "content": item["content"], "created_at": _utc_now()}
                for item in turns[:-1]
            ][-session.max_history_turns * 2:]
        with self._inference_lock:
            result = session.reply(
                turns[-1]["content"],
                memory_store=runtime_store.memory_store(api_key),
                knowledge_store=getattr(self, "knowledge_store", None),
                knowledge_limit=3,
                max_new_tokens=max_tokens,
                temperature=temperature,
                seed=int(time.time_ns() % (2**31)),
            )
        return result["answer"]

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


def _fit_torch_dialogue_prompt(tokenizer, context_size: int, messages: list[dict]) -> tuple[str, bool]:
    """Fit an API conversation by dropping oldest complete exchanges.

    ``context_size`` is the generation prompt budget: callers must pass
    ``generation_context_tokens(model)`` (320 for packed checkpoints), not
    ``model.context_size`` (384), or generation left-truncates the fitted
    prompt and cuts exchanges in the middle. The newest user message is
    retained even when it alone exceeds the budget.
    """
    from src.origin.dialogue_data import format_dialogue_prompt

    if not isinstance(context_size, int) or isinstance(context_size, bool) or context_size <= 0:
        raise ValueError("context_size must be a positive integer")
    # Torch checkpoints were SFT-trained without system prompts; a long
    # client system guide destroys generation quality, so drop it here.
    system_text = ""
    history = [
        {"role": item["role"], "content": item["content"]}
        for item in messages if item["role"] in {"user", "assistant"}
    ]
    if not history or history[-1]["role"] != "user":
        raise ValueError("the last message must have role 'user'")

    def compose(include_system: bool) -> str:
        records = ([{"role": "system", "content": system_text}]
                   if include_system and system_text else [])
        records.extend(history)
        return format_dialogue_prompt(records, include_final_assistant_prefix=True)

    include_system = bool(system_text)
    prompt = compose(include_system)
    truncated = False
    while len(tokenizer.encode(prompt)) > context_size and len(history) >= 3:
        if history[0]["role"] != "user" or history[1]["role"] != "assistant":
            break
        history = history[2:]
        truncated = True
        prompt = compose(include_system)
    if len(tokenizer.encode(prompt)) > context_size and include_system:
        include_system = False
        truncated = True
        prompt = compose(include_system)
    if len(tokenizer.encode(prompt)) > context_size:
        truncated = True
    return prompt, truncated



def _collapse_score(text: str) -> float:
    """Higher = more repetition collapse (char runs + repeated substrings)."""
    if not text:
        return 999.0
    score = 0.0
    run = 1
    for i in range(1, len(text)):
        run = run + 1 if text[i] == text[i-1] else 1
        score = max(score, run - 4)
    for n in (3, 4, 5, 6):
        grams = [text[i:i+n] for i in range(len(text)-n+1)]
        if grams:
            from collections import Counter
            top = Counter(grams).most_common(1)[0][1]
            score = max(score, (top - 2) * n / 4)
    return score

class TorchORIGINEngine:
    """Loads and serves a locally trained ORIGIN PyTorch SFT checkpoint."""

    def __init__(self, checkpoint_path: str | Path, device: str = "auto"):
        from src.origin.torch_backend import load_torch_checkpoint

        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                torch.set_num_threads(max(1, int(os.getenv("ORIGIN_TORCH_THREADS", "1"))))
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        self.device = device
        self.model, self.tokenizer = load_torch_checkpoint(checkpoint_path, device=device)
        self._inference_lock = threading.Lock()

    def _generate_once(self, prompt: str, *, max_tokens: int, temperature: float, seed: int) -> str:
        from src.origin.torch_backend import iter_generate_torch_text
        markers = ("### ユーザー:", "### ORIGIN:", "### システム:")
        text = ""
        for piece in iter_generate_torch_text(
            self.model, self.tokenizer, prompt,
            max_new_tokens=max_tokens, temperature=temperature, top_k=20, seed=seed,
        ):
            text += piece
            positions = [text.find(m) for m in markers if m in text]
            if positions:
                text = text[:min(positions)]
                break
            # Early-abort a clearly collapsed attempt instead of generating
            # all max_tokens: on Render free CPU a full collapsed generation
            # costs tens of seconds and the guard would discard it anyway.
            if len(text) >= 24 and _collapse_score(text) > 3:
                break
        return text.strip()

    def stream_reply(self, messages: list[dict], *, max_tokens: int, temperature: float):
        # Buffer the full reply and retry on repetition collapse: eval uses
        # fixed seeds on single prompts, but real clients send composite
        # prompts with random seeds, where small checkpoints collapse more
        # often than the fixed-seed evaluation suggests (2026-12-25 report).
        # SSE keepalive in the handler covers the buffering latency.
        from src.origin.torch_backend import generation_context_tokens

        prompt, _history_truncated = _fit_torch_dialogue_prompt(
            self.tokenizer, generation_context_tokens(self.model), messages
        )
        base_temp = min(temperature, 0.2)
        # At most ONE retry, and only inside a total time budget: the
        # previous 3-attempt guard made real requests take minutes on
        # Render free CPU (216s observed 2026-12-25). A retry is started
        # only if the first attempt finished fast enough that a second
        # similar generation plausibly fits the budget.
        budget = float(os.getenv("ORIGIN_GUARD_BUDGET_SECONDS", "75"))
        attempts = [(base_temp, None), (0.0, 42)]
        best = ""
        best_score = None
        started = time.perf_counter()
        with self._inference_lock:
            for index, (temp, seed) in enumerate(attempts):
                elapsed = time.perf_counter() - started
                if index > 0 and elapsed > budget * 0.6:
                    logging.getLogger("origin.inference").info(
                        "collapse_guard_retry_skipped elapsed_seconds=%.3f budget_seconds=%.0f best_score=%s",
                        elapsed, budget, best_score,
                    )
                    break
                if seed is None:
                    seed = int(time.time_ns() % (2**31))
                attempt_started = time.perf_counter()
                text = self._generate_once(
                    prompt,
                    max_tokens=max_tokens if index == 0 else min(max_tokens, 48),
                    temperature=temp, seed=seed,
                )
                score = _collapse_score(text)
                logging.getLogger("origin.inference").info(
                    "collapse_guard_attempt index=%s temperature=%s score=%.2f elapsed_seconds=%.3f total_elapsed_seconds=%.3f chars=%s",
                    index, temp, score, time.perf_counter() - attempt_started,
                    time.perf_counter() - started, len(text),
                )
                if best_score is None or score < best_score:
                    best, best_score = text, score
                # Accept a mild score without a retry: on Render free CPU
                # a retry costs as much as the first generation (cycle 99
                # took ~35s total on 2026-12-25 for a first score of 0.75,
                # and the retry scored worse, 2.50, so best-of kept the
                # first text anyway). Only clearly collapsed replies retry.
                accept_score = float(os.getenv("ORIGIN_GUARD_ACCEPT_SCORE", "1.0"))
                if score <= accept_score:
                    break
        if best:
            yield best

    def reply(self, messages: list[dict], *, max_tokens: int, temperature: float) -> str:
        return "".join(self.stream_reply(
            messages, max_tokens=max_tokens, temperature=temperature
        )).strip()


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=16000)


class ChatCompletionRequest(BaseModel):
    model: str = "origin-companion"
    messages: list[ChatMessage] = Field(min_length=1, max_length=64)
    max_tokens: int = Field(default=96, ge=1, le=3072)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    stream: bool = False


class ArchitectPlanRequest(BaseModel):
    language: Literal["python", "java", "csharp", "cpp"]
    description: str = Field(min_length=1, max_length=12000)
    constraints: list[str] = Field(default_factory=list, max_length=30)
    project_context: str = Field(default="", max_length=8000)


class ArchitectSolveRequest(BaseModel):
    task_id: str = Field(min_length=1, max_length=120)
    message: str = Field(default="", max_length=8000)
    max_attempts: int = Field(default=2, ge=1, le=4)
    candidate_count: int = Field(default=2, ge=1, le=4)


class CreateKeyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class RevokeKeyRequest(BaseModel):
    key_prefix: str = Field(min_length=8, max_length=32)


class CreateMemoryRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    category: str = Field(default="user_approved", min_length=1, max_length=80)
    tags: list[str] = Field(default_factory=list, max_length=20)
    importance: int = Field(default=3, ge=1, le=5)


def _ensure_remote_checkpoint(
    checkpoint_path: str | Path,
    *,
    url_env: str,
    sha256_env: str,
) -> None:
    """Download a pinned checkpoint at startup when it is not already present."""
    import urllib.error
    import urllib.request

    download_url = os.getenv(url_env, "").strip()
    if not download_url:
        return

    checkpoint = Path(checkpoint_path).expanduser()
    expected_sha256 = os.getenv(sha256_env, "").strip().lower()

    def file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    if checkpoint.is_file():
        # A checkpoint placed by the build (SHA-verified there) wins over
        # a stale remote URL/SHA pair; only download when missing.
        return

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint.with_name(checkpoint.name + ".download")
    last_error: Exception | None = None

    for attempt in range(6):
        try:
            request = urllib.request.Request(
                download_url,
                headers={"User-Agent": "ORIGIN-API-checkpoint-loader/1.0"},
            )
            digest = hashlib.sha256()
            with urllib.request.urlopen(request, timeout=60) as response:
                with temporary_path.open("wb") as destination:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        digest.update(chunk)
                        destination.write(chunk)

            actual_sha256 = digest.hexdigest()
            if expected_sha256 and not hmac.compare_digest(actual_sha256, expected_sha256):
                raise ValueError(
                    f"{url_env} checkpoint SHA-256 mismatch: expected "
                    f"{expected_sha256}, received {actual_sha256}"
                )
            os.replace(temporary_path, checkpoint)
            return
        except ValueError:
            temporary_path.unlink(missing_ok=True)
            raise
        except (OSError, urllib.error.URLError, TimeoutError) as error:
            last_error = error
            temporary_path.unlink(missing_ok=True)
            if attempt < 5:
                time.sleep(min(2 ** attempt, 8))

    raise RuntimeError(
        f"Could not download checkpoint configured by {url_env}: {last_error}"
    )


def _resolve_checkpoint_path(checkpoint_path: str | Path) -> str:
    """Resolve relative checkpoint paths against the repository root, not an assumed CWD."""
    path = Path(checkpoint_path).expanduser()
    if path.is_absolute():
        return str(path.resolve())
    project_root = Path(__file__).resolve().parent.parent
    candidates = ((Path.cwd() / path).resolve(), (project_root / path).resolve())
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    # Return the repository-root candidate so diagnostics identify the exact expected path.
    return str(candidates[1])


def create_app(engine=None, key_store: APIKeyStore | None = None, architect_handler_factory=None, architect_plan_generator=None) -> FastAPI:
    architect_checkpoint = os.getenv(
        "ORIGIN_ARCHITECT_CHECKPOINT_PATH",
        os.getenv("ORIGIN_CHECKPOINT_PATH", "checkpoints/origin.json"),
    )
    oracle_checkpoint = os.getenv("ORIGIN_ORACLE_CHECKPOINT_PATH", "checkpoints/origin-oracle.json")
    conversation_checkpoint = os.getenv(
        "ORIGIN_COMPANION_CHECKPOINT_PATH",
        "checkpoints/origin-companion.pt",
    )
    japanese_base_12l_checkpoint = os.getenv(
        "ORIGIN_JAPANESE_BASE_12L_CHECKPOINT_PATH",
        "checkpoints/origin-japanese-base-12l.pt",
    )
    # Resolve all relative paths against the checked-out repository, even if the
    # process working directory changes between build/runtime environments.
    architect_checkpoint = _resolve_checkpoint_path(architect_checkpoint)
    oracle_checkpoint = _resolve_checkpoint_path(oracle_checkpoint)
    conversation_checkpoint = _resolve_checkpoint_path(conversation_checkpoint)
    japanese_base_12l_checkpoint = _resolve_checkpoint_path(japanese_base_12l_checkpoint)
    # Curated selectable cycles: each name maps to its own cycle checkpoint
    # (63, 82, 99, 114, 122), restored + SHA-verified at build time. Do not
    # alias a cycle name to the architect/companion default checkpoint: the
    # default slot moves to each new best model (cycle 122 since
    # 2026-12-26), while a cycle name must keep serving that cycle.
    curated_checkpoints = {
        f"origin-cycle{cycle}": _resolve_checkpoint_path(
            os.getenv(f"ORIGIN_CYCLE{cycle}_CHECKPOINT_PATH",
                      f"checkpoints/origin-cycle{cycle}.pt"))
        for cycle in (63, 82, 99, 114, 122)
    }
    checkpoint_paths = {
        **curated_checkpoints,
        "origin-architect": architect_checkpoint,
        "origin-oracle": oracle_checkpoint,
        # Kept separate from Architect so a new Japanese conversation model can
        # be tested without replacing the currently deployed checkpoint.
        "origin-companion": conversation_checkpoint,
        "origin-japanese-base-12l": japanese_base_12l_checkpoint,
    }
    checkpoint_environment_names = {
        **{f"origin-cycle{c}": f"ORIGIN_CYCLE{c}_CHECKPOINT_PATH"
           for c in (63, 82, 99, 114, 122)},
        "origin-architect": "ORIGIN_ARCHITECT_CHECKPOINT_PATH",
        "origin-oracle": "ORIGIN_ORACLE_CHECKPOINT_PATH",
        "origin-companion": "ORIGIN_COMPANION_CHECKPOINT_PATH",
        "origin-japanese-base-12l": "ORIGIN_JAPANESE_BASE_12L_CHECKPOINT_PATH",
    }
    _ensure_remote_checkpoint(
        architect_checkpoint,
        url_env="ORIGIN_ARCHITECT_CHECKPOINT_URL",
        sha256_env="ORIGIN_ARCHITECT_CHECKPOINT_SHA256",
    )
    _ensure_remote_checkpoint(
        oracle_checkpoint,
        url_env="ORIGIN_ORACLE_CHECKPOINT_URL",
        sha256_env="ORIGIN_ORACLE_CHECKPOINT_SHA256",
    )
    _ensure_remote_checkpoint(
        conversation_checkpoint,
        url_env="ORIGIN_COMPANION_CHECKPOINT_URL",
        sha256_env="ORIGIN_COMPANION_CHECKPOINT_SHA256",
    )
    _ensure_remote_checkpoint(
        japanese_base_12l_checkpoint,
        url_env="ORIGIN_JAPANESE_BASE_12L_CHECKPOINT_URL",
        sha256_env="ORIGIN_JAPANESE_BASE_12L_CHECKPOINT_SHA256",
    )
    database_path = os.getenv("ORIGIN_API_KEYS_DB", "data/origin_api_keys.sqlite3")
    rate_limit = int(os.getenv("ORIGIN_RATE_LIMIT_PER_MINUTE", "60"))
    backend_setting = os.getenv("ORIGIN_BACKEND", "auto").strip().lower()
    torch_device = os.getenv("ORIGIN_TORCH_DEVICE", "auto").strip()
    if backend_setting not in {"auto", "native", "pytorch"}:
        raise ValueError("ORIGIN_BACKEND must be auto, native, or pytorch")
    database_url = os.getenv("ORIGIN_DATABASE_URL", "").strip()
    if key_store is not None:
        store = key_store
    elif database_url:
        store = PostgresAPIKeyStore(database_url)
    else:
        store = APIKeyStore(database_path)
    # Engines are cached by checkpoint path and capped at 2 loaded models
    # for Render free RAM;
    # least-recently-used engines are evicted and reload lazily.
    MAX_LOADED_ENGINES = 2
    inference_engines = {}
    engine_lru: list[str] = []
    if engine is not None:
        inference_engines[architect_checkpoint] = engine
        engine_lru.append(architect_checkpoint)
    engine_lock = threading.Lock()

    def get_engine(model_id: str):
        normalized_id = "origin-companion" if model_id == "origin" else model_id
        if normalized_id not in checkpoint_paths:
            raise HTTPException(status_code=404, detail=f"Unknown model: {model_id}")
        checkpoint_path = checkpoint_paths[normalized_id]
        if checkpoint_path not in inference_engines:
            if not Path(checkpoint_path).is_file():
                logging.getLogger("origin.api").error(
                    "Checkpoint file missing (model=%s, path=%s, cwd=%s, project_root=%s)",
                    normalized_id,
                    checkpoint_path,
                    Path.cwd(),
                    Path(__file__).resolve().parent.parent,
                )
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=(
                        f"{normalized_id} checkpoint is not configured. "
                        f"Set {checkpoint_environment_names[normalized_id]}."
                    ),
                )
            with engine_lock:
                if checkpoint_path not in inference_engines:
                    try:
                        use_torch = backend_setting == "pytorch" or (
                            backend_setting == "auto" and Path(checkpoint_path).suffix.lower() in {".pt", ".pth"}
                        )
                        if use_torch:
                            inference_engines[checkpoint_path] = TorchORIGINEngine(
                                checkpoint_path, device=torch_device
                            )
                        else:
                            inference_engines[checkpoint_path] = ORIGINEngine(checkpoint_path)
                    except Exception as error:
                        logging.getLogger("origin.api").exception(
                            "Model initialization failed (model=%s, backend=%s, device=%s)",
                            normalized_id, backend_setting, torch_device,
                        )
                        raise HTTPException(
                            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=f"Could not load {normalized_id} checkpoint ({type(error).__name__}): {error}",
                        ) from error
        with engine_lock:
            if checkpoint_path in engine_lru:
                engine_lru.remove(checkpoint_path)
            engine_lru.append(checkpoint_path)
            while len(engine_lru) > MAX_LOADED_ENGINES:
                evicted = engine_lru.pop(0)
                if evicted != checkpoint_path:
                    inference_engines.pop(evicted, None)
            return inference_engines[checkpoint_path]

    def available_model_ids():
        available = []
        for model_id, checkpoint_path in checkpoint_paths.items():
            if checkpoint_path in inference_engines or Path(checkpoint_path).is_file():
                available.append(model_id)
        # Backward compatibility for older iOS clients that still request "origin".
        if "origin-companion" in available:
            available.append("origin")
        return available

    def require_api_key(authorization: str | None = Header(default=None)):
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not token or not store.is_valid(token):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="A valid ORIGIN API key is required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return token

    def require_admin_key(
        admin_key: str | None = Header(default=None, alias="X-ORIGIN-Admin-Key"),
    ):
        configured = os.getenv("ORIGIN_ADMIN_KEY")
        if not configured:
            raise HTTPException(status_code=503, detail="Admin API is disabled until ORIGIN_ADMIN_KEY is configured.")
        if not admin_key or not hmac.compare_digest(admin_key, configured):
            raise HTTPException(status_code=401, detail="Invalid admin key.")
        return True

    def enforce_rate_limit(api_key: str = Depends(require_api_key)):
        if not store.allow_request(api_key, rate_limit):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Try again in the next minute.",
                headers={"Retry-After": str(60 - int(time.time()) % 60)},
            )
        return api_key

    # Preload the architect engine (used by the chat apps) in the
    # background so the first request after deploy/wake does not pay
    # torch import + checkpoint load latency.
    def _warmup_architect() -> None:
        try:
            started = time.perf_counter()
            get_engine("origin-architect")
            logging.getLogger("origin.api").info(
                "architect engine warmup completed elapsed_seconds=%.3f",
                time.perf_counter() - started,
            )
        except Exception:
            logging.getLogger("origin.api").exception("architect engine warmup failed")

    threading.Thread(target=_warmup_architect, name="origin-warmup", daemon=True).start()

    app = FastAPI(
        title="ORIGIN API",
        version="0.3.0",
        description="API for the independently developed ORIGIN language model.",
    )

    # Browser clients must opt in explicitly. Native iOS clients do not use CORS.
    allowed_origins = [
        origin.strip().rstrip("/")
        for origin in os.getenv(
            "ORIGIN_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
        max_age=600,
    )
    app.state.key_store = store
    runtime_store = (
        PostgresAPIUserRuntimeStore(database_url)
        if database_url
        else APIUserRuntimeStore(os.getenv("ORIGIN_API_USER_DATA_DIR", "data/api_users"))
    )
    app.state.runtime_store = runtime_store
    app.state.architect_handler_factory = architect_handler_factory
    app.state.architect_plan_generator = architect_plan_generator
    app.state.architect_catalog = None
    app.state.architect_catalog_lock = threading.Lock()

    @app.get("/admin", include_in_schema=False)
    def admin_dashboard():
        dashboard_path = Path(__file__).resolve().parent.parent / "dashboard" / "index.html"
        if not dashboard_path.is_file():
            raise HTTPException(status_code=404, detail="Admin dashboard is not installed.")
        return FileResponse(dashboard_path, media_type="text/html")

    @app.get("/health")
    def health():
        architect_configured = (
            architect_checkpoint in inference_engines
            or Path(architect_checkpoint).is_file()
        )
        oracle_configured = (
            oracle_checkpoint in inference_engines
            or Path(oracle_checkpoint).is_file()
        )
        conversation_configured = (
            conversation_checkpoint in inference_engines
            or Path(conversation_checkpoint).is_file()
        )
        japanese_base_12l_configured = (
            japanese_base_12l_checkpoint in inference_engines
            or Path(japanese_base_12l_checkpoint).is_file()
        )
        return {
            "status": "ok",
            "service": "origin-api",
            "checkpoint_configured": architect_configured,
            "models": {
                "origin-architect": architect_configured,
                "origin-oracle": oracle_configured,
                "origin-companion": conversation_configured,
                "origin-japanese-base-12l": japanese_base_12l_configured,
                **{model_id: Path(path).is_file()
                   for model_id, path in curated_checkpoints.items()},
            },
            "checkpoint_diagnostics": {
                model_id: {
                    "exists": Path(checkpoint_path).is_file(),
                    "path": checkpoint_path,
                    "size_bytes": Path(checkpoint_path).stat().st_size if Path(checkpoint_path).is_file() else None,
                }
                for model_id, checkpoint_path in checkpoint_paths.items()
            },
            "backend": backend_setting,
        }

    @app.get("/v1/models")
    def list_models(_: str = Depends(require_api_key)):
        return {
            "object": "list",
            "data": [
                {"id": model_id, "object": "model", "owned_by": "origin"}
                for model_id in available_model_ids()
            ],
        }

    @app.get("/v1/model-profiles")
    def list_model_profiles_endpoint(_: str = Depends(require_api_key)):
        """List specialist plans without implying their checkpoints are trained."""
        profiles = list_model_profiles()
        return {
            "object": "list",
            "data": profiles,
            "available_model_ids": available_model_ids(),
            "note": (
                "Only checkpoint-backed model IDs are exposed for inference. "
                "Origin Oracle and the experimental conversation model remain unavailable "
                "until a checkpoint is configured for each model."
            ),
        }

    @app.get("/v1/usage")
    def get_usage(api_key: str = Depends(require_api_key)):
        return {"object": "usage", **store.usage(api_key)}

    @app.get("/v1/memories")
    def list_user_memories(api_key: str = Depends(require_api_key)):
        memories = runtime_store.memory_store(api_key).list_memories()
        return {"object": "list", "data": memories}

    @app.post("/v1/memories", status_code=201)
    def create_user_memory(
        request: CreateMemoryRequest,
        api_key: str = Depends(require_api_key),
    ):
        """Save a memory only after an explicit authenticated API request."""
        memory = runtime_store.memory_store(api_key).add(
            request.content,
            category=request.category,
            tags=request.tags,
            importance=request.importance,
            metadata={"source": "explicit_api_request"},
        )
        return {"object": "memory", "data": memory}

    @app.delete("/v1/memories/{memory_id}")
    def delete_user_memory(
        memory_id: str,
        api_key: str = Depends(require_api_key),
    ):
        deleted = runtime_store.memory_store(api_key).delete(memory_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Memory not found.")
        return {"deleted": True, "id": memory_id}

    def get_architect_catalog() -> TrustedArchitectTaskCatalog:
        if app.state.architect_catalog is None:
            catalog_path = os.getenv("ORIGIN_ARCHITECT_TASKS_PATH", "data/architect_tasks.jsonl")
            with app.state.architect_catalog_lock:
                if app.state.architect_catalog is None:
                    app.state.architect_catalog = TrustedArchitectTaskCatalog(catalog_path)
        return app.state.architect_catalog

    @app.post("/v1/architect/plan")
    def plan_architect_task(request: ArchitectPlanRequest, api_key: str = Depends(enforce_rate_limit)):
        """Turn an arbitrary software request into an explicitly unverified engineering plan."""
        from src.origin.architect_intake import build_architect_intake_prompt, parse_architect_intake
        try:
            prompt = build_architect_intake_prompt(
                request.description, language=request.language,
                constraints=request.constraints, project_context=request.project_context,
            )
        except (TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        active_engine = get_engine("origin-architect")
        if not isinstance(active_engine, ORIGINEngine):
            raise HTTPException(status_code=501, detail="Architect intake planning currently requires the native Transformer backend.")
        token_count = len(active_engine.tokenizer.encode(prompt))
        if token_count >= active_engine.model.context_size:
            raise HTTPException(status_code=422, detail="Architect planning prompt exceeds the model context window. Reduce project context or use a larger-context checkpoint.")
        generator = app.state.architect_plan_generator
        if generator is None:
            from src.origin.generation import generate_text
            generator = generate_text
        try:
            with active_engine._inference_lock:
                raw = generator(
                    active_engine.model, active_engine.tokenizer, prompt,
                    max_new_tokens=min(1400, active_engine.model.context_size - token_count),
                    temperature=0.25, top_k=1, seed=42,
                )
            if not isinstance(raw, str):
                raise TypeError("Architect plan generator must return text")
            generated = raw[len(prompt):] if raw.startswith(prompt) else raw
            plan = parse_architect_intake(generated)
        except (TypeError, ValueError) as error:
            raise HTTPException(status_code=502, detail=f"Architect returned an invalid plan: {error}") from error
        except (RuntimeError, OSError) as error:
            raise HTTPException(status_code=503, detail=f"Architect planning failed: {error}") from error
        store.record_request(api_key)
        return {
            "object": "origin.architect.plan",
            "plan_id": "plan-" + uuid.uuid4().hex,
            "language": request.language,
            "data": plan,
        }

    @app.get("/v1/architect/tasks")
    def list_architect_tasks(api_key: str = Depends(require_api_key)):
        try:
            tasks = get_architect_catalog().list_public()
        except FileNotFoundError as error:
            raise HTTPException(status_code=503, detail="Trusted Architect task catalog is not configured on this host.") from error
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=503, detail=f"Trusted task catalog is invalid: {error}") from error
        return {"object": "list", "data": tasks}

    @app.post("/v1/architect/solve")
    def solve_architect_task(request: ArchitectSolveRequest, api_key: str = Depends(enforce_rate_limit)):
        try:
            catalog = get_architect_catalog()
            trusted_task = catalog.get(request.task_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail="Unknown trusted Architect task ID.") from error
        except FileNotFoundError as error:
            raise HTTPException(status_code=503, detail="Trusted Architect task catalog is not configured on this host.") from error
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=503, detail=f"Trusted task catalog is invalid: {error}") from error
        active_engine = get_engine("origin-architect")
        if not isinstance(active_engine, ORIGINEngine):
            raise HTTPException(status_code=501, detail="Verified Architect reasoning is currently supported only by the native Transformer backend.")
        factory = app.state.architect_handler_factory
        if factory is None:
            from src.origin.architect_reasoning import create_reasoning_architect_handler
            factory = create_reasoning_architect_handler
        key_digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
        user_directory = runtime_store.data_directory / key_digest
        user_directory.mkdir(parents=True, exist_ok=True)
        from src.origin.architect_lessons import ArchitectLessonStore
        handler = factory(
            active_engine.model, active_engine.tokenizer,
            task_provider=catalog.provider(request.task_id),
            max_attempts=request.max_attempts, candidate_count=request.candidate_count,
            timeout_seconds=float(os.getenv("ORIGIN_ARCHITECT_TIMEOUT_SECONDS", "20")),
            lesson_store=ArchitectLessonStore(user_directory / "architect_lessons.json"),
            memory_store=runtime_store.memory_store(api_key),
        )
        try:
            with active_engine._inference_lock:
                result = handler(request.message or "Implement the trusted task exactly as specified.", language=trusted_task["language"], history=[])
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except (TypeError, RuntimeError, OSError) as error:
            raise HTTPException(status_code=503, detail=f"Architect execution failed: {error}") from error
        store.record_request(api_key)
        return {"object": "origin.architect.result", "task_id": request.task_id, "data": result}

    @app.post("/v1/chat/completions")
    def chat_completions(
        request: ChatCompletionRequest,
        api_key: str = Depends(enforce_rate_limit),
    ):
        active_engine = get_engine(request.model)
        # Packed target_block is 64; capping here avoids a second
        # packed block (full 320-token cache rebuild) per reply and
        # keeps Render free CPU latency bounded. Curated replies are short.
        request.max_tokens = min(request.max_tokens, 64)
        messages = [item.model_dump() for item in request.messages]
        if messages[-1]["role"] != "user":
            raise HTTPException(status_code=422, detail="The last message must be from the user.")
        completion_id = "chatcmpl-" + uuid.uuid4().hex
        created_at = int(time.time())

        def generate_answer():
            started = time.perf_counter()
            logging.getLogger("origin.inference").info(
                "inference_started completion_id=%s model=%s stream=%s max_tokens=%s",
                completion_id, request.model, request.stream, request.max_tokens,
            )
            try:
                if getattr(type(active_engine), "supports_persistent_runtime", False) is True:
                    answer = active_engine.reply_with_runtime(
                        messages, max_tokens=request.max_tokens,
                        temperature=request.temperature,
                        runtime_store=runtime_store, api_key=api_key,
                    )
                else:
                    answer = active_engine.reply(
                        messages, max_tokens=request.max_tokens, temperature=request.temperature
                    )
            except Exception:
                logging.getLogger("origin.inference").exception(
                    "inference_failed completion_id=%s model=%s elapsed_seconds=%.3f",
                    completion_id, request.model, time.perf_counter() - started,
                )
                raise
            logging.getLogger("origin.inference").info(
                "inference_completed completion_id=%s model=%s elapsed_seconds=%.3f answer_chars=%s",
                completion_id, request.model, time.perf_counter() - started, len(answer),
            )
            return answer

        if request.stream:
            stream_method = getattr(active_engine, "stream_reply", None)
            if stream_method is None:
                try:
                    answer = generate_answer()
                except ValueError as error:
                    raise HTTPException(status_code=422, detail=str(error)) from error
                pieces = (answer[offset:offset + 12] for offset in range(0, len(answer), 12))
            else:
                try:
                    pieces = stream_method(
                        messages, max_tokens=request.max_tokens, temperature=request.temperature
                    )
                except ValueError as error:
                    raise HTTPException(status_code=422, detail=str(error)) from error
            store.record_request(api_key)

            def event_stream():
                # Run generation in a worker thread and emit SSE keepalive
                # comments while waiting, so slow first-token / model-load
                # latency on Render free does not trip client/proxy idle
                # timeouts (2026-12-24 timeout report).
                import queue as _queue
                _q: _queue.Queue = _queue.Queue()
                def _produce():
                    try:
                        for _piece in pieces:
                            _q.put(("piece", _piece))
                        _q.put(("done", None))
                    except BaseException as _err:  # noqa: BLE001
                        _q.put(("error", _err))
                threading.Thread(target=_produce, name="origin-stream", daemon=True).start()
                def _pieces_with_keepalive():
                    while True:
                        try:
                            _kind, _value = _q.get(timeout=10)
                        except _queue.Empty:
                            yield None  # keepalive marker
                            continue
                        if _kind == "done":
                            return
                        if _kind == "error":
                            raise _value
                        yield _value
                stream_started = time.perf_counter()
                first_piece_at = None
                base = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_at,
                    "model": request.model,
                }
                role_event = {
                    **base,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                yield "data: " + json.dumps(role_event, ensure_ascii=False) + "\n\n"
                try:
                    for piece in _pieces_with_keepalive():
                        if piece is None:
                            yield ": keepalive\n\n"
                            continue
                        if not piece:
                            continue
                        if first_piece_at is None:
                            first_piece_at = time.perf_counter()
                            logging.getLogger("origin.inference").info(
                                "inference_first_piece completion_id=%s model=%s elapsed_seconds=%.3f",
                                completion_id, request.model, first_piece_at - stream_started,
                            )
                        chunk = {
                            **base,
                            "choices": [{
                                "index": 0,
                                "delta": {"content": piece},
                                "finish_reason": None,
                            }],
                        }
                        yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
                    finish_event = {
                        **base,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    yield "data: " + json.dumps(finish_event, ensure_ascii=False) + "\n\n"
                    yield "data: [DONE]\n\n"
                    logging.getLogger("origin.inference").info(
                        "inference_stream_completed completion_id=%s model=%s elapsed_seconds=%.3f first_piece_seconds=%s",
                        completion_id, request.model, time.perf_counter() - stream_started,
                        None if first_piece_at is None else round(first_piece_at - stream_started, 3),
                    )
                except Exception:
                    logging.getLogger("origin.inference").exception(
                        "inference_stream_failed completion_id=%s model=%s elapsed_seconds=%.3f",
                        completion_id, request.model, time.perf_counter() - stream_started,
                    )
                    raise

            return StreamingResponse(
                event_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            answer = generate_answer()
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        store.record_request(api_key)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created_at,
            "model": request.model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop",
            }],
        }

    @app.post("/admin/v1/api-keys", status_code=201)
    def create_api_key(
        request: CreateKeyRequest,
        _: bool = Depends(require_admin_key),
    ):
        return store.create(request.name)

    @app.get("/admin/v1/api-keys")
    def list_api_keys(_: bool = Depends(require_admin_key)):
        return {"object": "list", "data": store.list_keys()}

    @app.post("/admin/v1/api-keys/revoke")
    def revoke_api_key(
        request: RevokeKeyRequest,
        _: bool = Depends(require_admin_key),
    ):
        if not store.revoke(request.key_prefix):
            raise HTTPException(status_code=404, detail="Active API key not found.")
        return {"revoked": True, "key_prefix": request.key_prefix}

    return app


app = create_app()
