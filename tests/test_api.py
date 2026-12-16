"""Security and contract tests for the ORIGIN HTTP API."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import APIKeyStore, ORIGINEngine, TorchORIGINEngine, _fit_torch_dialogue_prompt, create_app


class FakeEngine:
    def reply(self, messages, *, max_tokens, temperature):
        return f"ORIGIN received: {messages[-1]['content']}"

class StreamingFakeEngine(FakeEngine):
    def stream_reply(self, messages, *, max_tokens, temperature):
        answer = self.reply(messages, max_tokens=max_tokens, temperature=temperature)
        for offset in range(0, len(answer), 4):
            yield answer[offset:offset + 4]


class PersistentRuntimeFakeEngine(FakeEngine):
    supports_persistent_runtime = True

    def reply_with_runtime(self, messages, *, max_tokens, temperature, runtime_store, api_key, conversation_id=None):
        self.last_conversation_id = conversation_id
        runtime_store.memory_store(api_key).add(
            "runtime dispatch marker", category="test"
        )
        return "persistent runtime response"


class ORIGINAPITests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.runtime_env = patch.dict(
            os.environ,
            {"ORIGIN_API_USER_DATA_DIR": str(Path(self.temp_dir.name) / "api_users")},
        )
        self.runtime_env.start()
        self.database = Path(self.temp_dir.name) / "keys.sqlite3"
        self.store = APIKeyStore(self.database)
        created = self.store.create("test client")
        self.key = created["api_key"]
        self.prefix = created["key_prefix"]
        self.client = TestClient(create_app(engine=FakeEngine(), key_store=self.store))

    def tearDown(self):
        self.client.close()
        self.runtime_env.stop()
        self.temp_dir.cleanup()

    def test_native_engine_loads_both_curated_knowledge_packs_by_default(self):
        with patch.dict(os.environ, {"ORIGIN_KNOWLEDGE_PATH": ""}):
            with patch(
                "src.origin.transformer_language_model.TransformerLanguageModel.load_checkpoint",
                return_value=(object(), object()),
            ):
                engine = ORIGINEngine("unused-checkpoint.json")
        stats = engine.knowledge_store.stats()
        self.assertEqual(stats["records"], 148)
        self.assertEqual(stats["categories"]["conversation"], 26)
        self.assertIn("security", stats["categories"])
        self.assertIn("programming-language", stats["categories"])

    def test_knowledge_path_environment_supports_multiple_packs(self):
        first = Path(self.temp_dir.name) / "first.jsonl"
        second = Path(self.temp_dir.name) / "second.jsonl"
        records = [
            {
                "id": "first", "title": "First pack", "category": "test",
                "language": "en", "tags": ["first"], "content": "First record.",
                "source": "ORIGIN test", "license": "CC0-1.0", "version": 1,
            },
            {
                "id": "second", "title": "Second pack", "category": "test",
                "language": "en", "tags": ["second"], "content": "Second record.",
                "source": "ORIGIN test", "license": "CC0-1.0", "version": 1,
            },
        ]
        first.write_text(json.dumps(records[0]) + "\n", encoding="utf-8")
        second.write_text(json.dumps(records[1]) + "\n", encoding="utf-8")
        configured = os.pathsep.join((str(first), str(second)))
        with patch.dict(os.environ, {"ORIGIN_KNOWLEDGE_PATH": configured}):
            with patch(
                "src.origin.transformer_language_model.TransformerLanguageModel.load_checkpoint",
                return_value=(object(), object()),
            ):
                engine = ORIGINEngine("unused-checkpoint.json")
        self.assertEqual(engine.knowledge_store.stats()["records"], 2)

    def test_supabase_database_url_selects_postgres_api_key_store(self):
        from unittest.mock import sentinel
        with patch.dict(os.environ, {"ORIGIN_DATABASE_URL": "postgresql://example.invalid/origin"}):
            with patch("api.app.PostgresAPIKeyStore", return_value=sentinel.postgres_store) as postgres_store:
                client = TestClient(create_app(engine=FakeEngine()))
                try:
                    self.assertIs(client.app.state.key_store, sentinel.postgres_store)
                    postgres_store.assert_called_once_with("postgresql://example.invalid/origin")
                finally:
                    client.close()

    def test_injected_key_store_takes_precedence_over_supabase_environment(self):
        with patch.dict(os.environ, {"ORIGIN_DATABASE_URL": "postgresql://example.invalid/origin"}):
            client = TestClient(create_app(engine=FakeEngine(), key_store=self.store))
            try:
                self.assertIs(client.app.state.key_store, self.store)
            finally:
                client.close()

    def test_health_is_public(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["service"], "origin-api")

    def test_admin_dashboard_is_served(self):
        response = self.client.get("/admin")
        self.assertEqual(response.status_code, 200)
        self.assertIn("ORIGIN Developer Console", response.text)

    def test_architect_task_catalog_requires_authentication(self):
        response = self.client.get("/v1/architect/tasks")
        self.assertEqual(response.status_code, 401)

    def test_architect_task_catalog_returns_clear_unconfigured_status(self):
        with patch.dict(os.environ, {"ORIGIN_ARCHITECT_TASKS_PATH": str(Path(self.temp_dir.name) / "missing.jsonl")}):
            client = TestClient(create_app(engine=FakeEngine(), key_store=self.store))
            try:
                response = client.get(
                    "/v1/architect/tasks",
                    headers={"Authorization": f"Bearer {self.key}"},
                )
            finally:
                client.close()
        self.assertEqual(response.status_code, 503)
        self.assertIn("not configured", response.json()["detail"])

    def test_free_form_architect_plan_endpoint_returns_unverified_structured_plan(self):
        class Model:
            vocabulary_size = 32
            context_size = 4096
        class Tokenizer:
            def encode(self, value):
                return list(value)
        engine = object.__new__(ORIGINEngine)
        engine.model = Model()
        engine.tokenizer = Tokenizer()
        engine._inference_lock = __import__("threading").Lock()
        plan = {
            "summary": "Create a Python calculator.",
            "requirements": ["Add two numbers."],
            "assumptions": [],
            "open_questions": [],
            "architecture": ["Keep arithmetic separate from CLI parsing."],
            "files_to_create": [{"path": "src/calculator.py", "purpose": "Core operations."}],
            "implementation_steps": ["Implement addition."],
            "test_plan": ["Test positive and negative values."],
            "risks": ["Invalid input."],
        }
        observed = {}
        def generator(model, tokenizer, prompt, **kwargs):
            observed["prompt"] = prompt
            observed["kwargs"] = kwargs
            return prompt + json.dumps(plan)
        client = TestClient(create_app(
            engine=engine, key_store=self.store, architect_plan_generator=generator
        ))
        try:
            response = client.post(
                "/v1/architect/plan",
                headers={"Authorization": f"Bearer {self.key}"},
                json={
                    "language": "python",
                    "description": "Create a calculator.",
                    "constraints": ["No third-party dependencies."],
                },
            )
        finally:
            client.close()
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["object"], "origin.architect.plan")
        self.assertEqual(body["data"]["verification_status"], "draft_unverified")
        self.assertEqual(body["data"]["files_to_create"][0]["path"], "src/calculator.py")
        self.assertIn("untrusted user data", observed["prompt"])
        self.assertEqual(observed["kwargs"]["top_k"], 1)

    def test_free_form_architect_plan_rejects_missing_authentication(self):
        response = self.client.post(
            "/v1/architect/plan",
            json={"language": "python", "description": "Make an app."},
        )
        self.assertEqual(response.status_code, 401)

    def test_verified_architect_endpoint_uses_host_catalog_and_per_key_stores(self):
        catalog_path = Path(self.temp_dir.name) / "trusted_tasks.jsonl"
        trusted = {
            "id": "python-add", "language": "python", "category": "fundamentals",
            "difficulty": "easy", "task_type": "implementation",
            "prompt": "Implement add(a, b).",
            "starter_code": "def add(a, b):\n    pass\n",
            "tests": "HOST_TRUSTED_TEST_SOURCE",
        }
        catalog_path.write_text(json.dumps(trusted) + "\n", encoding="utf-8")
        class Model:
            vocabulary_size = 32
            context_size = 2048
        class Tokenizer:
            def encode(self, value): return list(value)
        engine = object.__new__(ORIGINEngine)
        engine.model = Model()
        engine.tokenizer = Tokenizer()
        engine._inference_lock = __import__("threading").Lock()
        observed = {}
        def handler_factory(model, tokenizer, **kwargs):
            def handler(message, *, language, history):
                supplied = kwargs["task_provider"](message, language=language, history=history)
                observed["tests"] = supplied["tests"]
                observed["prompt"] = supplied["prompt"]
                observed["memory_store"] = kwargs["memory_store"]
                return {"verified": False, "execution_status": "sandbox_unavailable"}
            return handler
        with patch.dict(os.environ, {
            "ORIGIN_ARCHITECT_TASKS_PATH": str(catalog_path),
            "ORIGIN_API_USER_DATA_DIR": str(Path(self.temp_dir.name) / "api_users"),
        }):
            client = TestClient(create_app(engine=engine, key_store=self.store, architect_handler_factory=handler_factory))
            try:
                response = client.post(
                    "/v1/architect/solve",
                    headers={"Authorization": f"Bearer {self.key}"},
                    json={"task_id": "python-add", "message": "also handle negatives"},
                )
            finally:
                client.close()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(observed["tests"], "HOST_TRUSTED_TEST_SOURCE")
        self.assertIn("also handle negatives", observed["prompt"])
        self.assertIsNotNone(observed["memory_store"])
        self.assertFalse(response.json()["data"]["verified"])

    def test_streaming_chat_uses_persistent_runtime_and_forwards_conversation_id(self):
        engine = PersistentRuntimeFakeEngine()
        client = TestClient(create_app(engine=engine, key_store=self.store))
        try:
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.key}"},
                json={
                    "model": "origin-architect",
                    "conversation_id": "ios-thread-001",
                    "stream": True,
                    "messages": [{"role": "user", "content": "こんにちは"}],
                },
            )
        finally:
            client.close()
        self.assertEqual(response.status_code, 200, response.text)
        streamed_text = []
        for line in response.text.splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            streamed_text.append(
                event.get("choices", [{}])[0].get("delta", {}).get("content", "")
            )
        self.assertEqual("".join(streamed_text), "persistent runtime response")
        self.assertEqual(engine.last_conversation_id, "ios-thread-001")

    def test_chat_requires_api_key(self):
        response = self.client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "こんにちは"}]},
        )
        self.assertEqual(response.status_code, 401)

    def test_model_profiles_are_visible_but_not_advertised_as_available_checkpoints(self):
        response = self.client.get(
            "/v1/model-profiles", headers={"Authorization": f"Bearer {self.key}"}
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["available_model_ids"], ["origin-architect"])
        profiles = {item["id"]: item for item in body["data"]}
        self.assertEqual(profiles["origin-architect"]["status"], "first_specialist")
        self.assertEqual(profiles["origin-oracle"]["status"], "second_specialist")
        self.assertIn("checkpoint is configured", body["note"])

    def test_model_list_exposes_checkpoint_backed_architect_alias(self):
        response = self.client.get(
            "/v1/models", headers={"Authorization": f"Bearer {self.key}"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual([item["id"] for item in response.json()["data"]], ["origin-architect"])

    def test_oracle_routes_to_its_configured_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "oracle.json"
            checkpoint.write_text("configured", encoding="utf-8")
            with patch.dict(os.environ, {"ORIGIN_ORACLE_CHECKPOINT_PATH": str(checkpoint)}):
                with patch("api.app.ORIGINEngine") as oracle_engine:
                    oracle_engine.return_value.reply.return_value = "Oracle response"
                    client = TestClient(create_app(engine=FakeEngine(), key_store=self.store))
                    try:
                        models = client.get(
                            "/v1/models", headers={"Authorization": f"Bearer {self.key}"}
                        )
                        self.assertEqual(
                            [item["id"] for item in models.json()["data"]],
                            ["origin-architect", "origin-oracle"],
                        )
                        response = client.post(
                            "/v1/chat/completions",
                            headers={"Authorization": f"Bearer {self.key}"},
                            json={
                                "model": "origin-oracle",
                                "messages": [{"role": "user", "content": "深く考えて"}],
                            },
                        )
                    finally:
                        client.close()
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["model"], "origin-oracle")
                    self.assertEqual(
                        response.json()["choices"][0]["message"]["content"],
                        "Oracle response",
                    )
                    oracle_engine.assert_called_once_with(str(checkpoint))

    def test_oracle_model_requires_its_own_checkpoint(self):
        response = self.client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json={
                "model": "origin-oracle",
                "messages": [{"role": "user", "content": "こんにちは"}],
            },
        )
        self.assertEqual(response.status_code, 503)
        self.assertIn("ORIGIN_ORACLE_CHECKPOINT_PATH", response.json()["detail"])

    def test_model_profiles_require_api_key(self):
        response = self.client.get("/v1/model-profiles")
        self.assertEqual(response.status_code, 401)

    def test_openai_compatible_chat_response_and_usage(self):
        response = self.client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json={"model": "origin", "messages": [{"role": "user", "content": "こんにちは"}]},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["object"], "chat.completion")
        self.assertEqual(body["choices"][0]["message"]["content"], "ORIGIN received: こんにちは")
        usage = self.client.get("/v1/usage", headers={"Authorization": f"Bearer {self.key}"})
        self.assertEqual(usage.status_code, 200)
        self.assertEqual(usage.json()["request_count"], 1)

    def test_streaming_chat_returns_openai_compatible_sse_deltas(self):
        response = self.client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json={
                "model": "origin",
                "stream": True,
                "messages": [{"role": "user", "content": "こんにちは"}],
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/event-stream", response.headers["content-type"])
        self.assertIn("data: [DONE]", response.text)
        payloads = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        content = "".join(
            item["choices"][0]["delta"].get("content", "")
            for item in payloads
        )
        self.assertEqual(content, "ORIGIN received: こんにちは")
        self.assertTrue(any(
            item["choices"][0].get("finish_reason") == "stop"
            for item in payloads
        ))

    def test_streaming_uses_engine_token_iterator_before_response_finishes(self):
        client = TestClient(create_app(engine=StreamingFakeEngine(), key_store=self.store))
        try:
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.key}"},
                json={
                    "model": "origin",
                    "stream": True,
                    "messages": [{"role": "user", "content": "stream test"}],
                },
            )
            self.assertEqual(response.status_code, 200)
            deltas = [
                json.loads(line[6:])["choices"][0]["delta"].get("content", "")
                for line in response.text.splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
            self.assertGreater(len([part for part in deltas if part]), 1)
            self.assertEqual("".join(deltas), "ORIGIN received: stream test")
        finally:
            client.close()

    def test_per_key_rate_limit_returns_429(self):
        with patch.dict(os.environ, {"ORIGIN_RATE_LIMIT_PER_MINUTE": "1"}):
            limited_client = TestClient(create_app(engine=FakeEngine(), key_store=self.store))
        headers = {"Authorization": f"Bearer {self.key}"}
        payload = {"model": "origin", "messages": [{"role": "user", "content": "test"}]}
        first = limited_client.post("/v1/chat/completions", headers=headers, json=payload)
        second = limited_client.post("/v1/chat/completions", headers=headers, json=payload)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 429)
        self.assertIn("Retry-After", second.headers)
        limited_client.close()


    def test_chat_completion_passes_conversation_id_to_persistent_runtime(self):
        class ConversationIDEngine(PersistentRuntimeFakeEngine):
            def reply_with_runtime(self, messages, *, max_tokens, temperature, runtime_store, api_key, conversation_id=None):
                self.received_conversation_id = conversation_id
                return "thread isolated"

        engine = ConversationIDEngine()
        client = TestClient(create_app(engine=engine, key_store=self.store))
        try:
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.key}"},
                json={
                    "conversation_id": "project-chat-01",
                    "messages": [{"role": "user", "content": "続きから話そう"}],
                },
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(
                response.json()["choices"][0]["message"]["content"],
                "thread isolated",
            )
            self.assertEqual(engine.received_conversation_id, "project-chat-01")
        finally:
            client.close()

    def test_chat_completion_rejects_invalid_conversation_id(self):
        response = self.client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json={
                "conversation_id": "",
                "messages": [{"role": "user", "content": "こんにちは"}],
            },
        )
        self.assertEqual(response.status_code, 422)

    def test_pytorch_checkpoint_extension_selects_torch_engine(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "trained.pt"
            checkpoint.write_bytes(b"test checkpoint placeholder")
            with patch.dict(os.environ, {
                "ORIGIN_CHECKPOINT_PATH": str(checkpoint),
                "ORIGIN_BACKEND": "auto",
                "ORIGIN_TORCH_DEVICE": "cpu",
            }):
                with patch("api.app.TorchORIGINEngine") as torch_engine:
                    torch_engine.return_value.reply.return_value = "PyTorch response"
                    client = TestClient(create_app(key_store=self.store))
                    try:
                        response = client.post(
                            "/v1/chat/completions",
                            headers={"Authorization": f"Bearer {self.key}"},
                            json={"model": "origin", "messages": [{"role": "user", "content": "hello"}]},
                        )
                    finally:
                        client.close()
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(
                        response.json()["choices"][0]["message"]["content"],
                        "PyTorch response",
                    )
                    torch_engine.assert_called_once_with(str(checkpoint), device="cpu")

    def test_pytorch_backend_can_be_selected_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.json"
            checkpoint.write_text("placeholder", encoding="utf-8")
            with patch.dict(os.environ, {
                "ORIGIN_CHECKPOINT_PATH": str(checkpoint),
                "ORIGIN_BACKEND": "pytorch",
                "ORIGIN_TORCH_DEVICE": "auto",
            }):
                with patch("api.app.TorchORIGINEngine") as torch_engine:
                    torch_engine.return_value.reply.return_value = "explicit backend"
                    client = TestClient(create_app(key_store=self.store))
                    try:
                        response = client.post(
                            "/v1/chat/completions",
                            headers={"Authorization": f"Bearer {self.key}"},
                            json={"model": "origin", "messages": [{"role": "user", "content": "hello"}]},
                        )
                    finally:
                        client.close()
                    self.assertEqual(response.status_code, 200)
                    torch_engine.assert_called_once_with(str(checkpoint), device="auto")

    def test_native_runtime_dispatch_is_used_for_supported_engine(self):
        runtime_engine = PersistentRuntimeFakeEngine()
        client = TestClient(create_app(engine=runtime_engine, key_store=self.store))
        try:
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.key}"},
                json={"messages": [{"role": "user", "content": "hello"}]},
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                response.json()["choices"][0]["message"]["content"],
                "persistent runtime response",
            )
            memories = client.get(
                "/v1/memories",
                headers={"Authorization": f"Bearer {self.key}"},
            ).json()["data"]
            self.assertEqual(memories[0]["content"], "runtime dispatch marker")
        finally:
            client.close()

    def test_streaming_torch_runtime_uses_saved_session_instead_of_stateless_streamer(self):
        class PersistentTorchStreamingFakeEngine(PersistentRuntimeFakeEngine):
            def stream_reply(self, messages, *, max_tokens, temperature):
                raise AssertionError("persistent streaming must use the session-aware runtime")

        client = TestClient(create_app(
            engine=PersistentTorchStreamingFakeEngine(), key_store=self.store
        ))
        try:
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.key}"},
                json={
                    "stream": True,
                    "messages": [{"role": "user", "content": "keep this conversation"}],
                },
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn("data: [DONE]", response.text)
            memories = client.get(
                "/v1/memories",
                headers={"Authorization": f"Bearer {self.key}"},
            ).json()["data"]
            self.assertEqual(memories[0]["content"], "runtime dispatch marker")
        finally:
            client.close()

    def test_explicit_memory_api_is_authenticated_and_persists(self):
        headers = {"Authorization": f"Bearer {self.key}"}
        created = self.client.post(
            "/v1/memories",
            headers=headers,
            json={"content": "ユーザーが承認したORIGINの設定", "category": "preferences"},
        )
        self.assertEqual(created.status_code, 201)
        memory_id = created.json()["data"]["id"]
        listed = self.client.get("/v1/memories", headers=headers)
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(listed.json()["data"][0]["id"], memory_id)
        deleted = self.client.delete(f"/v1/memories/{memory_id}", headers=headers)
        self.assertEqual(deleted.status_code, 200)
        missing = self.client.delete(f"/v1/memories/{memory_id}", headers=headers)
        self.assertEqual(missing.status_code, 404)

    def test_memory_api_does_not_share_data_between_api_keys(self):
        other_key = self.store.create("separate client")["api_key"]
        created = self.client.post(
            "/v1/memories",
            headers={"Authorization": f"Bearer {self.key}"},
            json={"content": "private memory entry"},
        )
        self.assertEqual(created.status_code, 201)
        other_list = self.client.get(
            "/v1/memories", headers={"Authorization": f"Bearer {other_key}"}
        )
        self.assertEqual(other_list.status_code, 200)
        self.assertEqual(other_list.json()["data"], [])

    def test_memory_api_requires_authentication(self):
        response = self.client.get("/v1/memories")
        self.assertEqual(response.status_code, 401)

    def test_unknown_key_is_rejected(self):
        response = self.client.get(
            "/v1/models", headers={"Authorization": "Bearer org_live_invalid"}
        )
        self.assertEqual(response.status_code, 401)

    def test_revoked_key_is_rejected(self):
        self.assertTrue(self.store.revoke(self.prefix))
        response = self.client.get(
            "/v1/models", headers={"Authorization": f"Bearer {self.key}"}
        )
        self.assertEqual(response.status_code, 401)

    def test_unknown_model_is_rejected(self):
        response = self.client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json={"model": "not-origin", "messages": [{"role": "user", "content": "test"}]},
        )
        self.assertEqual(response.status_code, 404)

    def test_admin_key_creation_requires_configured_secret(self):
        with patch.dict(os.environ, {}, clear=True):
            response = self.client.post(
                "/admin/v1/api-keys",
                json={"name": "new client"},
                headers={"X-ORIGIN-Admin-Key": "anything"},
            )
        self.assertEqual(response.status_code, 503)

    def test_admin_can_create_list_and_revoke_keys(self):
        with patch.dict(os.environ, {"ORIGIN_ADMIN_KEY": "test-admin-secret"}):
            headers = {"X-ORIGIN-Admin-Key": "test-admin-secret"}
            created = self.client.post(
                "/admin/v1/api-keys", json={"name": "iOS app"}, headers=headers
            )
            self.assertEqual(created.status_code, 201)
            new_key = created.json()
            self.assertTrue(new_key["api_key"].startswith("org_live_"))

            listed = self.client.get("/admin/v1/api-keys", headers=headers)
            self.assertEqual(listed.status_code, 200)
            self.assertTrue(any(item["key_prefix"] == new_key["key_prefix"] for item in listed.json()["data"]))

            revoked = self.client.post(
                "/admin/v1/api-keys/revoke",
                json={"key_prefix": new_key["key_prefix"]},
                headers=headers,
            )
            self.assertEqual(revoked.status_code, 200)
            denied = self.client.get(
                "/v1/models", headers={"Authorization": f"Bearer {new_key['api_key']}"}
            )
            self.assertEqual(denied.status_code, 401)



    def test_pytorch_runtime_joins_multiple_system_messages_with_real_newlines(self):
        import threading

        observed = {}

        class FakeSession:
            turns = []
            max_history_turns = 100

            def reply(self, message, **kwargs):
                observed["user_message"] = message
                return {"answer": "会話を続けられます。"}

        class FakeRuntimeStore:
            def torch_conversation(
                self, api_key, model, tokenizer, *, system_prompt=None,
                conversation_id=None,
            ):
                observed["conversation_id"] = conversation_id
                observed["api_key"] = api_key
                observed["system_prompt"] = system_prompt
                return FakeSession()

        engine = object.__new__(TorchORIGINEngine)
        engine.model = object()
        engine.tokenizer = object()
        engine._inference_lock = threading.Lock()
        answer = engine.reply_with_runtime(
            [
                {"role": "system", "content": "自然な日本語で話してください。"},
                {"role": "system", "content": "不明点は一つだけ確認してください。"},
                {"role": "user", "content": "こんにちは"},
            ],
            max_tokens=64,
            temperature=0.7,
            runtime_store=FakeRuntimeStore(),
            api_key="test-api-key",
        )
        self.assertEqual(answer, "会話を続けられます。")
        self.assertEqual(
            observed["system_prompt"],
            "自然な日本語で話してください。\n不明点は一つだけ確認してください。",
        )
        self.assertEqual(observed["user_message"], "こんにちは")

    def test_torch_prompt_drops_oldest_complete_exchange_to_fit_context(self):
        class CharacterTokenizer:
            def encode(self, text):
                return list(text)

        messages = [
            {"role": "system", "content": "丁寧に回答"},
            {"role": "user", "content": "最初の質問です。"},
            {"role": "assistant", "content": "最初の回答です。"},
            {"role": "user", "content": "次の質問です。"},
            {"role": "assistant", "content": "次の回答です。"},
            {"role": "user", "content": "最新の質問です。"},
        ]
        prompt, truncated = _fit_torch_dialogue_prompt(
            CharacterTokenizer(), 90, messages
        )
        self.assertTrue(truncated)
        self.assertIn("最新の質問です。", prompt)
        self.assertNotIn("最初の質問です。", prompt)
        self.assertLessEqual(len(prompt), 90)

    def test_torch_prompt_keeps_a_single_oversized_latest_question(self):
        class CharacterTokenizer:
            def encode(self, text):
                return list(text)

        prompt, truncated = _fit_torch_dialogue_prompt(
            CharacterTokenizer(), 12,
            [{"role": "user", "content": "最新の質問" * 100}],
        )
        self.assertTrue(truncated)
        self.assertIn("最新の質問", prompt)


if __name__ == "__main__":
    unittest.main()
