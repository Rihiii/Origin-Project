"""Security and contract tests for the ORIGIN HTTP API."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api.app import APIKeyStore, create_app


class FakeEngine:
    def reply(self, messages, *, max_tokens, temperature):
        return f"ORIGIN received: {messages[-1]['content']}"


class ORIGINAPITests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "keys.sqlite3"
        self.store = APIKeyStore(self.database)
        self.key = self.store.create("test client")["api_key"]
        self.client = TestClient(create_app(engine=FakeEngine(), key_store=self.store))

    def tearDown(self):
        self.client.close()
        self.temp_dir.cleanup()

    def test_health_is_public(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["service"], "origin-api")

    def test_chat_requires_api_key(self):
        response = self.client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "こんにちは"}]},
        )
        self.assertEqual(response.status_code, 401)

    def test_openai_compatible_chat_response(self):
        response = self.client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json={"model": "origin", "messages": [{"role": "user", "content": "こんにちは"}]},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["object"], "chat.completion")
        self.assertEqual(body["choices"][0]["message"]["content"], "ORIGIN received: こんにちは")

    def test_revoked_or_unknown_key_is_rejected(self):
        response = self.client.get(
            "/v1/models", headers={"Authorization": "Bearer org_live_invalid"}
        )
        self.assertEqual(response.status_code, 401)

    def test_unknown_model_is_rejected(self):
        response = self.client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json={"model": "not-origin", "messages": [{"role": "user", "content": "test"}]},
        )
        self.assertEqual(response.status_code, 404)

    def test_admin_key_creation_is_disabled_without_secret(self):
        import os
        previous = os.environ.pop("ORIGIN_ADMIN_KEY", None)
        try:
            response = self.client.post(
                "/admin/v1/api-keys",
                json={"name": "new client"},
                headers={"X-ORIGIN-Admin-Key": "anything"},
            )
            self.assertEqual(response.status_code, 503)
        finally:
            if previous is not None:
                os.environ["ORIGIN_ADMIN_KEY"] = previous


if __name__ == "__main__":
    unittest.main()
