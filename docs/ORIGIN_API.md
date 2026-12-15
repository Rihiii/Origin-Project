# ORIGIN HTTP API

> **現在の接続構成（2026年12月15日）**：iOSチャットはRender上のPython ORIGIN API（`https://origin-api-aghy.onrender.com`）へ推論リクエストを送ります。APIキーは既存のiPhoneショートカットからSupabase Edge Functionで発行し、Render側は同じSupabase Postgresの`origin_private.api_keys`を参照して検証します。Supabaseはキーの発行・保管、Renderは推論処理を担当します。現在のRenderサービスには学習済みArchitectチェックポイントがまだ配置されていないため、キー認証後もモデル一覧は空で、会話生成にはチェックポイントの配置が必要です。

The iOS application is a native SwiftUI client. It does not bundle a production model, Supabase secret, or administrator key. Chat requests are sent to the Python ORIGIN service, which loads the selected ORIGIN checkpoint and runs inference.

## 1. Install and start the API

Use Python 3.11 or newer in the repository root:

```powershell
python -m pip install -r requirements-api.txt
$env:ORIGIN_ARCHITECT_CHECKPOINT_PATH = "checkpoints/origin-architect-sft.json"
$env:ORIGIN_ORACLE_CHECKPOINT_PATH = "checkpoints/origin-oracle-sft.json"
$env:ORIGIN_BACKEND = "native"
$env:ORIGIN_API_KEYS_DB = "data/origin_api_keys.sqlite3"
$env:ORIGIN_ADMIN_KEY = "replace-with-a-long-random-admin-secret"
$env:ORIGIN_RATE_LIMIT_PER_MINUTE = "60"
python -m uvicorn api.app:app --host 0.0.0.0 --port 8000
```

For a PyTorch checkpoint, set `ORIGIN_BACKEND=pytorch` and `ORIGIN_TORCH_DEVICE=auto`. The selected backend must be installed in the server environment. `auto` selects PyTorch for `.pt` / `.pth` checkpoints and the native Python engine for JSON checkpoints.

The API process must be able to read the checkpoint. Keep the SQLite database on persistent storage; losing it invalidates previously issued API keys.\n\nThe API supports two independently configured model IDs: `origin-architect` and `origin-oracle`. Set `ORIGIN_ARCHITECT_CHECKPOINT_PATH` and `ORIGIN_ORACLE_CHECKPOINT_PATH` to their respective trained checkpoints. `ORIGIN_CHECKPOINT_PATH` remains a backward-compatible fallback for Architect. The legacy request ID `origin` is also accepted as an alias for `origin-architect`. Oracle is not advertised by `/v1/models` and returns HTTP 503 until its own checkpoint file is configured; a model profile or UI option does not mean a trained Oracle checkpoint exists.

## 2. Create an iOS API key

Set `ORIGIN_ADMIN_KEY` only in the server environment or deployment secret manager. Create a client-specific key from a trusted administrator machine:

```powershell
$headers = @{ "X-ORIGIN-Admin-Key" = $env:ORIGIN_ADMIN_KEY }
$body = @{ name = "ORIGIN iOS" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "https://YOUR_API_HOST/admin/v1/api-keys" -Headers $headers -ContentType "application/json" -Body $body
```

The response contains the new `org_live_...` key. Copy it once into the iOS app's API settings. The server stores only a SHA-256 hash; the raw key is not retrievable later. If it is lost, revoke that key prefix and create a replacement.

Never place the admin secret or a production API key in source code, the Xcode project, a GitHub Actions log, or a public repository.

## 3. Connect the Swift app

1. Deploy the API behind HTTPS. Do not expose the plain development HTTP server directly to the public internet.
2. Open ORIGIN Chat on iOS, open the menu, and choose **API接続設定**.
3. Enter the HTTPS base URL, for example `https://api.example.com`.
4. Enter the client API key and save.
5. Select **Origin Architect** or **Origin Oracle** in the header. The selected ID is sent as `model` in `POST /v1/chat/completions`.
6. The API loads the checkpoint assigned to that model ID. `GET /v1/models` lists only checkpoints that are present and loadable by the configured backend.

The API key is stored in iOS Keychain. The base URL is stored in app preferences. The Swift client uses HTTPS; plain HTTP is accepted only for localhost development. Chat content is sent to the configured ORIGIN server for inference.

## 4. API contract

- `GET /health`: public service/checkpoint status.
- `GET /v1/models`: authenticated model list.
- `POST /v1/chat/completions`: authenticated OpenAI-compatible chat request.
- `GET /v1/usage`: authenticated per-key usage.
- `POST /admin/v1/api-keys`: admin-only key creation.
- `GET /admin/v1/api-keys`: admin-only key listing (prefixes only).
- `POST /admin/v1/api-keys/revoke`: admin-only key revocation.

Chat requests support both the default JSON response and OpenAI-compatible Server-Sent Events (SSE). Set `"stream": true` on `POST /v1/chat/completions` to receive `data:` events followed by `data: [DONE]`. The native SwiftUI chat screen sends authenticated JSON requests and displays the returned assistant message. The API also supports SSE for future incremental UI updates. The PyTorch engine now yields decoded UTF-8 text as each token is generated, and the SSE endpoint forwards those pieces directly. Engines without a streaming iterator retain a compatibility fallback that splits their completed response. The API enforces request-size bounds, per-key rate limits, bearer-key authentication, model-name validation, and a maximum generation length of 128 tokens.

## 5. Deployment and operational notes

- Use a persistent volume for the SQLite API-key database and model checkpoint.
- Terminate TLS at a trusted reverse proxy or managed HTTPS platform.
- Restrict the admin endpoints at the network layer as well as with the admin secret.
- Configure backups, monitoring, request limits, and key rotation before inviting external users.
- Do not assume a successful local API test means the service is publicly deployed. A public HTTPS endpoint and a trained checkpoint must be configured separately.

## Supabase key issuance and Render inference

The existing Supabase project exposes the `origin-api` Edge Function at:

`https://wxwcirlohijvzsxyrwpt.supabase.co/functions/v1/origin-api`

The iPhone Shortcut continues to issue client keys through `POST /admin/v1/api-keys` using its private `X-ORIGIN-Admin-Key` header. Keep that admin key inside the Shortcut only. The Shortcut receives a one-time `org_live_...` value, which is pasted into ORIGIN's API settings and stored in iOS Keychain.

The native app sends chat and streaming requests directly to:

`https://origin-api-aghy.onrender.com`

The Render service uses `ORIGIN_DATABASE_URL` to connect to the same Supabase Postgres project. Its `PostgresAPIKeyStore` reads the same `origin_private.api_keys` table written by the Supabase Edge Function RPCs. Thus no Supabase publishable key, Supabase secret key, or admin key is embedded in the iOS app.

The Render service is deployed from `feature/api-cors-for-chat` with `python -m uvicorn api.app:app --host 0.0.0.0 --port $PORT`. Its current environment does not include an Architect checkpoint path, and the deployed tree has no `checkpoints/origin.json` file. The current conversation experiment checkpoint is not production-ready: its held-out next-token accuracy was about 14.9%, and its generated-turn sample had many incoherent or very short outputs. Do not use that checkpoint as the live chat model. A better trained and reviewed checkpoint must be added before the API can return model responses.

