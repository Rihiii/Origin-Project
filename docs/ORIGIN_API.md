# ORIGIN HTTP API

> **Current hosted setup (December 2026):** The active control-plane API is the Supabase Edge Function `origin-api`, not the Render/Python deployment described in the historical local-server instructions below. Its base URL is `https://wxwcirlohijvzsxyrwpt.supabase.co/functions/v1/origin-api`. It currently supports `GET /health`, admin API-key management, authenticated `GET /v1/models`, authenticated `GET /v1/usage`, and authenticated `POST /v1/chat/completions`. The `/v1/models` endpoint returns an empty model list until an inference runtime with a loadable checkpoint is connected; chat completions therefore return HTTP 503 `inference_runtime_not_connected` after key validation and rate-limit checks. Supabase stores API-key hashes and usage state. The Python API instructions below remain for local development / a future separately hosted inference runtime and are not the current hosted API base URL.

## Current Supabase client connection

- API Base URL: `https://<project-ref>.supabase.co/functions/v1/origin-api`
- ORIGIN client key: `Authorization: Bearer org_live_...`
- Supabase Publishable Key: `apikey: sb_publishable_...`
- Web clients must use HTTPS and the exact deployed website origin must be included in the Edge Function's `ORIGIN_CORS_ORIGINS` allowlist.
- Never place `ORIGIN_ADMIN_KEY`, a Supabase Secret Key, or `service_role` in Web or iOS clients.
- The raw ORIGIN client key is shown once. Store it securely; only its SHA-256 hash and prefix are retained server-side.

The iOS application is a native SwiftUI client. It does not bundle the production model or a server API key. Chat requests are sent to the Python ORIGIN service, which loads the selected ORIGIN checkpoint and runs inference.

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

## Browser CORS configuration

For the Web client, set `ORIGIN_CORS_ORIGINS` to exact comma-separated origins. The default is limited to `http://localhost:5173,http://127.0.0.1:5173`. Add the production ORIGIN Chat site origin and use HTTPS. Never use wildcard origins for production. CORS does not authenticate requests; Bearer API-key validation remains mandatory.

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
