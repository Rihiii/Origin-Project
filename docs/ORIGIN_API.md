# ORIGIN HTTP API

The iOS application is a native SwiftUI client. It does not bundle the production model or a server API key. Chat requests are sent to the Python ORIGIN service, which loads the selected ORIGIN checkpoint and runs inference.

## 1. Install and start the API

Use Python 3.11 or newer in the repository root:

```powershell
python -m pip install -r requirements-api.txt
$env:ORIGIN_CHECKPOINT_PATH = "checkpoints/origin-sft.json"
$env:ORIGIN_BACKEND = "native"
$env:ORIGIN_API_KEYS_DB = "data/origin_api_keys.sqlite3"
$env:ORIGIN_ADMIN_KEY = "replace-with-a-long-random-admin-secret"
$env:ORIGIN_RATE_LIMIT_PER_MINUTE = "60"
python -m uvicorn api.app:app --host 0.0.0.0 --port 8000
```

For a PyTorch checkpoint, set `ORIGIN_BACKEND=pytorch` and `ORIGIN_TORCH_DEVICE=auto`. The selected backend must be installed in the server environment. `auto` selects PyTorch for `.pt` / `.pth` checkpoints and the native Python engine for JSON checkpoints.

The API process must be able to read the checkpoint. Keep the SQLite database on persistent storage; losing it invalidates previously issued API keys.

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
2. Open ORIGIN on iOS and tap the sliders/settings icon.
3. Enter the HTTPS base URL, for example `https://api.example.com`.
4. Enter the client API key and save.
5. Use **接続テスト** to verify the HTTPS endpoint, bearer key, and `origin` model through `GET /v1/models`.
6. Send a message. The app posts the conversation to `POST /v1/chat/completions`.

The API key is stored in iOS Keychain. The base URL is stored in app preferences. The Swift client uses HTTPS; plain HTTP is accepted only for localhost development. Chat content is sent to the configured ORIGIN server for inference.

## 4. API contract

- `GET /health`: public service/checkpoint status.
- `GET /v1/models`: authenticated model list.
- `POST /v1/chat/completions`: authenticated OpenAI-compatible chat request.
- `GET /v1/usage`: authenticated per-key usage.
- `POST /admin/v1/api-keys`: admin-only key creation.
- `GET /admin/v1/api-keys`: admin-only key listing (prefixes only).
- `POST /admin/v1/api-keys/revoke`: admin-only key revocation.

Chat requests support both the default JSON response and OpenAI-compatible Server-Sent Events (SSE). Set `"stream": true` on `POST /v1/chat/completions` to receive `data:` events followed by `data: [DONE]`. The native SwiftUI chat screen now uses `sendStreaming(..., onDelta:)` and updates the assistant message as SSE deltas arrive. The PyTorch engine now yields decoded UTF-8 text as each token is generated, and the SSE endpoint forwards those pieces directly. Engines without a streaming iterator retain a compatibility fallback that splits their completed response. The API enforces request-size bounds, per-key rate limits, bearer-key authentication, model-name validation, and a maximum generation length of 128 tokens.

## 5. Deployment and operational notes

- Use a persistent volume for the SQLite API-key database and model checkpoint.
- Terminate TLS at a trusted reverse proxy or managed HTTPS platform.
- Restrict the admin endpoints at the network layer as well as with the admin secret.
- Configure backups, monitoring, request limits, and key rotation before inviting external users.
- Do not assume a successful local API test means the service is publicly deployed. A public HTTPS endpoint and a trained checkpoint must be configured separately.
