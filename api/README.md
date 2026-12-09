# ORIGIN API

This service exposes the independently developed ORIGIN checkpoint through an authenticated HTTP API. It does not call OpenAI or another hosted model provider.

## Requirements

- Python 3.11+
- A trained ORIGIN checkpoint in the existing `origin-transformer-checkpoint` JSON format. Byte BPE checkpoints are supported.

Install dependencies:

```powershell
python -m pip install -r requirements-api.txt
```

## Configure and run (Windows PowerShell)

```powershell
$env:ORIGIN_CHECKPOINT_PATH = "checkpoints/origin.json"
$env:ORIGIN_API_KEYS_DB = "data/origin_api_keys.sqlite3"
$env:ORIGIN_ADMIN_KEY = "replace-with-a-long-random-admin-secret"
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Use a real checkpoint path produced by the ORIGIN training workflow. The API starts without loading a model; chat requests return HTTP 503 until the configured checkpoint exists and can be loaded.

For deployment, bind to the private/container interface expected by the host, terminate HTTPS at a trusted reverse proxy or platform ingress, keep both environment secrets private, and never expose the admin key to the iOS app.

## Admin dashboard\n\nOpen `http://127.0.0.1:8000/admin` after starting the API. Enter the `ORIGIN_ADMIN_KEY` value in the private console to list keys, issue a key, view request counts, and revoke a key. The admin secret remains in the current page session only; the raw client key is shown once. Do not expose this console over an untrusted network. Use HTTPS and add stronger administrator identity controls before any public deployment.\n\n## Train ORIGIN from your own text\n\nPlace at least three distinct UTF-8 `.txt` or `.md` documents (16 or more characters each) in `data/corpus/`. Then run:\n\n```powershell\npython -m examples.train_origin --corpus-dir data/corpus --epochs 5 --checkpoint checkpoints/origin.json\n```\n\nThe trainer builds a byte-level BPE vocabulary from training documents only, separates validation and held-out test documents, trains the native Transformer, saves a checkpoint, and reloads it to verify the checkpoint format. The small default settings are intended for CPU experimentation, not production-scale model quality. Increase model size and training data only after checking available hardware and training time.\n\n## Create an API key

The admin endpoint is disabled unless `ORIGIN_ADMIN_KEY` is configured. Create a client key:

```powershell
$headers = @{ "X-ORIGIN-Admin-Key" = $env:ORIGIN_ADMIN_KEY }
$body = @{ name = "ORIGIN iOS" } | ConvertTo-Json
$key = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/admin/v1/api-keys -Headers $headers -ContentType "application/json" -Body $body
$key.api_key
```

The raw client key is returned once. Only its SHA-256 hash is stored in SQLite. Store the returned key securely; do not commit it to GitHub or embed a shared production key in the app binary.

## Chat API

The endpoint follows the common OpenAI Chat Completions request/response shape, with model name `origin`:

```powershell
$headers = @{ Authorization = "Bearer $($key.api_key)" }
$body = @{
  model = "origin"
  messages = @(@{ role = "user"; content = "こんにちは。あなたは誰ですか？" })
  max_tokens = 64
  temperature = 0.7
} | ConvertTo-Json -Depth 8
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/chat/completions -Headers $headers -ContentType "application/json" -Body $body
```

Endpoints:

- `GET /health` — public service health and checkpoint configuration status.\n- `GET /admin` — private browser console for API key administration (requires the admin secret for actions).
- `GET /v1/models` — authenticated model list.
- `GET /v1/usage` — request count and last-request time for the calling key.
- `POST /v1/chat/completions` is rate-limited per API key. Configure `ORIGIN_RATE_LIMIT_PER_MINUTE` (default: 60); a rejected request returns HTTP 429 and a `Retry-After` header. The counter resets at the next UTC minute boundary.
- `POST /v1/chat/completions` — authenticated text generation.
- `POST /admin/v1/api-keys` — admin-only API key creation (raw key shown once).
- `GET /admin/v1/api-keys` — admin-only key inventory and request counts.
- `POST /admin/v1/api-keys/revoke` — admin-only revocation by key prefix.

## Current limitations

- This is the first API foundation, not a public production launch.
- The API is synchronous and serializes inference through one model lock; one model instance is loaded per process.
- API keys can be created, listed, and revoked. Request counts are tracked per key; token-accurate billing, daily/monthly quotas, distributed multi-host rate limiting, streaming responses, and user accounts are not implemented yet. The current fixed-minute request limit is coordinated by the shared SQLite database and is suitable for a single-host deployment, not a multi-region service.
- Conversation history is supplied by the client on each request; the server does not yet persist user conversations.
- The API requires a trained ORIGIN checkpoint. An untrained model will not produce useful conversations.
- Add HTTPS, deployment secrets, monitoring, backups, and abuse controls before public exposure.
