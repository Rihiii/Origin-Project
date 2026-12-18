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

## Select the PyTorch SFT backend

After training a ByteBPE dialogue model with `examples.train_origin_torch_sft`, point the API at its `.pt` checkpoint:

```powershell
$env:ORIGIN_CHECKPOINT_PATH = "checkpoints/origin-torch-sft.pt"
$env:ORIGIN_BACKEND = "auto"
$env:ORIGIN_TORCH_DEVICE = "auto"
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

With `ORIGIN_BACKEND=auto` (the default), `.pt` and `.pth` files select the PyTorch backend; other checkpoint paths use the original native ORIGIN backend. Set `ORIGIN_BACKEND=pytorch` to explicitly select PyTorch regardless of the file extension, or `ORIGIN_BACKEND=native` to force the original backend. `ORIGIN_TORCH_DEVICE` accepts `auto`, `cpu`, `cuda`, or a device such as `cuda:0`. The optional `torch` package must be installed in the same Python environment as the API.

The API loads the selected model lazily on the first chat request and serializes inference through a per-model lock. The PyTorch checkpoint must be a trusted local file created by ORIGIN; loading a PyTorch checkpoint can execute deserialization code, so never point this setting at an untrusted upload. A missing PyTorch installation or invalid checkpoint returns HTTP 503 rather than silently falling back to a different model.

## Separate Japanese conversation candidate

The API can serve a dedicated Japanese conversation checkpoint without replacing
the deployed Architect checkpoint. Configure the candidate checkpoint independently:

- `ORIGIN_COMPANION_CHECKPOINT_PATH` — local checkpoint path
  (default: `checkpoints/origin-companion.pt`).
- `ORIGIN_COMPANION_CHECKPOINT_URL` — optional HTTPS download URL. At startup,
  the API downloads the checkpoint when the configured local file is missing.
- `ORIGIN_COMPANION_CHECKPOINT_SHA256` — expected SHA-256 digest. Set this
  whenever a download URL is configured; the API verifies the download before
  atomically installing it.

The candidate is exposed as `origin-companion` in `GET /v1/models` only
when its checkpoint file exists. A `.pt` checkpoint selects the PyTorch engine
when `ORIGIN_BACKEND=auto`. The API Key does not need to change: send the
existing client key as a Bearer token and choose the separate model ID:

```powershell
$headers = @{ Authorization = "Bearer $env:ORIGIN_API_KEY" }
$body = @{
  model = "origin-companion"
  messages = @(@{ role = "user"; content = "こんにちは。今日はどんなことを話そうか？" })
  max_tokens = 96
  temperature = 0.7
} | ConvertTo-Json -Depth 8
Invoke-RestMethod -Method Post -Uri "https://YOUR-ORIGIN-API/v1/chat/completions" -Headers $headers -ContentType "application/json" -Body $body
```

This model ID is intended for an experimental candidate. It does not update or
replace `origin-architect` or the production checkpoint. An API chat request
runs inference only; it does not modify model weights or automatically add
messages to training data. Promote a candidate only after comparing its held-out
Japanese conversation benchmark and reviewing actual generated responses.

For deployment, bind to the private/container interface expected by the host, terminate HTTPS at a trusted reverse proxy or platform ingress, keep both environment secrets private, and never expose the admin key to the iOS app.

## Japanese 12-layer base checkpoint (pretraining only)

A separate model ID is available for the reconstructed 12-layer Japanese base checkpoint:

- Model ID: `origin-japanese-base-12l`
- Checkpoint path: `ORIGIN_JAPANESE_BASE_12L_CHECKPOINT_PATH`
- Optional startup download URL: `ORIGIN_JAPANESE_BASE_12L_CHECKPOINT_URL`
- SHA-256 pin: `ORIGIN_JAPANESE_BASE_12L_CHECKPOINT_SHA256`

This is a base language model trained with Japanese next-token pretraining. It has **not** completed assistant supervised fine-tuning (SFT), so it is exposed separately for evaluation and must not be described as the finished ORIGIN Companion conversational model. It does not replace `origin-companion` or `origin-architect`.

## Admin dashboard

Open `http://127.0.0.1:8000/admin` after starting the API. Enter the `ORIGIN_ADMIN_KEY` value in the private console to list keys, issue a key, view request counts, and revoke a key. The admin secret remains in the current page session only; the raw client key is shown once. Do not expose this console over an untrusted network. Use HTTPS and add stronger administrator identity controls before any public deployment.

## Train ORIGIN from your own text

Place at least three distinct UTF-8 `.txt` or `.md` documents (16 or more characters each) in `data/corpus/`. Then run:

```powershell
python -m examples.train_origin --corpus-dir data/corpus --epochs 5 --checkpoint checkpoints/origin.json
```

The trainer builds a byte-level BPE vocabulary from training documents only, separates validation and held-out test documents, trains the native Transformer, saves a checkpoint, and reloads it to verify the checkpoint format. The small default settings are intended for CPU experimentation, not production-scale model quality. Increase model size and training data only after checking available hardware and training time.

## Create an API key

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

- `GET /health` — public service health and checkpoint configuration status.
- `GET /admin` — private browser console for API key administration (requires the admin secret for actions).
- `GET /v1/models` — authenticated list of checkpoint-backed inference models (`origin-architect`, `origin-oracle`, and `origin-companion` when configured).
- `GET /v1/model-profiles` — authenticated specialist roadmap (Architect, Oracle, etc.). This is descriptive metadata only; it does not make untrained specialists selectable or claim their checkpoints exist.
- `GET /v1/usage` — request count and last-request time for the calling key.
- `POST /v1/chat/completions` is rate-limited per API key. Configure `ORIGIN_RATE_LIMIT_PER_MINUTE` (default: 60); a rejected request returns HTTP 429 and a `Retry-After` header. The counter resets at the next UTC minute boundary.
- `POST /v1/chat/completions` — authenticated text generation.
- `POST /admin/v1/api-keys` — admin-only API key creation (raw key shown once).
- `GET /admin/v1/api-keys` — admin-only key inventory and request counts.
- `POST /admin/v1/api-keys/revoke` — admin-only revocation by key prefix.

## Persistent API conversations and explicit memories

The native Transformer backend now maintains server-side conversation history and
memory separately for each API key. Data is stored below
`ORIGIN_API_USER_DATA_DIR` (default: `data/api_users`). Each client directory
uses a SHA-256 digest of its API key; the raw key is not used as a path.

```powershell
$env:ORIGIN_API_USER_DATA_DIR = "data/api_users"
```

The API provides authenticated memory-management endpoints:

- `GET /v1/memories` — list the calling key's saved memories.
- `POST /v1/memories` — explicitly save a memory. The JSON body accepts
  `content`, optional `category`, `tags`, and `importance`.
- `DELETE /v1/memories/{memory_id}` — delete one of the calling key's memories.

Memories are never automatically extracted from chat. They are written only
through an explicit authenticated memory-creation request. Conversation history
and memory are isolated per API key. Back up this data directory securely and
restrict filesystem access to the API service account.

The first persistent conversation integration applies to the native
`ORIGINEngine` backend. The PyTorch SFT engine continues to use the messages
provided in each request and does not yet persist server-side conversation
history or retrieve API memory. The API still does not automatically route
programming requests through the trusted-test Architect reasoning pipeline;
that requires a host-supplied task provider and language-specific test harness.

## Current limitations

- This is the first API foundation, not a public production launch.
- The API is synchronous and serializes inference through one model lock; one model instance is loaded per process.
- API keys can be created, listed, and revoked. Request counts are tracked per key; token-accurate billing, daily/monthly quotas, distributed multi-host rate limiting, and user accounts are not implemented yet. The current fixed-minute request limit is coordinated by the shared SQLite database and is suitable for a single-host deployment, not a multi-region service. Streaming uses Server-Sent Events (SSE) for chat completion responses.
- Native-backend conversation history is persisted per API key. The PyTorch SFT backend still relies on request-supplied history.
- The API requires a trained ORIGIN checkpoint. An untrained model will not produce useful conversations.
- Add HTTPS, deployment secrets, monitoring, backups, and abuse controls before public exposure.


## Verified Architect API (host-trusted tasks)

The native Transformer API can run the reasoning-based Architect against a
host-managed task catalog. The catalog is a UTF-8 JSONL file configured with
`ORIGIN_ARCHITECT_TASKS_PATH` (default: `data/architect_tasks.jsonl`). Each
line must contain one complete task record using the schema already validated
by `src.origin.code_tasks.validate_code_tasks`: `id`, `language`,
`category`, `difficulty`, `task_type`, `prompt`, `starter_code`, and
host-owned `tests`.

Do not accept this catalog from an API client or commit private tests/secrets.
The API only lists task metadata; it never returns test harness source.
Example task record structure:

```json
{
  "id": "python-add",
  "language": "python",
  "category": "fundamentals",
  "difficulty": "easy",
  "task_type": "implementation",
  "prompt": "Implement add(a, b) returning the sum.",
  "starter_code": "def add(a, b):\\n    pass\\n",
  "tests": "import unittest\\nfrom candidate import add\\nclass AddTests(unittest.TestCase):\\n    def test_sum(self): self.assertEqual(add(2, 3), 5)\\n"
}
```

Authenticated endpoints:

- `GET /v1/architect/tasks` — list available trusted task metadata, without tests.
- `POST /v1/architect/solve` — execute reasoning Architect for a catalog task.
  Request fields: `task_id`, optional `message`, `max_attempts` (1–4),
  and `candidate_count` (1–4). The optional message adds user context but
  cannot replace the host-owned test harness.

The endpoint uses the existing reasoning planner, multiple candidate generation,
adversarial review, trusted evaluator, verified repair lessons, and per-key
verified memory. Per-key lesson files are stored alongside that key's runtime
data. The Docker evaluator must be available on the API host; if it is not,
the result reports `sandbox_unavailable` rather than claiming verification.
Only the native Transformer backend is currently wired to this endpoint.
PyTorch SFT Architect routing remains unsupported and returns HTTP 501.

The API limits the catalog to 1,000 tasks and 32 MiB by default. Treat catalog
files and Docker images as host-controlled trusted inputs. This API does not
make arbitrary user-provided tests authoritative and does not prove correctness
outside the supplied test harness.


### Free-form Architect intake

The planning endpoint accepts arbitrary user descriptions without requiring a
pre-existing benchmark task. It produces a structured engineering plan only.
The model output is schema-checked, and proposed paths must be relative and
must not contain traversal segments or target Git metadata. User request text
is marked as untrusted input in the planning prompt.

This stage deliberately does not treat model-authored test plans as trusted
tests. The next implementation stage must create code candidates, then obtain
independent host-controlled acceptance tests or explicit human review before
any result can be labelled verified. No repository files are written by this
endpoint.


## Shared knowledge retrieval

The native Transformer engine loads a shared, read-only knowledge pack from
`knowledge/base_ja.jsonl` by default. Set `ORIGIN_KNOWLEDGE_PATH` to use a
different JSONL pack. Retrieved knowledge is added as reference context to
native chat prompts (up to three lexical matches per request). Knowledge is
shared across API keys; personal conversation history and explicit memories
remain isolated per key.

The initial pack contains original Japanese conversation guidance, programming
fundamentals, Python/Java/C#/C++ notes and small original code examples. Its
records are versioned and marked `CC0-1.0`. It is an initial starter set, not
an exhaustive encyclopedia or a substitute for current official language and
framework documentation.

Knowledge retrieval currently uses deterministic lexical matching (English
tokens and Japanese character bigrams). It does not require a GPU, does not
update model weights, and is not semantic vector search. A retrieved record
is reference context, not proof that the model has learned or correctly
understood it. The PyTorch SFT API path is not yet connected to this knowledge
retriever.


## Supabase PostgreSQL persistent storage

Set `ORIGIN_DATABASE_URL` only in the API host's secret environment. When configured, the API uses PostgreSQL for API-key hashes, per-key usage/rate counters, conversation history, and explicitly saved memories. Without it, local development continues to use SQLite and JSON files.

The private `origin_private` schema contains:
- `api_keys`, `api_usage`, and `api_rate_windows` for API-key authentication and usage.
- `api_conversations` for bounded conversation turns stored as JSONB.
- `api_memories` for explicitly registered memories, isolated by API-key digest.

All five tables have RLS enabled and are revoked from `PUBLIC`, `anon`, and `authenticated`. The API connects directly from the trusted server using a TLS-required PostgreSQL connection. Never put the connection URL or admin secret in GitHub or a Web/iOS client.

Conversation transcripts are retained as bounded session history. Long-term memories are not extracted automatically from ordinary chat; they are saved only through the authenticated memory endpoint. Revoking an API key cascades deletion of its per-key conversation and memory records.

For Render Free, do not rely on the instance filesystem for persistent data. Confirm the service is Free in the provider UI before creating it; stop if any charge is shown. The model checkpoint is not included in this database setup, so chat inference still returns 503 until a trained ORIGIN checkpoint is deployed.
