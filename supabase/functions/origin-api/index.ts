import { createClient, type SupabaseClient } from "npm:@supabase/supabase-js@2.95.0";

const enc = new TextEncoder();
const response = (body: unknown, status = 200, headers: HeadersInit = {}) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", ...headers },
  });

function cors(req: Request): HeadersInit {
  const origin = req.headers.get("origin");
  const allowed = (Deno.env.get("ORIGIN_CORS_ORIGINS") ?? "").split(",").map(v => v.trim()).filter(Boolean);
  if (!origin || !allowed.includes(origin)) return {};
  return {
    "access-control-allow-origin": origin,
    "access-control-allow-methods": "GET, POST, OPTIONS",
    "access-control-allow-headers": "authorization, apikey, content-type, x-client-info, x-origin-admin-key",
    "access-control-max-age": "600",
    "vary": "Origin",
  };
}

function serviceKey(): string {
  const mapText = Deno.env.get("SUPABASE_SECRET_KEYS");
  if (mapText) {
    try {
      const map = JSON.parse(mapText) as Record<string, string>;
      const secretValue = map.default;
      if (typeof secretValue === "string" && secretValue.length > 0) {
        return secretValue;
      }
    } catch { /* legacy fallback below */ }
  }
  return Deno.env.get("SUPABASE_SERVICE_ROLE_KEY") ?? "";
}

function dbClient(): SupabaseClient | null {
  const url = Deno.env.get("SUPABASE_URL") ?? "";
  const key = serviceKey();
  if (!url || !key) return null;
  return createClient(url, key, { auth: { persistSession: false, autoRefreshToken: false } });
}

function equalSecret(a: string, b: string): boolean {
  const aa = enc.encode(a), bb = enc.encode(b);
  if (aa.length !== bb.length) return false;
  let diff = 0;
  for (let i = 0; i < aa.length; i++) diff |= aa[i] ^ bb[i];
  return diff === 0;
}

function admin(req: Request): boolean {
  const expected = Deno.env.get("ORIGIN_ADMIN_KEY") ?? "";
  const actual = req.headers.get("x-origin-admin-key") ?? "";
  return expected.length >= 32 && actual.length > 0 && equalSecret(actual, expected);
}

async function hash(value: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", enc.encode(value));
  return Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, "0")).join("");
}

function makeKey(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  const token = btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
  return "org_live_" + token;
}

async function bodyJson(req: Request): Promise<Record<string, unknown> | null> {
  const length = Number(req.headers.get("content-length") ?? "0");
  if (length > 16384) return null;
  const raw = await req.text();
  if (enc.encode(raw).byteLength > 16384) return null;
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : null;
  } catch { return null; }
}

function clientKey(req: Request): string | null {
  const value = req.headers.get("authorization") ?? "";
  const match = value.match(/^Bearer\s+(org_live_[A-Za-z0-9_-]{30,80})$/);
  return match ? match[1] : null;
}

async function call<T>(db: SupabaseClient, name: string, args: Record<string, unknown> = {}): Promise<T> {
  const { data, error } = await db.rpc(name, args);
  if (error) {
    console.error("ORIGIN RPC failed", name, error.code ?? "unknown");
    throw new Error("database_operation_failed");
  }
  return data as T;
}

Deno.serve(async (req: Request) => {
  const headers = cors(req);
  if (req.method === "OPTIONS") return new Response(null, { status: 204, headers });

  const pathname = new URL(req.url).pathname;
  const functionMarker = "/origin-api";
  const markerIndex = pathname.indexOf(functionMarker);
  const routePath = markerIndex >= 0 ? pathname.slice(markerIndex + functionMarker.length) : pathname;
  const route = routePath.replace(/\/+$/, "") || "/";
  console.log("ORIGIN route", req.method, route);
  const db = dbClient();

  if (req.method === "GET" && route === "/health") {
    return response({
      status: "ok",
      service: "origin-api",
      api_key_storage: db ? "configured" : "not_configured",
      admin_auth: (Deno.env.get("ORIGIN_ADMIN_KEY") ?? "").length >= 32 ? "configured" : "not_configured",
      inference: "not_connected",
    }, 200, headers);
  }
  if (!db) return response({ error: "server_not_configured" }, 503, headers);

  try {
    if (route === "/admin/v1/api-keys" && req.method === "POST") {
      if (!(Deno.env.get("ORIGIN_ADMIN_KEY") ?? "")) return response({ error: "admin_not_configured" }, 503, headers);
      if (!admin(req)) return response({ error: "invalid_admin_key" }, 401, headers);
      const body = await bodyJson(req);
      if (!body) return response({ error: "invalid_json_or_body_too_large" }, 400, headers);
      const name = typeof body.name === "string" ? body.name.trim() : "";
      if (!name || name.length > 80) return response({ error: "invalid_name" }, 422, headers);

      const raw = makeKey();
      const prefix = raw.slice(0, 16);
      await call(db, "origin_api_create_key", {
        p_key_hash: await hash(raw),
        p_key_prefix: prefix,
        p_name: name,
      });
      return response({ api_key: raw, key_prefix: prefix, name }, 201, headers);
    }

    if (route === "/admin/v1/api-keys" && req.method === "GET") {
      if (!(Deno.env.get("ORIGIN_ADMIN_KEY") ?? "")) return response({ error: "admin_not_configured" }, 503, headers);
      if (!admin(req)) return response({ error: "invalid_admin_key" }, 401, headers);
      return response({ data: await call<unknown[]>(db, "origin_api_list_keys") }, 200, headers);
    }

    if (route === "/admin/v1/api-keys/revoke" && req.method === "POST") {
      if (!(Deno.env.get("ORIGIN_ADMIN_KEY") ?? "")) return response({ error: "admin_not_configured" }, 503, headers);
      if (!admin(req)) return response({ error: "invalid_admin_key" }, 401, headers);
      const body = await bodyJson(req);
      if (!body) return response({ error: "invalid_json_or_body_too_large" }, 400, headers);
      const prefix = typeof body.key_prefix === "string" ? body.key_prefix.trim() : "";
      if (!/^org_live_[A-Za-z0-9_-]{6,24}$/.test(prefix)) return response({ error: "invalid_key_prefix" }, 422, headers);
      const revoked = await call<boolean>(db, "origin_api_revoke_key", { p_key_prefix: prefix });
      return response({ revoked }, revoked ? 200 : 404, headers);
    }

    if (route === "/v1/models" && req.method === "GET") {
      const raw = clientKey(req);
      if (!raw) return response({ error: "missing_or_invalid_bearer_key" }, 401, headers);
      const keyHash = await hash(raw);
      const valid = await call<boolean>(db, "origin_api_validate_key", { p_key_hash: keyHash });
      if (!valid) return response({ error: "invalid_api_key" }, 401, headers);

      // No checkpoint-backed models are advertised until the inference runtime is connected.
      return response({ object: "list", data: [] }, 200, headers);
    }

    if (route === "/v1/usage" && req.method === "GET") {
      const raw = clientKey(req);
      if (!raw) return response({ error: "missing_or_invalid_bearer_key" }, 401, headers);
      const keyHash = await hash(raw);
      const valid = await call<boolean>(db, "origin_api_validate_key", { p_key_hash: keyHash });
      if (!valid) return response({ error: "invalid_api_key" }, 401, headers);
      const requestedLimit = Number(Deno.env.get("ORIGIN_RATE_LIMIT_PER_MINUTE") ?? "60");
      const limit = Number.isInteger(requestedLimit) && requestedLimit >= 1 && requestedLimit <= 10000 ? requestedLimit : 60;
      const allowed = await call<boolean>(db, "origin_api_consume_rate_limit", {
        p_key_hash: keyHash,
        p_limit: limit,
      });
      if (!allowed) {
        const retry = 60 - Math.floor((Date.now() / 1000) % 60);
        return response({ error: "rate_limit_exceeded" }, 429, { ...headers, "retry-after": String(retry) });
      }
      const rows = await call<unknown[]>(db, "origin_api_get_usage", { p_key_hash: keyHash });
      if (!rows?.length) return response({ error: "invalid_api_key" }, 401, headers);
      return response({ data: rows[0] }, 200, headers);
    }

    if (route === "/v1/chat/completions" && req.method === "POST") {
      const raw = clientKey(req);
      if (!raw) return response({ error: "missing_or_invalid_bearer_key" }, 401, headers);
      const keyHash = await hash(raw);
      const valid = await call<boolean>(db, "origin_api_validate_key", { p_key_hash: keyHash });
      if (!valid) return response({ error: "invalid_api_key" }, 401, headers);
      const requestedLimit = Number(Deno.env.get("ORIGIN_RATE_LIMIT_PER_MINUTE") ?? "60");
      const limit = Number.isInteger(requestedLimit) && requestedLimit >= 1 && requestedLimit <= 10000 ? requestedLimit : 60;
      const allowed = await call<boolean>(db, "origin_api_consume_rate_limit", {
        p_key_hash: keyHash,
        p_limit: limit,
      });
      if (!allowed) {
        const retry = 60 - Math.floor((Date.now() / 1000) % 60);
        return response({ error: "rate_limit_exceeded" }, 429, { ...headers, "retry-after": String(retry) });
      }
      return response({
        error: "inference_runtime_not_connected",
        message: "APIキー認証は通過しましたが、ORIGIN Architectの推論ランタイムは未接続です。",
      }, 503, headers);
    }

    return response({ error: "not_found" }, 404, headers);
  } catch (error) {
    const code = error instanceof Error ? error.message : "internal_error";
    return response({ error: code }, code === "database_operation_failed" ? 503 : 500, headers);
  }
});
