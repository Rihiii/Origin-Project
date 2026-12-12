-- ORIGIN API Edge Function専用RPC。APIキー本体は保存せずSHA-256ハッシュのみを扱う。
create or replace function public.origin_api_create_key(p_key_hash text, p_key_prefix text, p_name text)
returns void language plpgsql security definer set search_path = pg_catalog, origin_private
as $$
begin
  if p_key_hash !~ '^[0-9a-f]{64}$' then raise exception 'invalid key hash'; end if;
  if length(p_key_prefix) < 8 or length(p_key_prefix) > 32 then raise exception 'invalid key prefix'; end if;
  if length(btrim(p_name)) < 1 or length(p_name) > 80 then raise exception 'invalid key name'; end if;
  insert into origin_private.api_keys (key_hash, key_prefix, name) values (p_key_hash, p_key_prefix, btrim(p_name));
  insert into origin_private.api_usage (key_hash) values (p_key_hash);
end;
$$;
create or replace function public.origin_api_validate_key(p_key_hash text)
returns boolean language sql stable security definer set search_path = pg_catalog, origin_private
as $$ select exists (select 1 from origin_private.api_keys where key_hash = p_key_hash and revoked_at is null); $$;
create or replace function public.origin_api_consume_rate_limit(p_key_hash text, p_limit integer)
returns boolean language plpgsql security definer set search_path = pg_catalog, origin_private
as $$
declare v_window bigint; v_count integer;
begin
  if p_key_hash !~ '^[0-9a-f]{64}$' or p_limit < 1 or p_limit > 10000 then return false; end if;
  if not exists (select 1 from origin_private.api_keys where key_hash = p_key_hash and revoked_at is null) then return false; end if;
  v_window := floor(extract(epoch from clock_timestamp()) / 60)::bigint;
  insert into origin_private.api_rate_windows (key_hash, window_start, request_count) values (p_key_hash, v_window, 1)
  on conflict (key_hash, window_start) do update set request_count = origin_private.api_rate_windows.request_count + 1
  returning request_count into v_count;
  delete from origin_private.api_rate_windows where window_start < v_window - 2;
  if v_count > p_limit then return false; end if;
  insert into origin_private.api_usage (key_hash, request_count, last_request_at) values (p_key_hash, 1, now())
  on conflict (key_hash) do update set request_count = origin_private.api_usage.request_count + 1, last_request_at = excluded.last_request_at;
  return true;
end;
$$;
create or replace function public.origin_api_get_usage(p_key_hash text)
returns table (key_prefix text, name text, created_at timestamptz, request_count bigint, last_request_at timestamptz)
language sql stable security definer set search_path = pg_catalog, origin_private
as $$
  select k.key_prefix, k.name, k.created_at, coalesce(u.request_count, 0), u.last_request_at
  from origin_private.api_keys k left join origin_private.api_usage u on u.key_hash = k.key_hash
  where k.key_hash = p_key_hash and k.revoked_at is null;
$$;
create or replace function public.origin_api_list_keys()
returns table (key_prefix text, name text, created_at timestamptz, revoked_at timestamptz, request_count bigint, last_request_at timestamptz)
language sql stable security definer set search_path = pg_catalog, origin_private
as $$
  select k.key_prefix, k.name, k.created_at, k.revoked_at, coalesce(u.request_count, 0), u.last_request_at
  from origin_private.api_keys k left join origin_private.api_usage u on u.key_hash = k.key_hash order by k.created_at desc;
$$;
create or replace function public.origin_api_revoke_key(p_key_prefix text)
returns boolean language plpgsql security definer set search_path = pg_catalog, origin_private
as $$
declare v_count integer;
begin
  update origin_private.api_keys set revoked_at = now() where key_prefix = p_key_prefix and revoked_at is null;
  get diagnostics v_count = row_count;
  return v_count > 0;
end;
$$;
revoke all on function public.origin_api_create_key(text, text, text) from public, anon, authenticated;
revoke all on function public.origin_api_validate_key(text) from public, anon, authenticated;
revoke all on function public.origin_api_consume_rate_limit(text, integer) from public, anon, authenticated;
revoke all on function public.origin_api_get_usage(text) from public, anon, authenticated;
revoke all on function public.origin_api_list_keys() from public, anon, authenticated;
revoke all on function public.origin_api_revoke_key(text) from public, anon, authenticated;
grant execute on function public.origin_api_create_key(text, text, text) to service_role;
grant execute on function public.origin_api_validate_key(text) to service_role;
grant execute on function public.origin_api_consume_rate_limit(text, integer) to service_role;
grant execute on function public.origin_api_get_usage(text) to service_role;
grant execute on function public.origin_api_list_keys() to service_role;
grant execute on function public.origin_api_revoke_key(text) to service_role;
comment on function public.origin_api_create_key(text, text, text) is 'ORIGIN Edge Function専用。APIキーのSHA-256ハッシュのみを保存する。';
comment on function public.origin_api_consume_rate_limit(text, integer) is 'ORIGIN Edge Function専用。APIキーごとの分単位レート制限と利用回数を原子的に更新する。';
