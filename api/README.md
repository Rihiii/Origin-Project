# ORIGIN API — 無料ホスティング準備

## Supabase PostgreSQL（ホスト環境）

Supabaseの専用プロジェクトに、非公開スキーマ `origin_private` と次のテーブルを作成します。

- `origin_private.api_keys`: APIキーのSHA-256ハッシュ、表示用prefix、名称、作成・失効日時
- `origin_private.api_usage`: APIキーごとのリクエスト数と最終利用日時
- `origin_private.api_rate_windows`: 分単位のレート制限カウンター

生のAPIキーは保存しません。発行時だけ返します。テーブルはpublic/anon/authenticatedからアクセスできないようにしています。

### 接続設定

Renderの環境変数にSupabaseのPostgres接続URLを `ORIGIN_DATABASE_URL` として登録します。接続URLはサーバー専用の秘密情報です。Supabase DashboardのConnectからShared PoolerのSession mode接続文字列を取得してください。SSLを必須にします。接続URLをGitHubやアプリへ保存しないでください。

ローカルでは `ORIGIN_DATABASE_URL` を設定しなければ、従来どおりSQLiteが使われます。

## Render無料Web Service

このリポジトリの `render.yaml` はFreeプランを明示します。Blueprint作成時にプランと料金を確認し、無料であることを確認できない場合は作成を中止してください。Render Freeはアイドル時に停止し、ローカルファイルは永続保存されません。APIキーDBはSupabaseを使用します。

### Render環境変数

- `ORIGIN_DATABASE_URL`: Supabase Postgres接続文字列（Secret）
- `ORIGIN_ADMIN_KEY`: Renderが生成する秘密値
- `ORIGIN_CORS_ORIGINS`: 実際のWebアプリOriginに置き換える
- チェックポイントが存在しない間は `/v1/models` にモデルは表示されず、チャットは503を返します。学習済みフォルダがない状態でモデルを装いません。

## 無料枠の注意

Freeプランは可用性・起動時間・永続ディスクを保証しません。Supabase Freeにも停止や容量の上限があります。使用量が無料枠を超えそうな場合は、課金へ自動移行する前に停止・確認してください。


## Supabaseへの会話・メモリ永続化

`ORIGIN_DATABASE_URL` を設定すると、APIキー・会話履歴・明示保存メモリはSupabase PostgreSQLに保存されます。キーごとにデータが分離され、会話履歴はJSONB、メモリは個別行として保存されます。通常の会話内容を自動で長期記憶に登録することはありません。

Render Freeのローカルファイルシステムは永続保存先にしないでください。接続URLはサーバー環境変数として設定し、ソースコードやクライアントアプリには含めないでください。
