# ORIGIN AutoPilot Monitor MVP 0.2

Windows PCからGitHub Actionsの直近runを一度だけ読み取り、run IDごとの状態を記録する小さなモニターです。GPU学習やKaggleへの接続は行いません。

## 必要なもの

- Python 3.11以上
- 資格情報を検出する場合は、選択元の明示が必要です。

HTTPクライアントはGitHub REST APIの `GET /repos/Rihiii/Origin-Project/actions/runs?per_page=100` のみを許可し、別URLとリダイレクトを拒否します。Actionsの起動・再実行・キャンセルや、push、Kaggle API/CLIの呼び出しはありません。APIからは最新100件を取得します。

**0.2は信頼できるtoken権限検証器を持たないため、tokenを検出してもAPIへ接続しません。** GitHub CLIや環境変数のtokenに対し、自己申告マーカーだけで`Actions: Read-only`を証明できないためです。scope verifierが追加されるまでは、オンライン取得は意図的に停止します。

## 起動

PowerShellでリポジトリのルートから実行します。

```powershell
py -3.11 .\autopilot-monitor\autopilot_monitor.py
```

起動1回で処理して終了します。環境変数tokenがあるのに選択元が未指定なら`credential_source_unselected`、選択元からtokenを取得できても権限を検証できなければ`auth_scope_unverified`で終了します。どちらもHTTPリクエストは送りません。常駐、ポーリング、タスクスケジューラへの登録はありません。`Ctrl+C`で停止できます。

## 認証

どの資格情報を選ぶか、環境変数`ORIGIN_AUTOPILOT_CREDENTIAL_SOURCE`で明示します。使用できる値は`github_cli`、`ORIGIN_AUTOPILOT_GITHUB_TOKEN`、`GH_TOKEN`、`GITHUB_TOKEN`です。未指定時にこれら環境変数のtokenが設定されていれば`credential_source_unselected`になります。未指定かつ環境変数tokenもなければ`not_configured`となり、GitHub CLIの認証状態も調べません。未対応の選択値も`credential_source_unselected`です。複数の資格情報が存在しても優先順位を自動推測しません。

```powershell
$env:ORIGIN_AUTOPILOT_CREDENTIAL_SOURCE = "ORIGIN_AUTOPILOT_GITHUB_TOKEN"
$env:ORIGIN_AUTOPILOT_GITHUB_TOKEN = "<Actions: Read-onlyに限定したtoken>"
```

`github_cli`を選んだ場合は`gh auth token --hostname github.com`を使います。その子プロセスからは`GH_TOKEN`、`GITHUB_TOKEN`、`ORIGIN_AUTOPILOT_GITHUB_TOKEN`を取り除き、CLI選択時に環境tokenへすり替わらないようにします。環境変数sourceを選べば、その変数だけを読みます。

対象repoのfine-grained tokenには`Actions: Read-only`だけを付与してください。ただしこのアプリにはtoken設定を照会する仕組みがないため、権限の目視確認や旧`ORIGIN_AUTOPILOT_GITHUB_TOKEN_SCOPE`マーカーがあっても、接続許可には使いません。選択した環境変数が空、または`github_cli`が未導入・未認証でtokenを取得できない場合は`not_configured`です。選択元からtokenを取得できても権限証明がない場合は`auth_scope_unverified`となり、tokenを破棄して接続しません。token値をコンソールやファイルへ書き出しません。

## 保存先とログ

- SQLite: `%LOCALAPPDATA%\OriginAutoPilot\monitor.sqlite3`
- 単一起動ロック: `%LOCALAPPDATA%\OriginAutoPilot\monitor.lock`
- 現在の出力: 認証状態と安全なエラー分類。scope verifierがないためrun取得結果は表示しません。

リポジトリ内にはDBや取得したrunデータを保存しません。SQLiteにはrun ID、workflow名、run番号、status、conclusion、GitHub上のrun URL、更新時刻と状態履歴を保存します。認証情報、API応答本文、例外本文は保存・表示しません。DBとlockのACLは`%LOCALAPPDATA%`から継承します。アプリ独自のACL設定やDB暗号化は行いません。

60秒のmonotonic deadlineはHTTP試行開始時・retry待機時・応答読み取り後に確認します。1回のsocket timeoutは最大10秒か残りdeadlineの短い方です。`urllib`のtimeoutは通信停止時間の上限であり、データが少しずつ届くslow-drip応答を60秒で中断する保証はありません。SQLiteのbusy timeoutは最大5秒で、HTTP deadlineの対象外です。したがって60秒はプロセス全体の厳密なwall-clock上限ではありません。

## オフラインテスト

ネットワーク接続なしで標準ライブラリの`unittest`を使います。

```powershell
py -3.11 -m unittest discover -s .\autopilot-monitor\tests -v
```

テストでは許可外URL、token source選択、scope fail-closed、秘密値のrepr/引数/エラー出力、401/404/403/429/5xx、DNS/timeout/HTTP protocol error、retry上限、deadline、SQLite破損/lock/rollback、異常終了後のlock再取得をmockまたは一時DBで確認します。GitHub APIには接続しません。

## 未実装

- Kaggle接続や学習操作（Adapterの`not_configured`表示だけ）
- 常駐監視、スケジューラ、通知
- Actions run一覧の100件を超えるページ取得
- runの再実行、キャンセル、Artifacts/Checkpoints操作
