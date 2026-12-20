# ORIGIN AutoPilot Monitor 1.2

Windows PCから`Rihiii/Origin-Project`のGitHub Actions runを一度だけ読み取り、run IDごとの状態をローカルに記録します。認証はGitHub AppのInstallation Access Tokenを使い、対象リポジトリの`Actions: read`だけを要求します。Actionsの起動・再実行・キャンセル、Kaggle接続・学習は行いません。

## 必要なもの

- Windows 10/11
- Python 3.11以上
- GitHub AppのClient ID、およびユーザーが管理するApp秘密鍵PEM
- 実行時依存の`cryptography`（`requirements.txt`）

Appの作成・インストールや鍵・Tokenの取得はこのプログラムでは行いません。GitHub Appは`Rihiii/Origin-Project`だけにインストールし、Repository permissionは`Actions: read`に設定してください。対象の正規Repository IDは`1489789064`に固定しています。AppのInstallation Access Tokenは起動中のメモリにだけ保持します。

## 初期設定

PowerShellでリポジトリのルートから実行します。App Client IDと固定Repository IDは秘密ではありません。秘密鍵は環境変数やコマンド引数に置きません。

```powershell
py -3.11 -m pip install -r .\autopilot-monitor\requirements.txt
$env:ORIGIN_AUTOPILOT_GITHUB_APP_CLIENT_ID = "<GitHub App Client ID>"
$env:ORIGIN_AUTOPILOT_GITHUB_REPOSITORY_ID = "1489789064"
py -3.11 .\autopilot-monitor\autopilot_monitor.py --configure-private-key
```

鍵の設定モードではファイル選択画面で既存のPEMを指定します。プログラムは最大2,560 byteまで読み、RSA鍵として検証した後、Windows Credential Managerの`CRED_TYPE_GENERIC`資格情報として保存します。プログラムは鍵をファイルへ書きません。選択元のPEMファイルは利用者が管理し、必要に応じて別途安全に削除してください。資格情報の読み書きに失敗した場合、GitHubへの接続は行いません。

## 実行と認証

```powershell
py -3.11 .\autopilot-monitor\autopilot_monitor.py
```

通常起動は1回の監視で終了し、プロセス自体は常駐・ポーリングしません。定期実行は別途、Windows Task Schedulerへの登録が必要です。Client IDまたはRepository IDが未設定なら`not_configured`または`invalid_app_config`で通信前に終了します。Repository IDは環境変数でも`1489789064`との完全一致を必須とし、別ID、先頭ゼロ付きID、不正形式は拒否します。環境変数tokenや`gh` CLIにはフォールバックしません。

JWTは`RS256`で署名し、`iss`にはClient ID、`iat`には現在時刻の60秒前、`exp`には現在時刻の9分後を設定します。期限は`iat`から10分です。固定した`Rihiii/Origin-Project`のInstallation endpointからInstallation IDを取得し、所有者、選択済みrepository設定、Actions権限を確認します。Installation Token発行時は`repository_ids`を固定ID`1489789064`ひとつにし、`permissions`を`{"actions":"read"}`に限定します。応答のRepository IDと`full_name`が固定対象に一致すること、権限、期限を検証します。`expires_at`はUTC timezone-aware形式を要求し、検証時刻から5分以内に失効するTokenと、発行リクエスト開始時刻から1時間＋5分の許容時刻誤差を超える期限を拒否します。対象外repository、追加・書き込み権限、期限切れのTokenも拒否します。Tokenの長さや既知のprefixは仮定しません。

Tokenはメモリ内で管理し、期限まで5分を切る前に再発行します。Actions readが401を返した場合に限り、Tokenを一度だけ再発行して読み取りを再試行します。403、権限不一致、その他の認証失敗は即時停止します。

## Windows Task Scheduler

PowerShellでリポジトリのルートから登録します。

```powershell
py -3.11 .\autopilot-monitor\autopilot_monitor.py --install-schedule
```

固定名`ORIGIN AutoPilot GitHub Actions Monitor 0.4`のユーザー単位タスクを作り、15分ごとに監視プログラムを1回起動して終了します。既存タスクを強制上書きしません。登録時のClient IDと固定Repository IDはタスクの起動引数に保存されます。これらは公開情報です。秘密鍵は引き続きWindows Credential Managerに置き、鍵やInstallation Tokenをタスク引数・環境変数に渡しません。タスクは対話ユーザーのログオン中に実行します。

```powershell
py -3.11 .\autopilot-monitor\autopilot_monitor.py --pause-schedule
py -3.11 .\autopilot-monitor\autopilot_monitor.py --resume-schedule
```

一時停止は次回以降の起動を止めます。すでに動作中の1回分は強制終了せず、通常終了または安全なエラー終了まで実行します。各回には既存の二重起動ロックと60秒の監視期限が適用されます。再起動後はログオン後に次の15分周期で起動し、%LOCALAPPDATA%のSQLite履歴から状態を継続します。電源断中に予定された実行を即時再生する仕組みではありません。監視対象はGitHub APIが返す直近100件です。

429では`Retry-After`を尊重し、再試行回数と待機時間を制限します。通信・認証・DB障害時は非ゼロで終了し、成功同期として扱いません。

## 緊急停止スイッチと承認ポリシー

緊急停止スイッチは`%LOCALAPPDATA%\OriginAutoPilot\STOP`に永続マーカーを作成します。マーカーが存在する間、通常のGitHub監視はGitHub App認証情報を読む前に終了し、ネットワーク要求を送りません。すでに開始済みの1回分や処理中のHTTP要求を強制キャンセルする機能ではなく、次の監視起動から遮断します。Task Scheduler自体は残りますが、各起動は停止スイッチでブロックされます。ローカルの`--status`、`--audit`、`--diagnose`、`--diagnose-json`、`--health-json`、`--health-history-json`、`--task-list-json`、`--task-events-json`、`--safety-status`と、停止スイッチの明示操作は利用できます。`--forensics`のGitHub読み取りは停止マーカーがある間は実行しません。

```powershell
py -3.11 .\autopilot-monitor\autopilot_monitor.py --engage-stop
py -3.11 .\autopilot-monitor\autopilot_monitor.py --safety-status
py -3.11 .\autopilot-monitor\autopilot_monitor.py --release-stop
```

解除コマンドはマーカーだけを取り除き、監視を起動しません。監視を再開するには次回のスケジュール実行か、利用者が通常コマンドを起動する必要があります。スケジュール自体を止める場合は`--pause-schedule`も別途使用してください。

読み取り専用操作（GitHub Actions read、失敗Runのジョブ調査、ローカルstatus、ローカルaudit、ローカルdiagnose、統合health report）のみをポリシー上許可します。コード変更、commit/push、学習開始・再実行、workflow dispatch/rerun/cancel、Artifact削除、checkpoint上書き、本番deployは`approval_required`です。未登録の操作は`denied`となります。承認プロバイダーがない場合、変更系操作は拒否されます。0.6では変更系操作自体を実装しておらず、承認ゲートの共通判定ロジックを用意した段階です。今後の実行アダプターは副作用を起こす前にこのポリシーを通過させる必要があります。


## 統合ヘルスレポート（1.0）

`--health-json`は、ローカルDB監査、既存の異常検知、安全停止スイッチ、Muse/Kaggleアダプターの設定状態を一つのJSONにまとめます。Museなどの別プロセスが状態を読み取るための統合スナップショットです。

```powershell
py -3.11 .\autopilot-monitor\autopilot_monitor.py --health-json
```

このコマンドはSQLiteを読み取り専用で開き、GitHub/Kaggle/Museへ接続しません。GitHub認証やAPI接続の成否は検査せず、`github_authentication: not_checked_offline`として示します。監査と診断は順番に独立した読み取りを行うため、進行中の監視と同時実行された場合の完全な同一時点スナップショットではありません。DB修復、イベント送信、workflow操作、学習、checkpoint操作、デプロイも行いません。DBファイルの絶対パスや秘密情報はJSONに含めません。

主な結果：
- `healthy`: 監査とローカル診断に問題がない状態
- `attention_required`: DB監査または異常検知に人の確認が必要な状態
- `safe_stopped`: ローカル検査は正常だが、永続停止スイッチが有効な状態
- `unavailable`: ローカルDBが存在せず、状態を評価できない状態

`read_only`、`network_accessed`、`automatic_actions_allowed`、`actions_taken`を明示します。終了コードは正常/安全停止0、要確認1、DB不在など評価不能2です。安全停止中もローカルの読み取り専用検査は利用できます。


## ヘルス履歴と状態差分（1.1）

`--health-history-json`は、1.0の統合ヘルスレポートを取得し、今回のスナップショットを専用SQLiteへ追記したうえで、直前のスナップショットとの差分をJSONで返します。

```powershell
py -3.11 .\autopilot-monitor\autopilot_monitor.py --health-history-json
```

既定の履歴保存先は`%LOCALAPPDATA%\OriginAutoPilot\health-history.sqlite3`です。運用DBの`monitor.sqlite3`とは別ファイル・別テーブルで管理し、`monitor.sqlite3`は引き続き読み取り専用です。履歴側に想定外のテーブル、壊れたSQLite、必要な列がない既存スキーマがある場合は、上書き・自動修復せず`history_unavailable`（終了コード2）で停止します。履歴保存先を運用DBやSTOPマーカーと同じパスにする指定も拒否します。

初回実行は`baseline: true`として基準点を保存します。2回目以降は、状態フィンガープリント、全体status/decisionの遷移、findingの新規発生・継続・解消、重大度の変更を返します。findingの同一性は検知コードと対象workflow/runなどの安定情報で判定し、メッセージ文面や時刻だけの変化を新規異常として扱いません。状態フィンガープリントから評価時刻や揮発性カウンターを除外するため、単に監視時刻が更新されただけでは`changed: true`になりません。

このコマンドは履歴DBへの追記を行うため、`--health-json`とは異なり完全な読み取り専用ではありません。追記先は専用のローカルDBだけで、既存のスナップショットを更新・削除しません。履歴の自動削除・自動圧縮も行わず、保存容量とバックアップは利用者が管理します。ヘルス情報にはworkflow名、run ID、findingの根拠が含まれるため、Windowsユーザープロファイル内で管理し、共有時には内容を確認してください。秘密鍵・Token・環境変数・GitHub生ログは保存しません。

GitHub/Kaggle/Museへの通信、Museへの送信、workflowの再実行・キャンセル、学習、checkpoint変更、修復、デプロイは行いません。結果には`network_accessed: false`、`automatic_actions_allowed: false`、`actions_taken: []`を明示します。Action policy上、ローカル履歴への追記は`local_health_history_append: approval_required`として読み取り専用操作と区別します。利用者がコマンドを明示的に起動した場合に限り、今回のスナップショットを追記します。

終了コードは元のヘルス状態を引き継ぎ、正常/安全停止0、要確認1、評価不能または履歴DBエラー2です。履歴DBエラー時は既存ファイルを上書きしません。既存の`--health-json`の読み取り専用動作は変更していません。



## ローカルTask Inboxと人間承認台帳（1.2）

`1.2`では、Muse/Codexなどの将来のタスク受け入れに備え、型付きタスク提案をローカルに保存し、人間の承認・却下・取消と監査イベントを管理するTask Inboxを追加します。現段階の投入元は`manual`のみです。Muse/Codexからの自動受信、タスク実行エンジン、任意コマンド実行は実装していません。

既定の保存先は`%LOCALAPPDATA%\OriginAutoPilot\task-inbox.sqlite3`です。運用DB、ヘルス履歴DB、STOPマーカーとは別ファイルで、パスが衝突する場合は拒否します。既存DBに未知のテーブルや不完全なスキーマがある場合は、上書き・自動修復せずに停止します。

### 受け入れ可能なタスク

受け入れる`action`は固定リストです。

- `local_health_report`
- `local_health_history_report`
- `local_database_audit`
- `local_monitor_diagnosis`
- `github_failure_forensics`（`arguments`は正の整数`run_id`のみ）
- `fixed_autopilot_test_suite`

すべてのタスクは`pending_approval`で登録されます。任意のshellコマンド、PowerShell文字列、Pythonコード、任意URL、任意ファイルパスはスキーマ上受け入れません。`request_note`は短いメモ欄であり、実行命令やモデルへの指示として扱いません。投入時の`idempotency_key`が同じで内容も同じなら既存タスクを返し、同じキーで内容が異なる場合は`idempotency_conflict`として拒否します。

PowerShell例：

```powershell
@'
{
  "schema_version": 1,
  "idempotency_key": "manual-20261220-0001",
  "source": "manual",
  "action": "local_health_report",
  "arguments": {},
  "request_note": "ローカルのヘルス状態を確認する提案"
}
'@ | py -3.11 .\autopilot-monitor\autopilot_monitor.py --task-enqueue-stdin
```

### 一覧・承認・却下・取消・履歴確認

```powershell
$taskId = "<TASK_ID>"  # 一覧で確認したtask_idに置き換える
py -3.11 .\autopilot-monitor\autopilot_monitor.py --task-list-json
py -3.11 .\autopilot-monitor\autopilot_monitor.py --task-list-json --task-status-filter pending_approval
py -3.11 .\autopilot-monitor\autopilot_monitor.py --task-approve $taskId --task-review-note "内容を確認しました"
py -3.11 .\autopilot-monitor\autopilot_monitor.py --task-reject $taskId --task-review-note "理由を記録"
py -3.11 .\autopilot-monitor\autopilot_monitor.py --task-cancel $taskId
py -3.11 .\autopilot-monitor\autopilot_monitor.py --task-events-json $taskId
```

`--task-approve`は承認記録を残すだけで、タスクは実行しません。出力にも`execution_started: false`と`execution_supported: false`を含めます。実行エンジンは別段階で、型・引数・権限・承認状態・停止スイッチ・実行ロック・再試行条件を実装してから追加します。却下済みタスクの再承認や、完了状態からの不正な遷移は拒否します。保留中または承認済みタスクは明示的に取消できます。

`task_events`は提出・承認・却下・取消の履歴を追記専用で保持し、SQLite triggerでUPDATE/DELETEを拒否します。タスク本体の状態は許可された状態遷移に従って更新します。タスク情報には運用上の識別情報が含まれる可能性があるため、共有する前に内容を確認してください。APIキー、Token、秘密鍵、Authorization header、GitHub生ログは投入しないでください。

この機能は外部ネットワークへ接続せず、Muse/Codexを起動せず、GitHub Actionsも操作しません。`source`は現段階では`manual`以外を拒否します。Muse/Codexとの受信契約と認証が正式に決まるまで、外部エージェントを送信元として偽装することはできません。


## ローカル状態の確認

GitHubへの通信を行わず、既存SQLiteを読み取り専用で開いて監視記録とMuse outboxの件数を表示します。

```powershell
py -3.11 .\\autopilot-monitor\\autopilot_monitor.py --status
```

DBが存在しない場合はその旨を表示し、DBやテーブルを新規作成しません。表示対象は記録済みrun件数、status別件数、最新のrun観測時刻、Muse outboxのpending/sent件数、再送待ち件数、最大再送失敗回数、最古の未送信時刻、次回再試行時刻、最新試行時刻です。status確認はSQLiteを読み取り専用で開き、ネットワーク通信やDB変更を行いません。旧形式DBでoutboxテーブルが未作成の場合も、その状態を明示します。通知送信アダプターは引き続き未設定です。


## ローカル異常検知

`--diagnose`は既存SQLiteだけを読み取り、監視停止・長時間更新されないrun・連続失敗・Muse outboxの滞留を検知します。判定は決定的な固定閾値を使い、異常が見つかった場合は終了コード1、正常なら0、DBを読めない場合は2を返します。検知は通知・停止・再実行・キャンセル等の副作用を起こしません。

- 監視データの最終観測が45分より古い
- in_progress runのGitHub更新時刻が2時間より古い
- 同一workflowの直近3件のcompleted runが連続failure
- Outbox pendingが100件以上
- pending eventのdelivery failure回数が5回以上

実行例：

```powershell
py -3.11 .\autopilot-monitor\autopilot_monitor.py --diagnose
```

`--diagnose-json`は同じ読み取り専用診断をJSONで出力します。各findingには重大度（`high` / `medium` / `info`）、検知コード、根拠データ、推奨対応、`automatic_action: none`を含みます。連続失敗の場合は対象workflowごとに直近3件のrun番号・run ID・GitHub run URLを含めます。URLは固定した`Rihiii/Origin-Project`とローカルに保存されたrun IDから生成し、任意ホストへのリンクを採用しません。

重大度と推奨対応は決定的なルールです。`high`は連続失敗、DB/outboxスキーマ不整合、通知再送失敗の上限到達など、優先して人が確認する項目です。`medium`は監視データの古さ、長時間更新されないrun、Outbox滞留など、状況確認が必要な警告です。`info`はまだrun記録がない状態です。warningが1件以上ある場合は`decision: manual_review_required`、warningがなければ`no_action_required`となります。

実行例：

```powershell
py -3.11 .\autopilot-monitor\autopilot_monitor.py --diagnose-json
```

レポートには`read_only: true`、`network_accessed: false`、`automatic_actions_allowed: false`、`actions_taken: []`を明示します。終了コードはテキスト診断と同じで、正常0、warningあり1、診断不能2です。JSONは標準出力のみで、ファイル作成やDB更新は行いません。秘密情報やGitHub API応答本文も出力しません。

連続失敗判定はローカルに記録された範囲です。長時間実行はGitHubの`updated_at`を基準にした警告であり、runが停止していると断定するものではありません。推奨対応は人が確認するための情報であり、再実行・キャンセル・学習・昇格・通知を実行しません。閾値は定数としてコードに固定し、将来の変更はテストとレビューの対象にします。

## GitHub Actions失敗Runの読み取り専用調査

`--forensics RUN_ID`は、ローカルSQLiteに記録済みの`completed`かつ`failure`のRun IDだけを対象に、GitHub Actionsのジョブ一覧とステップの状態を読み取ります。GitHub Appは既存と同じ固定repositoryの`Actions: read`権限を使います。新しい書き込み権限や別の接続先は追加しません。

```powershell
py -3.11 .\autopilot-monitor\autopilot_monitor.py --forensics 50463924745
```

出力はJSONです。ジョブ名、job ID、実行状態、結論、開始/終了時刻、ステップ名と失敗したステップを含みます。対象のRun/JobページへのURLも固定repositoryと数値IDから生成します。ジョブ数はAPIの1ページ最大100件に制限し、超過した場合は`jobs_truncated: true`で明示します。

生ログ、コマンド出力、環境変数、Artifactは取得・表示・保存しません。診断対象はローカルDBに存在する失敗Runに限定し、Run IDを任意URLとして扱いません。DBは`mode=ro`で開き、通知、再実行、キャンセル、学習、checkpoint変更、昇格は一切行いません。安全停止マーカーが存在する場合は認証・通信の前にブロックします。

Run IDがローカルDBに存在しない場合は通信せず`run_not_found`、失敗Runでない場合は`run_not_failed`で終了します。成功時は終了コード0、調査不能または通信・認証エラーは2です。調査は一時的な単一起動ロックを除き、SQLiteや監視履歴を変更しません。

失敗したJobがあってもステップ情報が返らない場合があります。その場合は`failed_jobs_without_failed_step_metadata`として出し、Jobページでの人による確認を促します。これはログ本文を取得しない安全設計による制約です。

## ローカルDBの読み取り専用監査

SQLiteの`quick_check`、必須テーブル/カラム、外部キー参照、Muse outboxの再送メタデータと送信状態の整合性を検査します。DBが存在しない場合や整合性問題がある場合は終了コード2を返します。監査は`mode=ro`で接続し、修復・マイグレーション・テーブル作成・ネットワーク通信を行いません。古いDBでMuse outboxが未作成の場合は`missing_optional`として示し、コアDBが健全なら監査を通過します。

```powershell
py -3.11 .\autopilot-monitor\autopilot_monitor.py --audit
```

監査で異常が見つかった場合、DBファイルを直接編集・削除せず、まずバックアップを確保して原因を調査します。

## 状態分類とMuse通知

状態履歴は`run_id`をキーに重複を除き、`queued`、`in_progress`、`completed`の変化を記録します。完了結果は`success`、`failure`、`cancelled`、`timed_out`に分類します。未知の状態や結論は`unknown`とし、成功扱いにしません。Muse通知インターフェースには状態変化だけを渡します。0.5ではoutboxの再送状況をローカルstatusに表示しますが、実送信アダプターは未設定のままです。Museから正式な受信仕様が提示されるまでは、送信先・認証方式・payload形式を推測して実装しません。

状態変化と同じSQLiteトランザクション内で、通知イベントを`muse_notification_outbox`へ保存します。通知送信に失敗したり、Museが未設定だったりしても、イベントは`pending`として残り、次回以降の監視で再送対象になります。成功応答を受けたイベントだけを`sent`に変更します。1回の監視で送信対象にするのは最大100件です。送信失敗時は60秒から始まる指数バックオフを使い、最大待機時間は1時間です。通知本文・認証情報・GitHub API応答本文はoutboxに保存しません。

各通知にはSQLiteが発行した不変の`event_id`を付けます。将来のWebhook受信側は、このIDを冪等性キーとして重複処理を防止してください。Webhookが受信後に応答だけ失われた場合、AutoPilotは同じ`event_id`で再送する可能性があるため、配信保証はat-least-onceです。受信側の冪等性処理なしにexactly-once配信を保証するものではありません。

このリポジトリにはMuseのWebhook URLやAPI仕様がありません。0.4では`MuseNotifier`インターフェースを定義し、未設定アダプターは`not_configured`を返して外部接続しません。接続する場合の方式は、Muse側の仕様が確定してから、明示設定されたHTTPS JSON webhookを使い、接続先を検証し、必要な認証情報をCredential Managerに保管する設計です。現段階では送信処理を実装していません。

## 通信と秘密情報

- HTTPSの固定`api.github.com`宛先のみ許可します。許可する操作は対象repositoryのInstallation参照、Installation Token発行、Actions run一覧GETです。
- HTTPリダイレクトは拒否します。Tokenを別ホストへ転送しません。
- JWT、秘密鍵、Installation Token、API応答本文、例外本文はログやSQLiteへ出しません。
- 資格情報にはWindows Credential ManagerのGeneric credentialを使います。Blobが2,560 byteを超える場合は停止します。
- GitHub APIのActions endpointから直近100件を取得します。書き込みAPI、workflow実行・再実行・キャンセルAPIは許可しません。

## 保存先とログ

- SQLite: `%LOCALAPPDATA%\OriginAutoPilot\monitor.sqlite3`
- 単一起動ロック: `%LOCALAPPDATA%\OriginAutoPilot\monitor.lock`
- 出力: 同期結果または安全なエラー分類

SQLiteにはrun ID、workflow名、run番号、status、conclusion、GitHub上のrun URL、更新時刻、状態履歴、およびMuse通知outboxを保存します。outboxには通知イベントの状態・配信試行回数・次回試行時刻・安全なエラー分類だけを保存します。認証情報やAPI応答本文は保存しません。DBとlockのACLは`%LOCALAPPDATA%`から継承します。60秒のmonotonic deadline、HTTP timeout、SQLite busy timeoutを設けます。slow-drip応答に対する厳密なwall-clock上限は保証しません。

## オフラインテスト

テストには読み取り専用監査の正常系、外部キー違反、outbox再送メタデータ異常、旧DB互換性、DB未作成時の動作も含みます。

ネットワーク接続なしで標準ライブラリの`unittest`を実行できます。テストではHTTP openerとCredential Manager APIをmockし、実際のGitHub接続やWindows資格情報へのアクセスはしません。`cryptography`は実行時依存です。テストは合成した一時RSA鍵で本番JWT生成関数を呼び、公開鍵で`header.payload`署名を検証します。また非RSA鍵と不正な鍵が拒否されることを確認します。

```powershell
py -3.11 -m unittest discover -s .\autopilot-monitor\tests -v
```

テスト対象にはJWT claimsと実RSA署名、固定Repository IDと不一致時の通信停止、送信先許可リスト、InstallationとToken応答のrepository/permission/expiry検証、1時間＋5分を超える期限の拒否、Credential Blob上限、資格情報失敗時の通信停止、Token更新失敗、401一度だけの再試行、403即時停止、秘密情報を含むエラーのredaction、旧0.1/0.2のrun解析・SQLite・lock挙動、ヘルス履歴の初回baseline・差分・継続・解消・重大度変更・DB破損/パス衝突時のfail-closed挙動、Task Inboxの検証・重複排除・承認/却下/取消の状態遷移・追記専用イベント・DB保護・CLI入力境界を含みます。 ソースコード上のtest methodは合計125件です（実行結果は各環境で確認してください）。

## 未実装

- Kaggle接続や学習操作（Adapterの`not_configured`表示だけ）
- Museの実送信・Task Inbox受信（Museの正式受信契約と認証が未確定。投入元はmanualのみ）
- Task Inboxの承認済みタスク実行エンジン（承認記録だけで実行はしない）
- Actions run一覧の100件を超えるページ取得
- runの再実行、キャンセル、Artifacts/Checkpoints操作



## 承認済みローカルタスクの実行（1.3）

1.3では、1.2のTask Inboxとは別の実行台帳を設け、承認済みタスクを固定allowlistから一度だけ実行できます。**承認しただけでは実行されません。** 実行には、利用者が別途 --task-execute を明示して起動する必要があります。

### 1.3で実行できるタスク

- local_health_report：統合ヘルスレポート（ローカル読み取り専用）
- local_database_audit：ローカルSQLite監査（読み取り専用）
- local_monitor_diagnosis：ローカル異常診断（読み取り専用）

GitHubへの通信を伴う github_failure_forensics、履歴DBへ追記する local_health_history_report、テストコードを実行する fixed_autopilot_test_suite は1.3の実行対象外です。承認済みでも実行対象外のactionは拒否されます。任意のshell/PowerShell/Python、URL、ファイルパスを実行パラメーターとして受け付けません。

### 実行方法

~~~powershell
$taskId = "<承認済みのTASK_ID>"
py -3.11 .\autopilot-monitor\autopilot_monitor.py --task-execute $taskId
py -3.11 .\autopilot-monitor\autopilot_monitor.py --task-execution-status-json $taskId
py -3.11 .\autopilot-monitor\autopilot_monitor.py --task-execution-events-json $taskId
~~~

Task Inboxの状態が approved でなければ実行しません。1つのtask_idに対して実行claimを一度だけ作成し、成功・失敗・停止・タイムアウト・取消のいずれで終了しても自動再実行しません。Task Inboxは承認台帳として保持し、実行状態・結果・イベントは別の task-execution.sqlite3 に保存します。

### 実行分離と安全制御

- 固定引数だけを渡す専用Python workerプロセスを起動し、shellを使用しません。
- worker起動時には一度限りのランダムcapabilityを標準入力で渡し、SQLiteにはそのSHA-256だけを保存します。workerはcapabilityを一度だけ消費できます。
- workerの環境変数はPythonとローカル保存先に必要なOS変数に限定し、GitHub Tokenなどの認証用環境変数を引き継ぎません。
- STOPマーカーを実行前とworker起動中に再確認します。停止が検知された場合はworkerを終了します。
- Task Inbox側の取消もworker起動中に監視し、取消を検知したらworkerを終了します。
- 実行時間上限は30秒です。超過時はworkerプロセスを終了し、timed_outとして記録します。
- 実行履歴は別DBへ追記し、eventのUPDATE/DELETEと実行レコードのDELETEをSQLite triggerで拒否します。
- 不明・破損・スキーマ不整合の実行DBは自動修復・上書きせずfail-closedで停止します。
- 実行結果は24 KiB、worker応答は32 KiBまでに制限します。ローカル絶対パス、認証情報、生ログはworker結果に含めません。

### 保護と制約

既定の実行台帳は %LOCALAPPDATA%\OriginAutoPilot\task-execution.sqlite3 です。monitor DB、health-history DB、task-inbox DB、STOPマーカーと同じパスを指定・解決する構成は拒否します。task-inbox DBは読み取り専用で参照し、承認状態や既存の監査イベントを変更しません。

workerが予期せず強制終了した場合、台帳に running が残る可能性があります。この状態は安全のため自動再実行しません。実行台帳の内容を確認し、原因を調べてから別途手動で対処してください。1.3では自動回復・再試行・GitHub操作・Muse/Codex受信・学習・checkpoint操作・デプロイは行いません。
