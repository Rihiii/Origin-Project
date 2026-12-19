# ORIGIN AutoPilot Monitor 0.3.1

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

起動1回で処理して終了します。常駐、ポーリング、タスクスケジューラへの登録はありません。Client IDまたはRepository IDが未設定なら`not_configured`または`invalid_app_config`で通信前に終了します。Repository IDは環境変数でも`1489789064`との完全一致を必須とし、別ID、先頭ゼロ付きID、不正形式は拒否します。環境変数tokenや`gh` CLIにはフォールバックしません。

JWTは`RS256`で署名し、`iss`にはClient ID、`iat`には現在時刻の60秒前、`exp`には現在時刻の9分後を設定します。期限は`iat`から10分です。固定した`Rihiii/Origin-Project`のInstallation endpointからInstallation IDを取得し、所有者、選択済みrepository設定、Actions権限を確認します。Installation Token発行時は`repository_ids`を固定ID`1489789064`ひとつにし、`permissions`を`{"actions":"read"}`に限定します。応答のRepository IDと`full_name`が固定対象に一致すること、権限、期限を検証します。`expires_at`はUTC timezone-aware形式を要求し、検証時刻から5分以内に失効するTokenと、発行リクエスト開始時刻から1時間＋5分の許容時刻誤差を超える期限を拒否します。対象外repository、追加・書き込み権限、期限切れのTokenも拒否します。Tokenの長さや既知のprefixは仮定しません。

Tokenはメモリ内で管理し、期限まで5分を切る前に再発行します。Actions readが401を返した場合に限り、Tokenを一度だけ再発行して読み取りを再試行します。403、権限不一致、その他の認証失敗は即時停止します。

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

SQLiteにはrun ID、workflow名、run番号、status、conclusion、GitHub上のrun URL、更新時刻と状態履歴を保存します。認証情報やAPI応答本文は保存しません。DBとlockのACLは`%LOCALAPPDATA%`から継承します。60秒のmonotonic deadline、HTTP timeout、SQLite busy timeoutを設けます。slow-drip応答に対する厳密なwall-clock上限は保証しません。

## オフラインテスト

ネットワーク接続なしで標準ライブラリの`unittest`を実行できます。テストではHTTP openerとCredential Manager APIをmockし、実際のGitHub接続やWindows資格情報へのアクセスはしません。`cryptography`は実行時依存です。テストは合成した一時RSA鍵で本番JWT生成関数を呼び、公開鍵で`header.payload`署名を検証します。また非RSA鍵と不正な鍵が拒否されることを確認します。

```powershell
py -3.11 -m unittest discover -s .\autopilot-monitor\tests -v
```

テスト対象にはJWT claimsと実RSA署名、固定Repository IDと不一致時の通信停止、送信先許可リスト、InstallationとToken応答のrepository/permission/expiry検証、1時間＋5分を超える期限の拒否、Credential Blob上限、資格情報失敗時の通信停止、Token更新失敗、401一度だけの再試行、403即時停止、秘密情報を含むエラーのredaction、旧0.1/0.2のrun解析・SQLite・lock挙動を含みます。

## 未実装

- Kaggle接続や学習操作（Adapterの`not_configured`表示だけ）
- 常駐監視、スケジューラ、通知
- Actions run一覧の100件を超えるページ取得
- runの再実行、キャンセル、Artifacts/Checkpoints操作
