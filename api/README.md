# ORIGIN API（アプリケーション・プログラミング・インターフェース）

このサービスは、ORIGINが独自に開発したチェックポイントを、認証付きHTTP APIとして公開します。OpenAIなどの外部ホスト型モデル提供元は呼び出しません。

## 必要な環境

- Python 3.11以上
- 既存の `origin-transformer-checkpoint` JSON形式で保存された学習済みORIGINチェックポイント（Byte BPE形式にも対応）

依存パッケージをインストールします。

```powershell
python -m pip install -r requirements-api.txt
```

## 設定と起動（Windows PowerShell）

```powershell
$env:ORIGIN_CHECKPOINT_PATH = "checkpoints/origin.json"
$env:ORIGIN_API_KEYS_DB = "data/origin_api_keys.sqlite3"
$env:ORIGIN_ADMIN_KEY = "replace-with-a-long-random-admin-secret"
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

ORIGINの学習ワークフローで生成した実際のチェックポイントのパスを指定してください。APIはモデルを読み込まずに起動します。設定したチェックポイントが存在し、読み込み可能になるまでは、チャット要求にHTTP 503を返します。

## PyTorch SFTバックエンドの選択

`examples.train_origin_torch_sft` でByteBPE対話モデルを学習した後、その `.pt` チェックポイントをAPIに指定します。

```powershell
$env:ORIGIN_CHECKPOINT_PATH = "checkpoints/origin-torch-sft.pt"
$env:ORIGIN_BACKEND = "auto"
$env:ORIGIN_TORCH_DEVICE = "auto"
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

`ORIGIN_BACKEND=auto`（既定値）の場合、拡張子が `.pt` または `.pth` のファイルにはPyTorchバックエンドを、それ以外のチェックポイントには従来のネイティブORIGINバックエンドを選択します。拡張子に関係なくPyTorchを明示するには `ORIGIN_BACKEND=pytorch`、従来のバックエンドを強制するには `ORIGIN_BACKEND=native` を設定します。`ORIGIN_TORCH_DEVICE` には `auto`、`cpu`、`cuda`、`cuda:0` のようなデバイスを指定できます。任意依存パッケージの `torch` は、APIと同じPython環境にインストールしてください。

APIは最初のチャット要求時に選択したモデルを遅延読み込みし、モデルごとのロックで推論を直列化します。PyTorchチェックポイントには、ORIGINが作成した信頼できるローカルファイルだけを指定してください。PyTorchチェックポイントの読み込みでは逆シリアル化コードが実行される可能性があるため、信頼できないアップロードファイルを指定してはいけません。PyTorchが未インストールの場合やチェックポイントが不正な場合、別モデルへ黙って切り替えずHTTP 503を返します。

デプロイ時は、ホストが要求するプライベート／コンテナ用インターフェースにバインドし、信頼できるリバースプロキシまたはプラットフォームの入口でHTTPSを終端してください。環境変数の秘密情報を非公開に保ち、管理者キーをiOSアプリへ含めないでください。

## 管理ダッシュボード

API起動後に `http://127.0.0.1:8000/admin` を開きます。非公開コンソールで `ORIGIN_ADMIN_KEY` を入力すると、キーの一覧表示・発行、要求数の確認、キーの失効を行えます。管理者秘密鍵は現在のページセッション内だけに保持され、クライアントの生キーは一度だけ表示されます。信頼できないネットワーク上にこのコンソールを公開しないでください。一般公開する前にHTTPSと、より強固な管理者本人確認を追加してください。

## 自分のテキストからORIGINを学習する

`data/corpus/` に、UTF-8形式で16文字以上の異なる文書を3つ以上（拡張子 `.txt` または `.md`）配置し、次を実行します。

```powershell
python -m examples.train_origin --corpus-dir data/corpus --epochs 5 --checkpoint checkpoints/origin.json
```

学習プログラムは学習用文書だけからバイトレベルBPE語彙を構築し、検証用文書と学習に使わないテスト文書を分離して、ネイティブTransformerを学習します。チェックポイントを保存した後、再読み込みして形式を検証します。既定の小さな設定はCPUでの実験用であり、本番規模のモデル品質を想定したものではありません。モデル規模や学習データを増やす前に、利用可能なハードウェアと学習時間を確認してください。

## APIキーの作成

`ORIGIN_ADMIN_KEY` が設定されていない場合、管理者用エンドポイントは無効です。クライアントキーを作成します。

```powershell
$headers = @{ "X-ORIGIN-Admin-Key" = $env:ORIGIN_ADMIN_KEY }
$body = @{ name = "ORIGIN iOS" } | ConvertTo-Json
$key = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/admin/v1/api-keys -Headers $headers -ContentType "application/json" -Body $body
$key.api_key
```

クライアントの生キーは一度だけ返されます。SQLiteにはSHA-256ハッシュだけが保存されます。返されたキーを安全に保管し、GitHubへコミットしたり、アプリのバイナリへ共有の本番キーを埋め込んだりしないでください。

## チャットAPI

このエンドポイントは、モデル名を `origin` とする一般的なOpenAI Chat Completions形式のリクエスト／レスポンスに準拠します。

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

### エンドポイント一覧

- `GET /health` — サービスの公開ヘルス状態とチェックポイント設定状態を返します。
- `GET /admin` — APIキー管理用の非公開ブラウザーコンソールです（操作には管理者秘密鍵が必要です）。
- `GET /v1/models` — チェックポイントが設定されている推論モデル（設定済みの場合は `origin-architect` / `origin-oracle`）の認証付き一覧を返します。
- `GET /v1/model-profiles` — Architect、Oracleなどの専門モデルのロードマップを認証付きで返します。これは説明用メタデータにすぎず、未学習の専門モデルを選択可能にしたり、チェックポイントの存在を保証したりするものではありません。
- `GET /v1/usage` — 呼び出し元キーの要求数と最終要求時刻を返します。
- `POST /v1/chat/completions` — APIキーごとのレート制限対象です。`ORIGIN_RATE_LIMIT_PER_MINUTE` で上限を設定できます（既定値60）。拒否された要求にはHTTP 429と `Retry-After` ヘッダーを返します。カウンターは次のUTC分境界でリセットされます。認証付きテキスト生成を行います。
- `POST /admin/v1/api-keys` — 管理者専用のAPIキー作成（生キーは一度だけ表示）。
- `GET /admin/v1/api-keys` — 管理者専用のキー一覧と要求数。
- `POST /admin/v1/api-keys/revoke` — キーの接頭辞を指定して管理者専用の失効処理を行います。

## API会話履歴と明示的なMemoryの永続化

ネイティブTransformerバックエンドは、APIキーごとにサーバー側の会話履歴とMemoryを分離して保持します。データは `ORIGIN_API_USER_DATA_DIR`（既定値 `data/api_users`）以下に保存されます。各クライアントのディレクトリ名にはAPIキーのSHA-256ダイジェストを使用し、生キーをパスとして使用しません。

```powershell
$env:ORIGIN_API_USER_DATA_DIR = "data/api_users"
```

APIには認証付きMemory管理エンドポイントがあります。

- `GET /v1/memories` — 呼び出し元キーに保存されたMemoryを一覧表示します。
- `POST /v1/memories` — Memoryを明示的に保存します。JSON本文は `content` と、任意の `category`、`tags`、`importance` を受け付けます。
- `DELETE /v1/memories/{memory_id}` — 呼び出し元キーのMemoryを1件削除します。

チャットからMemoryが自動抽出されることはありません。認証済みのMemory作成要求を明示的に送った場合にだけ保存されます。会話履歴とMemoryはAPIキーごとに分離されます。このデータディレクトリを安全にバックアップし、APIサービスアカウント以外からのファイルアクセスを制限してください。

最初の永続会話機能が適用されるのは、ネイティブの `ORIGINEngine` バックエンドです。PyTorch SFTエンジンは各要求で渡されたメッセージを引き続き使用し、サーバー側の会話履歴を永続化したり、API Memoryを取得したりする機能はまだありません。また、APIはプログラミング要求を信頼済みテスト付きArchitect推論パイプラインへ自動転送しません。そのためには、ホスト側が提供するタスクプロバイダーと言語別テストハーネスが必要です。

## 現在の制限事項

- これはAPIの最初の基盤であり、一般公開向けの本番リリースではありません。
- APIは同期処理で、モデルロックを使って推論を直列化します。1プロセスにつき1つのモデルインスタンスを読み込みます。
- APIキーの作成・一覧表示・失効に対応しています。要求数はキーごとに記録されますが、トークン単位の正確な課金、日次／月次クォータ、複数ホストにまたがる分散レート制限、ユーザーアカウントは未実装です。現在の分単位の固定要求上限は共有SQLiteデータベースで調整され、単一ホスト向けです。マルチリージョン構成には適していません。チャット応答のストリーミングにはServer-Sent Events（SSE）を使用します。
- ネイティブバックエンドの会話履歴はAPIキーごとに永続化されます。PyTorch SFTバックエンドは、引き続き要求で渡された履歴に依存します。
- APIには学習済みORIGINチェックポイントが必要です。未学習モデルでは有用な会話を生成できません。
- 外部公開前にHTTPS、デプロイ用秘密情報、監視、バックアップ、不正利用対策を追加してください。

## 検証済みArchitect API（ホストが信頼するタスク）

ネイティブTransformer APIは、ホスト管理のタスクカタログを使って、推論ベースのArchitectを実行できます。カタログは `ORIGIN_ARCHITECT_TASKS_PATH`（既定値 `data/architect_tasks.jsonl`）で指定するUTF-8 JSONLファイルです。各行には、`src.origin.code_tasks.validate_code_tasks` ですでに検証される次のスキーマに従った完全なタスクレコードを1件記述します：`id`、`language`、`category`、`difficulty`、`task_type`、`prompt`、`starter_code`、ホスト所有の `tests`。

このカタログをAPIクライアントから受け取ったり、非公開テストや秘密情報をコミットしたりしないでください。APIが一覧表示するのはタスクのメタデータだけであり、テストハーネスのソースは返しません。タスクレコードの構造例：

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

### 認証が必要なエンドポイント

- `GET /v1/architect/tasks` — テストを含めず、利用可能な信頼済みタスクのメタデータを一覧表示します。
- `POST /v1/architect/solve` — カタログ内のタスクについて、推論ベースのArchitectを実行します。要求フィールドは `task_id`、任意の `message`、`max_attempts`（1～4）、`candidate_count`（1～4）です。任意のメッセージはユーザーの文脈を追加できますが、ホスト所有のテストハーネスを置き換えることはできません。

このエンドポイントは、既存の推論プランナー、複数候補の生成、敵対的レビュー、信頼済み評価器、検証済み修正知識、APIキーごとの検証済みMemoryを使用します。キーごとの修正知識ファイルは、そのキーの実行時データと同じ場所に保存されます。Docker評価器はAPIホスト上で利用可能でなければなりません。利用できない場合は、検証済みと偽らず `sandbox_unavailable` を返します。現在このエンドポイントに接続されているのはネイティブTransformerバックエンドだけです。PyTorch SFTからArchitectへの振り分けは未対応で、HTTP 501を返します。

既定ではカタログの上限は1,000タスク、32 MiBです。カタログファイルとDockerイメージはホストが管理する信頼済み入力として扱ってください。このAPIは、任意のユーザー提供テストを権威あるものにしたり、提供されたテストハーネスの範囲外まで正しさを証明したりするものではありません。

### 自由形式のArchitect依頼受付

計画エンドポイントは、既存のベンチマークタスクを必要とせず、任意のユーザー説明を受け付けます。ここで生成するのは構造化された開発計画だけです。モデル出力はスキーマ検証され、提案されるパスは相対パスでなければならず、パストラバーサル要素やGitメタデータを対象にしてはいけません。計画プロンプト内では、ユーザー要求文を信頼できない入力として扱います。

この段階では、モデルが作成したテスト計画を信頼済みテストとは扱いません。次の実装段階ではコード候補を作成し、その後、独立したホスト管理の受け入れテスト、または明示的な人間によるレビューを得てから、結果を「検証済み」と表示する必要があります。このエンドポイントはリポジトリ内のファイルを書き換えません。

## 共有知識の検索

ネイティブTransformerエンジンは、既定で `knowledge/base_ja.jsonl` から共有・読み取り専用の知識パックを読み込みます。別のJSONLパックを使う場合は `ORIGIN_KNOWLEDGE_PATH` を設定してください。検索された知識はネイティブチャットのプロンプトへ参考文脈として追加されます（1要求あたり最大3件の語句一致）。知識はすべてのAPIキー間で共有されますが、個人の会話履歴と明示的なMemoryはキーごとに分離されます。

初期パックには、日本語の会話ガイダンス、プログラミング基礎、Python／Java／C#／C++のメモ、独自作成の小さなコード例が含まれます。レコードはバージョン管理され、`CC0-1.0` として示されています。これは初期スターターセットであり、百科事典のように網羅されたものでも、各言語やフレームワークの最新公式ドキュメントの代替でもありません。

現在の知識検索は、決定的な語句照合（英語トークンと日本語文字bigram）を使用します。GPUは不要で、モデル重みも更新せず、意味ベクトル検索でもありません。検索されたレコードは参考文脈であり、モデルがその内容を学習した、または正しく理解した証拠ではありません。PyTorch SFT API経路は、まだこの知識検索機能に接続されていません。
