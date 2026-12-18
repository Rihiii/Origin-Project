# ORIGIN 反復学習環境（Kaggle GPU）

## 目的

ORIGINの12層日本語モデルを、Kaggleの無料GPUで複数セッションに分けて改善します。学習前の基準checkpointを保全し、日本語の基礎事前学習と会話SFTを別段階に分けます。品質が悪化したcheckpointは次段階や本番へ自動昇格しません。

## 実行ファイル

- `notebooks/origin_12l_japanese_pretrain_kaggle_rebuilt.ipynb`：第1段階・日本語文書のpacked事前学習（修正版・推奨）
- `notebooks/origin_12l_iterative_kaggle.ipynb`：第2段階・日本語会話SFTと品質評価
- `examples/prepare_origin_torch_pretraining_corpus.py`：日本語コーパス取得・監査
- `examples/prepare_origin_pretraining_dialogues.py`：コーパスのtrain/validation/test分割を保ったままpacked学習形式に変換
- `examples/train_origin_torch_sft_packed.py`：全assistant本文を対象にしたpacked学習
- `examples/evaluate_companion_ja.py`：固定10問の生成評価（文字反復とフレーズ反復を含む）
- `examples/evaluate_long_conversation_ja.py`：会話前半の情報を長い文脈の後に再現できるか評価
- `examples/check_companion_release_gate.py`：品質ゲート

## 第1段階：日本語の基礎事前学習

1. Kaggleへ `origin_12l_japanese_pretrain_kaggle.ipynb` をインポートします。
2. Notebook SettingsでAcceleratorをGPU、InternetをOnにします。
3. 初回は `SESSION_MODE = 'fresh'` のまま実行します。2回目以降は `SESSION_MODE = 'resume'` に変更します。
4. Notebookを上から実行します。学習前12層checkpointのSHA-256を検証し、同じtokenizerを保持します。
5. 最大2,500文書（最低1,500文書）の日本語Wikipediaサブコーパスを取得し、出典・ライセンス・revisionをmanifestに記録します。
6. train/validation/testの分割を保ち、各文書本文の全assistant tokenをtargetにしたpacked学習を行います。旧来の64トークンごとに1 targetを作る疎なサンプリング方式はこの段階では使いません。
7. 学習直後に `examples.package_origin_kaggle_artifacts` を実行し、checkpoint・corpus・dialogues・SHA-256 manifestを `ORIGIN_OUTPUT.zip` にまとめます。Kaggleの一時FileLink URLは使いません。ZIP作成後、`Save Version` → `Quick Save` を選び、`Advanced Settings` でQuick Save時のOutputファイル保存を有効にして保存します。保存後、Notebookの `Output` タブから `ORIGIN_OUTPUT.zip` をダウンロードしてください。

継続セッションでは、前回のOutputまたは保存したZIPを展開したデータセットをInputに追加し、`SESSION_MODE = 'resume'` に変更します。NotebookはInput内の `ORIGIN_OUTPUT.zip` を安全に展開し、checkpointと `pretraining_manifest.json` を自動検出します。複数候補がある場合だけ、2つのパスを明示してください。見つからないときは誤ってbaseから再開しないよう、学習を停止します。必ず同じコーパスを使い、検証対象を途中で入れ替えないでください。

学習は `japanese_document_pretraining_packed` という独立したstageとして記録されます。epoch終了時にlatest checkpointを保存し、検証lossが改善した場合だけbest checkpointを更新します。

## 第2段階：日本語会話SFT

1. 第1段階の `ORIGIN_OUTPUT.zip` または保存済みOutputを、会話SFT NotebookのInputに追加します。ZIPはNotebookが自動で展開します。事前学習checkpointが検出されない場合、SFT Notebookはベースモデルへ黙ってフォールバックせず停止します。
2. `PREVIOUS_BEST_CHECKPOINT` は通常 `None` のままで自動検出できます。複数候補がある場合、または2回目以降のSFTで別モデルを選ぶ場合だけパスを明示します。自動検出は前回SFT checkpointを優先し、初回だけ文書事前学習checkpointを使用します。
3. 会話SFT Notebookを実行します。文書事前学習stageと会話SFT stageは別stageなので、会話SFTではoptimizer stateを引き継がず、新しい学習段階として開始します。
4. 同じ10問でrun #19と候補を比較し、長い会話の情報保持も評価します。

会話SFT Notebookのcheckpointパス例：

```text
/kaggle/input/<保存したdataset>/origin-pretraining-v2/artifacts/origin-japanese-pretrain-12l.pt
```

実際のフォルダー名は、KaggleのInput画面に表示される名前に合わせてください。

## 成果物の保存と復元

- `examples/package_origin_kaggle_artifacts.py` がファイル一覧、サイズ、SHA-256を含むmanifestを作成し、ZIPを検証してから確定します。
- 第1段階は `ORIGIN_OUTPUT.zip`、第2段階は `ORIGIN_SFT_OUTPUT.zip` を生成します。`Save Version` → `Quick Save` でOutputファイル保存を有効にし、保存後にNotebookの `Output` タブからダウンロードしてください。
- ZIPにはbest checkpointとlatest checkpointの両方を含めます。次回はbestを引き継ぎ、latestは障害復旧用に保管します。
- 学習直後にパッケージ用セルを置いているため、後続のbenchmarkやrelease gateが失敗しても、そのセルを単独で再実行できます。
- KaggleのSave Version/Quick Saveは補助コピーとして使い、PCにダウンロードしたZIPも保管してください。

## 品質管理

- 文字単位の連続反復に加え、句読点を挟んだフレーズ反復も測定します。
- 空出力、役割マーカー漏れ、run #19との同一プロンプト比較、長会話の前半情報再現を確認します。
- 文字多様性やvalidation lossだけで自然な日本語を保証することはできません。固定テストへの実際の回答を人間が確認します。
- release gateに合格しても、本番反映前に人間の確認が必要です。
- 学習前base、文書事前学習best/latest、会話SFT candidateを別々に保存し、品質の悪いcheckpointで元モデルを上書きしないでください。

## データ・ライセンス

第1段階では `Podtech/llm-jp-corpus-v4-ja_wiki` の日本語Wikipediaサブコーパスを使用します。表示ライセンスはCC BY-SA 3.0です。実際に取得した不変revision、記事ID、出典URL、split別ハッシュをmanifestに保存します。checkpointや派生物を再配布する前に、帰属表示とShareAlike条件を確認してください。

Wikipedia文書は百科事典文体であり、自然な会話データではありません。会話能力は第2段階の会話SFTで別に学習します。

## 無料利用

Kaggle無料GPUを優先します。有料GPUや有料プランへの自動切り替えは行いません。GPU枠、空き状況、セッション上限はKaggleのアカウント条件に従います。Notebookのセッションが終わる前にZIPをPCへダウンロードしてください。Quick SaveではAdvanced SettingsのOutputファイル保存を有効にします。

## 制限と注意

繰り返し学習すれば必ず自然な会話が完成するわけではありません。小規模な12層モデルは能力に限界があります。過学習、反復生成、知識の偏りが起きる場合は学習回数だけでなく、データ品質、モデル容量、tokenizer、学習率、context長を見直します。


## 学習stageの切り替え

`train_origin_torch_sft_packed.py` は、同じ `training_stage` のときだけoptimizer state、epoch、履歴、best validation lossを引き継ぎます。`japanese_document_pretraining_packed` から `assistant_only_sft_packed` に切り替える場合はoptimizerとvalidation基準をリセットし、会話SFTのvalidation splitで基準値を測り直します。異なるstageやデータセット間のvalidation lossを比較しません。
