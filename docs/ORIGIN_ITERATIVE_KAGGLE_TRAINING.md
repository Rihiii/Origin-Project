# ORIGIN 反復学習環境（Kaggle GPU）

## 目的

ORIGINの12層日本語会話モデルを、無料枠のクラウドGPUで複数セッションに分けて継続学習するための手順です。Windows PCのCPU学習に依存せず、各回のcheckpointを次回へ引き継ぎます。

## 実行ファイル

- `notebooks/origin_12l_iterative_kaggle.ipynb`：Kaggle用ノートブック
- 学習本体：`examples/train_origin_torch_sft_packed.py`
- 日本語評価：`examples/evaluate_companion_ja.py`
- 長い会話の前半情報を保持できるかの評価：`examples/evaluate_long_conversation_ja.py`
- 比較：`examples/compare_companion_benchmarks.py`
- 品質ゲート：`examples/check_companion_release_gate.py`

## 初回の手順

1. GitHubの `feature/origin-kaggle-iterative-training` ブランチからノートブックを取得します。
2. Kaggle Notebooksへインポートします。
3. Notebook SettingsでAcceleratorをGPUに設定し、Internetを有効にします。
4. 上から順番に実行します。
5. 学習後、Kaggleの「Save Version」で出力を保存します。

GPUが認識されない場合は学習を開始しません。KaggleのGPU利用枠や空き状況はアカウント・時期により変わります。

## 2回目以降の継続

1. 前回のKaggle Notebook出力をKaggle Datasetとして保存します。
2. 次回NotebookのInputにそのDatasetを追加します。
3. 設定セルの `PREVIOUS_BEST_CHECKPOINT` に、前回の `origin-companion-12l.pt` のパスを設定します。
4. そのセッションの学習を実行します。

各回は最良checkpointを起点に再開し、検証lossが改善した場合だけ最良checkpointを更新します。epoch終了ごとに最新checkpointも保存します。セッションが終了しても、保存済み出力を次回に渡せます。Kaggleの一時領域はセッション間で保持されないため、必ず「Save Version」で成果物を保存してください。

## 学習・品質管理

- 1セッションあたり既定2 epoch。必要に応じてGPUメモリに合わせてbatch sizeを4などに下げます。
- データセットは毎回同じrevisionを使い、データ監査に失敗したら学習を停止します。
- run #19と同一プロンプトでベンチマークします。
- 複数ターンの会話後に、会話の前半で伝えた情報を答えられるかも評価します。
- 文字反復、空出力、役割マーカー漏れなどの品質ゲートを実行します。
- 品質ゲートに失敗したcheckpointは本番へ昇格しません。
- 数値指標だけでは自然な日本語や長文会話能力を保証できないため、会話評価も必要です。

## 無料利用について

この構成はKaggleの無料GPU枠を優先します。無料GPUの利用可否・時間・クォータはKaggle側の提供条件に依存します。課金プランや有料GPUへ自動で切り替える処理はありません。

## 注意

繰り返し学習すれば必ず自然会話が完成するわけではありません。過学習や文章の反復が起きる場合があるため、毎回の検証loss・固定ベンチマーク・長い会話テストを確認します。品質が改善しない場合は、学習回数を増やすだけでなく、データ品質・学習率・コンテキスト長・モデル容量を見直します。
