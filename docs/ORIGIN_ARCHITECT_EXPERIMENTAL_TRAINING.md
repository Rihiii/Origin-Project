# ORIGIN Architect 実験用チェックポイント作成

この手順は、既存のテンプレート拡張済み日本語会話コーパスから、**実験専用のPyTorchチェックポイント候補**を作成するものです。製品用モデルを作成・承認する工程ではありません。

## データの状態

`data/dialogues/architect_foundation_ja.jsonl` は96件の基礎知識から1,152件の会話例を生成したデータです。各レコードの状態は `synthetic_draft_requires_human_review` で、独立した専門家が作成・確認した会話ではありません。したがって、このワークフローでは明示的に実験用データとしてのみ扱います。

- 人間レビュー済みとは記録しません。
- 自動レビューで正解・安全性を証明したとは扱いません。
- チェックポイントを本番APIへ自動配置しません。
- 学習・評価の成功をArchitectの能力完成とは扱いません。

## ローカル実行

PyTorch CPU版を導入し、コーパスの宣言情報と形式を監査します。

```powershell
python -m pip install -r requirements-torch.txt
python -m examples.audit_architect_experimental_corpus --input data/dialogues/architect_foundation_ja.jsonl --output reports/architect-experimental-corpus-audit.json
```

metadata.topic_idがあるデータはテーマ単位でtrain / validation / testを固定分割し、同じテーマのテンプレート違いが別splitへ漏れないようにします。topic_idがない一般データは完全一致する会話を同じグループにまとめます。Tokenizerはtrainだけで作成します。

```powershell
python -m examples.prepare_origin_dialogues data/dialogues/architect_foundation_ja.jsonl --output-dir data/architect_experimental/splits --seed 42
```

実験候補をCPUで学習します。

```powershell
python -m examples.train_origin_torch_sft --split-dir data/architect_experimental/splits --checkpoint checkpoints/origin-architect-experimental.pt --report reports/architect-experimental-training.json --vocab-size 1024 --context-size 128 --model-dimension 96 --heads 4 --layers 3 --epochs 6 --max-train-samples 16384 --max-validation-samples 4096 --max-test-samples 4096 --batch-size 16 --learning-rate 0.0003 --device cpu --precision fp32
```

Validation Lossの品質ゲートが更新を採用しなかった場合、保存されるのは初期ベースラインです。その場合は学習済み候補として扱わず、ワークフローも成果物を公開しません。

## 学習サンプル数の拡張

前回の学習は train 4,096 / validation 1,024 / test 1,024 の上限でしたが、生成例は文字反復の検出を通過しても、日本語として意味の通らない箇所が多く残りました。反復検出の合格を会話品質と誤認しないようにしつつ、学習対象トークンの観測範囲が小さすぎる可能性を検証するため、次回は train 16,384 / validation 4,096 / test 4,096 へ拡張します。

この変更はデータの総量や品質を改善するものではなく、既存の合成データから学習に使うトークン窓を増やす実験です。CPU実行時間が増加する可能性があります。Validation Lossの改善だけで自然な日本語や知識の正確性を証明しません。

## 生成診断

Test splitから最大16件を選び、同じ質問に対するgreedy decodingとsamplingの両方を記録します。

```powershell
python -m examples.evaluate_origin_torch_dialogues --checkpoint checkpoints/origin-architect-experimental.pt --split data/architect_experimental/splits/test.jsonl --output reports/architect-experimental-generation.json --max-prompts 16 --max-new-tokens 64 --device cpu
```

- Greedy: temperature 0、top-k 1。再現可能な基準出力です。
- Sampling: temperature 0.7、top-k 40。確率的な出力との比較用です。

Samplingで文字列の多様性が増えても、回答品質が向上したことにはなりません。この診断は生成テキストを保存するだけで、意味的正しさを自動判定しません。最終的なコード能力の測定には、別系統の信頼できる課題・テストセットが必要です。

## GitHub Actions

`.github/workflows/architect-experimental-checkpoint.yml` は専用ブランチへの変更、または手動実行で同じ処理を行い、チェックポイントとレポートを14日間のArtifactとして保存します。デプロイや本番モデル登録は行いません。

## 成果物の分類

成功時のArtifact名は `ORIGIN-Architect-Experimental-Candidate` です。チェックポイントにはSHA-256を付け、学習レポート・コーパス監査・生成診断と一緒に保管します。

本番採用には、データの品質・権利・内容を別途確認し、独立した課題セットで改善と回帰を測定する必要があります。Validation Lossだけで採用しません。

## 学習サンプルの改行形式

`src/origin/dialogue_data.py` は、system/user発話本文の末尾に実際の改行文字（LF）を付けてトークン化します。バックスラッシュと n の2文字を学習入力に混入させてはいけません。プロンプト生成の `format_dialogue_prompt` と同じ役割プレフィックス・改行形式を使います。

この形式を変更した場合は `DialogueFormattingRegressionTests` を実行し、学習時と推論時の入力差を検出します。

## デコード方式の比較

生成診断は同じheld-out質問に対し、greedy decodingとsamplingを両方実行します。出力は別々に保存し、文字の反復傾向を個別に測定します。どちらかが多様でも、意味的な正しさや日本語の自然さを保証しません。CIは両方の崩壊状態を確認します。


## テーマ単位のデータ分割とリーク防止

Architectの基礎コーパスは、同じtopic_idに対して質問文のテンプレート違いを複数作っています。会話本文の完全一致だけで分割すると、同じ知識項目の言い換えがtrainとvalidation/testにまたがり、評価値が過大になる可能性があります。

`src/origin/prepared_dialogues.py` はmetadata.topic_idをグループキーとして分割し、topic_idがない一般データでは会話fingerprintにフォールバックします。分割レポートにはsplitごとのグループ数とtopicグループ数を記録します。これはテーマリークを減らす措置であり、同一テーマ内の重複表現や意味的な類似性をすべて検出するものではありません。


## 参照回答との文字列類似度診断

生成結果とTest splitの参照回答をUnicode文字単位で比較する `difflib.SequenceMatcher.ratio` を追加しています。これは表層文字列の一致傾向を確認する診断であり、意味の同一性・事実性・有用性・安全性・自然な日本語を判定しません。低い値は参照回答と文字列が異なることを示しますが、回答が誤りであることを単独で証明するものでもありません。`candidate_not_obviously_collapsed` は単純な反復崩壊が見られないという意味だけで、利用可能・品質承認済みという意味ではありません。


## 次回の正則化比較実験

第23回（Run #22）では学習損失が低下する一方、最良Validation損失は4 epoch目以降に悪化し、生成文も意味を成していませんでした。次の実験では変更要因を一つに限定し、TransformerのDropoutを `0.0` から `0.1` に変更します。語彙数、データ分割、学習サンプル上限、層数、学習率などは固定します。Validation/Test損失と生成サンプルを比較し、改善がなければDropoutだけで解決すると判断せず、データ構成と学習目標を見直します。
