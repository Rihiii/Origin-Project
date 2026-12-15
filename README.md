# Project ORIGIN

独立したAIを、基礎から自分たちで作るプロジェクトです。

## Architect 1.1 完成状況（2026年12月15日）

| 検証領域 | 完成度 | 達成項目 |
|---|---:|---:|
| 学習・データ処理パイプライン | **100%** | 10 / 10 |
| ニューラルネットワーク・Transformer基盤 | **100%** | 10 / 10 |
| 証明器 V1 | **100%** | 10 / 10 |

**Architect 1.1 は、定義済み完成基準に対する実装・回帰テスト・統合後CIの確認を完了しました。**

この完成度は [Architect 1.1 完成基準](docs/ARCHITECT_1_1_COMPLETION_CRITERIA.md) に定義した範囲に対するものです。大規模GPU学習、商用LLM相当の品質、あらゆる自然言語推論や数学問題の解決を意味するものではありません。

最新のmain CI（Run [#49365666044](https://github.com/Rihiii/Origin-Project/actions/runs/49365666044)）では866件のユニットテストを実行し、847件成功・19件スキップ・失敗0件を確認しました。PyTorch backend統合テスト、学習・データ処理・Transformerの主要デモ、ベンチマーク成果物の保存も成功しています。

## Architect 1.2 完成状況（2026年12月15日）

| 検証領域 | 完成度 | 達成項目 |
|---|---:|---:|
| 会話・文章生成能力 | **100%** | 10 / 10 |
| 長期記憶・知識活用 | **100%** | 10 / 10 |

**Architect 1.2の対象2領域は、定義したソフトウェア機能・データ経路・回帰テストの範囲で完成しました。**

会話履歴の上限・完全なuser/assistantペア検証・生成失敗時のロールバック、明示的な長期記憶の永続化と整合性検査、記憶付き生成のEOS / UTF-8制御、標準知識パック148件のAPI統合を実装・検証しています。

統合後main CI（Run [#49365666044](https://github.com/Rihiii/Origin-Project/actions/runs/49365666044)）は866件実行・847件成功・19件スキップ・失敗0件。PyTorch backendと主要デモも成功しました。変更は[PR #34](https://github.com/Rihiii/Origin-Project/pull/34)および[PR #35](https://github.com/Rihiii/Origin-Project/pull/35)でmainへ統合済みです。

この100%は完成基準書に定めた機能・テスト範囲への判定です。人間同等の自然な会話、あらゆる事実への正答、知識の完全網羅を示しません。記憶・知識検索は現在も日本語bigram / 英数字tokenを使う字句検索であり、意味検索や自動知識獲得ではありません。自由生成の品質は学習データとcheckpointに依存します。

詳細：[Architect 1.2 完成基準](docs/ARCHITECT_1_2_COMPLETION_CRITERIA.md)

## ORIGIN 推論レベル3（依存関係付きマルチステップ推論）

| 機能領域 | 完成度 | 状態 |
|---|---:|---|
| 構造化された工程分解・依存関係管理 | **実装完了** | 10項目の機能基準を実装 |
| 検証済み結果の継承・失敗枝の隔離 | **実装完了** | 専用回帰テストを追加 |
| 実行証跡・上限管理・障害時のfail-closed | **実装完了** | 専用デモとCI smoke testを追加 |

レベル3では、大きな課題を依存関係付きの工程へ分割し、前工程の検証に合格した結果だけを後続工程へ渡します。失敗した工程に依存しない別の工程は続行し、失敗した工程に依存する工程はブロックします。

機能基準は [ORIGIN 推論レベル3の設計書](docs/ORIGIN_REASONING_LEVEL_3.md) を参照してください。これは推論ワークフロー制御の完成度であり、学習済みモデルの実測推論性能を示すものではありません。統合後のGitHub Actions（[Run #49477359253](https://github.com/Rihiii/Origin-Project/actions/runs/49477359253)）は通常テスト・PyTorchバックエンドとも成功しました。

## 開発方針
- 学習済みAIモデルや外部AI APIに依存せず、AIの中核を自作する
- まずは小さな仕組みを実装し、テストで動作を確認してから拡張する
- Phase 1ではPython標準ライブラリのみを使用する

## Phase 1 — パーセプトロン

最初のモデルとして、人工ニューロンの基本形であるパーセプトロンを実装しました。
現在はAND真理値表を学習することが目標です。

### 開発環境
- Python 3.11以上
- 外部ライブラリ不要

### ファイル構成

```
src/
  __init__.py
  origin/
    __init__.py
    perceptron.py
tests/
  __init__.py
  test_perceptron.py
```

### Windowsでの実行方法

リポジトリのフォルダでターミナルを開き、次を実行します。

```powershell
python --version
python -m unittest discover -s tests -v
```

テストでは、ANDの4パターン（0 AND 0、0 AND 1、1 AND 0、1 AND 1）が正しく分類されることを確認します。

### 使い方

```python
from src.origin import Perceptron

training_data = [
    ([0, 0], 0),
    ([0, 1], 0),
    ([1, 0], 0),
    ([1, 1], 1),
]

model = Perceptron(input_size=2)
epochs_used = model.train(training_data)

print("学習エポック数:", epochs_used)
print("1 AND 1 =", model.predict([1, 1]))
```

## Phase 2 — 多層ニューラルネットワーク

\`src/origin/neural_network.py\` に、隠れ層を1つ持つ全結合ネットワークを実装しました。シグモイド活性化関数と誤差逆伝播法で重み・バイアスを学習します。乱数シードを指定できるため、同じ条件で実験を再現できます。

XOR（排他的論理和）は単一パーセプトロンでは解けません。このネットワークではXORの4パターンを学習するテストを用意しています。

## 開発ロードマップ

1. ニューラルネットワークの基礎
2. トークン化と次トークン予測
3. Transformerの独自実装
4. テキストデータによる学習
5. 記憶・推論・自己評価
6. 会話・ツール利用を統合した独立AI

## 原則

ORIGINは一度に巨大なものを作るのではなく、小さな実験を確実に動かし、その結果を確認してから次へ進みます。


## Phase 3 — 文字の数値化と学習データ

- `CharacterTokenizer` は学習用テキストに登場する文字へ、安定した整数IDを割り当てます。
- 未知の文字は専用ID `0` に変換します。
- `create_next_character_samples` は、直前の数文字を入力、その次の文字を正解として並べた学習サンプルを作ります。
- 日本語、英数字、空白、改行も文字として扱えます。外部ライブラリは不要です。

この段階は「文字を数値に変換し、予測問題を作る」ところまでです。まだ文章の意味を理解したり、次の文字を学習して生成したりするニューラル言語モデルは実装していません。

### 簡単な使い方

```python
from src.origin import CharacterTokenizer, create_next_character_samples

corpus = "こんにちは、ORIGIN"
tokenizer = CharacterTokenizer([corpus])
ids = tokenizer.encode("こんにちは")
print(ids)
print(tokenizer.decode(ids))

samples = create_next_character_samples(tokenizer, corpus, context_size=3)
print("学習サンプル数:", len(samples))
```


## Phase 4 — 最初のニューラル言語モデル

`CharacterLanguageModel` を追加しました。固定長の文字コンテキストを one-hot 表現にし、隠れ層（tanh）と softmax 出力で次の1文字を予測します。学習には交差エントロピー損失と誤差逆伝播法を使います。

### できること
- 文字列から作った次文字予測サンプルで学習する
- コンテキストに続く文字の確率分布を取得する
- 最尤文字、またはtemperatureを使ったサンプリングで文字列を生成する
- 乱数seedを指定して初期化・生成を再現する

### 最小サンプル

```python
from src.origin import CharacterLanguageModel, CharacterTokenizer
from src.origin import create_next_character_samples

text = "こんにちは。こんにちは。"
tokenizer = CharacterTokenizer([text])
context_size = 4
samples = create_next_character_samples(tokenizer, text, context_size)

model = CharacterLanguageModel(
    vocabulary_size=tokenizer.vocabulary_size,
    context_size=context_size,
    hidden_size=32,
)
losses = model.train(samples, epochs=500)

start = tokenizer.encode("こんにちは。")[-context_size:]
generated_ids = model.generate(start, length=30, temperature=0.8, seed=7)
print("学習後の損失:", losses[-1])
print(tokenizer.decode(generated_ids))
```

### 現時点での重要な制限
これはORIGINが作る最初の小型実験モデルです。固定長の短い文字列パターンを学ぶ段階であり、意味理解・長文の一貫性・会話能力はありません。Transformer、注意機構、長期記憶もまだ実装していません。次段階では学習と評価を分離し、未知の文章への汎化を測定してから、より強い系列モデルへ進みます。


## Phase 5 — 学習可能なEmbeddingと汎化評価

次文字モデルを一段進め、文字IDごとに学習可能なベクトルを持つ
`EmbeddingLanguageModel` を追加しました。

### 追加した仕組み
- 文字IDをone-hotではなく、学習可能な低次元Embeddingへ変換
- Embedding → 全結合隠れ層（tanh） → softmaxで次文字を予測
- 交差エントロピー損失を使った誤差逆伝播でEmbedding自体も更新
- `evaluate_loss` で重みを変更せず平均損失を測定
- 自己回帰生成に対応

### データ分割
`split_text_corpus` は元の文章順を保ったまま、学習・検証・テストに分けます。
分割後に、**学習テキストだけ**でTokenizerを作成してください。
検証・テストにしか登場しない文字は未知文字IDへ変換されます。
分割境界をまたぐサンプルは作らないため、境界をまたいだ正解文字の漏洩を防ぎます。

### 実行方法

```powershell
python -m unittest discover -s tests -v
python examples/train_embedding_model.py
```

### 評価の見方
- train loss: 学習データへの適合度
- validation loss: 学習に使っていない検証データへの予測性能
- test loss: 最終確認用データへの予測性能

train lossだけが下がりvalidation lossが改善しない場合、丸暗記や過学習の可能性があります。
testデータはモデルや設定の調整に使わず、最後の比較に残します。

### 現時点の限界
これはEmbeddingを学習する小型MLPです。まだAttention、Transformer、長期文脈、意味理解はありません。
文字単位の固定長モデルなので、長い文章や未知の話題に強いとは限りません。
次は位置情報とAttentionを小さな行列演算から実装し、短い系列の依存関係を学べるモデルへ進みます。


## Phase 6 — 位置情報とSelf-Attentionの基礎

Transformerの中核となる計算を、小さな独立部品として実装しました。

### 追加した仕組み
- `positional_encoding`: sin/cos方式でトークン位置をベクトル化
- `scaled_dot_product_attention`: Query・Key・ValueからAttention出力と重みを計算
- `causal=True`: 未来のトークンを参照できない因果マスク
- すべてPython標準ライブラリのみで動作

### 実行方法

```powershell
python -m unittest discover -s tests -v
python examples/attention_demo.py
```

### 現在の到達点と制限
今回の実装はAttention計算そのものを確認する基礎部品です。まだ学習可能なQuery/Key/Value射影、Multi-Head Attention、Transformer Block、Attentionを使った言語モデルへの統合は完了していません。デモのQuery/Key/Valueも固定値であり、モデルが学習したものではありません。

次段階では、学習可能な線形射影と複数Attention headを追加し、既存のEmbeddingモデルと接続できる構造へ進めます。

## Phase 7 — 学習可能なMulti-Head Self-Attention

`MultiHeadSelfAttention` を追加しました。複数のAttention headがそれぞれQuery・Key・Valueの射影行列を持ち、異なる重み付けで系列を処理します。headの出力を連結し、出力射影で元のモデル次元へ戻します。

### 今回の追加
- 学習可能なQuery / Key / Value射影行列
- 複数headのAttention計算と結合
- 因果マスクへの対応
- 平均二乗誤差を使う小規模な逆伝播 `train_step` による射影行列の更新
- head数・次元・入力形状の検証

### 実行方法

```powershell
python -m unittest discover -s tests -v
```

### 注意点
これはMulti-Head Self-Attention単体の教育用実装です。`train_step` は入力系列を教師系列に近づける簡易的なMSE学習であり、次トークン予測の言語モデル学習ではありません。まだ残差接続、Layer Normalization、Feed Forward Network、Transformer Block、Attentionモデル全体の学習ループはありません。大規模データやGPU向けに最適化された実装でもありません。

次は残差接続・Layer Normalization・Feed Forward Networkを組み合わせ、Transformer Blockの構成へ進みます。

## Phase 8 — Transformer Blockの構築

`TransformerBlock` を追加し、Transformerの基本的な構成要素を1つの処理にまとめました。

### Blockの処理順
1. Multi-Head Self-Attention
2. 入力との残差接続
3. Layer Normalization
4. Position-wise Feed Forward Network（Linear → ReLU → Linear）
5. もう一度残差接続
6. Layer Normalization

### 追加したファイル
- `src/origin/transformer_block.py`: Block本体とLayer Normalization
- `tests/test_transformer_block.py`: 形状、正規化、因果マスク等のテスト

### 実行方法

```powershell
python -m unittest discover -s tests -v
```

### 現在の制限
Phase 8で完成したのはTransformer Blockのforward計算です。Attentionの射影行列とFeed Forwardの重みは初期化されていますが、**Block全体を通した誤差逆伝播・学習処理はまだありません**。Layer Normalizationのgamma/betaも現在は初期値のままです。また、既存のEmbeddingLanguageModelへの接続、次トークン予測学習、複数Blockの積層は未実装です。

次は、位置エンコーディングとEmbeddingを接続し、Transformer Blockを使った次トークン予測モデルへ進むための学習経路を作ります。

## Phase 9 — Transformer次文字予測モデルの統合

`TransformerLanguageModel` を追加し、文字単位の次文字予測までの処理を接続しました。

### 処理経路
1. CharacterTokenizerで文字をID化
2. 学習可能な文字Embeddingを取得
3. Sin/Cos Positional Encodingを加算
4. Causal Transformer Blockへ入力
5. 最終位置の特徴からSoftmaxで次文字確率を計算
6. 正解文字との交差エントロピーを計算し、出力分類ヘッドをSGDで更新
7. 自己回帰的に次文字を生成

### 実行方法

```powershell
python -m unittest discover -s tests -v
python -m examples.train_transformer_model
```

### 重要な学習上の制限
Phase 9では、Transformer Blockを使った次文字予測と生成を統合しました。Phase 9時点では、勾配更新されるのは最終Softmax出力ヘッドだけでした。この制限はPhase 10で解消しています。サンプルコーパスへの過学習を避ける検証、train/validation/test分割を使った評価、大規模学習、GPU最適化も今後の課題です。


## Phase 10 — Transformer全体への誤差逆伝播

Phase 9の出力ヘッド限定学習を拡張し、次文字予測の最終位置から損失勾配を逆方向へ伝える学習経路を実装しました。

### 更新対象
- 最終Softmax出力層
- 文字Embedding
- Multi-Head AttentionのQuery / Key / Value / Output射影
- Attention後とFFN後のLayer Normalization（gamma / beta）
- Feed Forward Networkの2つの線形層とバイアス

### 学習方式
固定長コンテキストの最終位置に対する交差エントロピー損失を計算し、Causal Attentionの依存関係を保ちながら、各系列位置のKey / ValueおよびEmbeddingまで勾配を伝播します。Python標準ライブラリのみを使う小規模な教育用実装です。

### 実行方法
```powershell
python -m unittest discover -s tests -v
python examples/train_transformer_model.py
```

### 制限・次の課題
現在は単一Transformer Block、固定長文字コンテキスト、最終位置の次文字損失を対象とします。複数Blockの積層、バッチ学習、Dropout、学習率スケジューラ、チェックポイント保存、GPU最適化は未実装です。大規模言語モデルの品質や意味理解を実現した段階ではありません。学習データに対する損失低下だけでなく、未使用データでの汎化評価が必要です。



## Phase 11 — 学習結果の保存と未使用データ評価

Phase 10のTransformerモデルに、JSON形式のチェックポイント保存・復元を追加しました。

### 追加機能
- `save_checkpoint(path, tokenizer)`: モデル設定、語彙、Embedding、Attention、LayerNorm、FFN、出力層、乱数状態をJSONで保存
- `TransformerLanguageModel.load_checkpoint(path)`: モデルと対応Tokenizerを復元
- Python標準ライブラリのJSONを使用し、pickleや外部依存は不使用
- 復元後の予測確率が保存前と一致することをテスト

### データ評価
学習例をtrain / validation / testに分割し、Tokenizerはtrain部分だけから作成します。validation/testは学習中に重み更新へ使用せず、未知文字はUNK IDとして扱います。test lossは学習完了後の最終評価にだけ使います。

### 実行方法（Windows）
```powershell
python -m unittest discover -s tests -v
python -m examples.train_transformer_model
```

### チェックポイント利用例
```python
model.save_checkpoint("checkpoints/origin.json", tokenizer)
restored_model, restored_tokenizer = TransformerLanguageModel.load_checkpoint(
    "checkpoints/origin.json"
)
```

### 制限
現段階は単一Block・文字単位・固定長コンテキストの小型モデルです。チェックポイントはモデルとTokenizerを保存しますが、学習データそのものは保存しません。validation/testの損失は汎化性能の簡易指標であり、文章理解や会話能力の証明ではありません。


## Phase 12 — 評価指標の拡張

次文字予測モデルに `evaluate(samples)` を追加し、損失だけでなくTop-1正解率も測定できるようにしました。

### 評価結果に含まれる値
- `loss`: 平均交差エントロピー損失
- `accuracy`: 最も確率が高い文字が正解だった割合
- `correct`: 正解したサンプル数
- `samples`: 評価したサンプル数

評価処理はモデルの重みを更新しません。学習例でもtrain / validation / testそれぞれのlossとaccuracyを出力するようにし、損失だけでは見えにくい予測の変化も確認できます。

### 実行方法（Windows）
```powershell
python -m unittest discover -s tests -v
python -m examples.train_transformer_model
```

### 次の技術課題
現行の逆伝播は各系列の最終位置に対する損失を対象にしています。複数Transformer Blockを正しくend-to-end学習するには、全系列位置の勾配をBlock間で伝える仕組みが必要です。そのため、複数Block化や本格的なバッチ勾配更新は、勾配経路を拡張してから導入します。現時点の正解率も、小規模な反復コーパス上の測定値であり、未知の文章や意味理解の性能を示すものではありません。


## Phase 13 — 全系列位置への勾配伝播

Transformer Blockに `train_sequence` を追加し、系列内の各位置から来る勾配を受け取れるようにしました。

### 今回の実装
- 入力と同じ系列長を持つ勾配行列を受け取るAPI
- 因果Attentionの性質を利用し、各位置の出力勾配を対応するprefixへ分解
- 各位置の勾配を同一の更新前パラメータから計算し、パラメータ勾配を合算してから一度だけ更新
- 全入力位置に対する勾配行列を返す
- 最終位置だけに勾配がある場合、従来の `train_last` と一致することをテスト

### 現在の制限
この段階ではBlock単体の全系列勾配伝播を追加したところです。言語モデルへの複数Block積層と、Block間の逆伝播統合はまだ未実装です。次段階でこのAPIを使い、複数Blockを正しくend-to-end学習できる構造へ拡張します。


## Phase 14 — 複数Transformer Blockのend-to-end学習

ORIGINの言語モデルを複数のTransformer Blockで構成できるようにしました。

### 変更点
- `TransformerLanguageModel(..., num_layers=N)` でBlock数を指定（既定値は1）
- 推論時は全Blockを順番に通過
- 学習時は各Blockの入力系列を保持し、最終Blockから先頭Blockへ逆順に勾配を伝播
- 各Blockで `train_sequence` を使用し、系列内すべての位置の勾配を扱う
- Embeddingまで勾配を戻して更新
- checkpoint version 2で全Blockのパラメータを保存・復元
- version 1の単一Block checkpointも読み込み可能
- 学習サンプルを2層モデルで動かすよう更新

### 使い方
```python
model = TransformerLanguageModel(
    vocabulary_size=tokenizer.vocabulary_size,
    context_size=6,
    model_dimension=8,
    num_heads=2,
    num_layers=2,
)
model.train(train_samples, epochs=30)
```

### 検証
- 2つのBlock両方のFFN重みが学習で更新されること
- 2層モデルの予測がcheckpoint復元後に一致すること
- 不正なBlock数を拒否すること
- 既存の単一Block APIとの互換性を維持すること

注意：現段階の系列勾配計算は、因果Attentionを利用して各位置のprefixを個別に計算する正確性優先の実装です。系列長が長い場合は計算コストが高くなるため、今後キャッシュを共有する通常の逆伝播へ最適化します。


## Phase 15 — 勾配クリッピングによる学習安定化

Transformer Blockの系列全体の逆伝播にglobal L2 gradient clippingを追加しました。

### 使い方
```python
model.train(
    train_samples,
    epochs=30,
    max_gradient_norm=1.0,
)
```

- 既定値は `1.0`。各Transformer Blockの系列勾配をBlock単位のL2ノルムで制限します。
- `max_gradient_norm=None` でクリッピングを無効化できます。
- 0以下の閾値はエラーにします。
- クリッピングは各Blockのパラメータ勾配に適用します。出力ヘッドとEmbeddingの勾配は現時点では別管理です。
- 大きな勾配を与えたときも、Blockの重み更新量が設定した上限を超えないことをテストします。

この変更は学習安定性を高めるためのものです。学習速度そのものを改善する最適化は次の段階で行います。


## Phase 16 — 系列逆伝播の不要な再計算を削減

`TransformerBlock.train_sequence()` にゼロ勾配位置のスキップ処理を追加しました。

### 改善内容
- 出力勾配が全次元0の位置は、prefixの複製・forward・backwardを実行しません。
- その位置はパラメータ勾配にも入力勾配にも寄与しないため、スキップしても数学的な結果は変わりません。
- ORIGINの現在の次文字予測学習では、損失が系列の最終位置にだけ発生します。そのため、従来は系列長Lに対してL回行っていたprefix計算を、通常は1回に削減できます。
- 全位置に非ゼロ勾配がある一般ケースは、従来どおり各prefixを処理します。

### 検証
- 全位置ゼロ勾配なら入力勾配がすべて0で、モデルの重みが変化しないことをテストします。
- 最終位置だけに勾配がある場合、従来の `train_last` と一致する既存テストを維持します。
- この変更は計算量を減らす最適化であり、学習品質が自動的に向上するものではありません。

### 残る課題
すべての位置に損失勾配がある場合は、まだprefixごとの再計算が発生します。次の最適化ではforward cacheを共有する本来の系列全体の逆伝播へ置き換えることを検討します。

## Phase 17 — Transformer forward cacheの共有

推論と学習で別々にforward計算を記述していた部分を統合し、Block内の中間値を共通のforward cacheとして保持する構造に変更しました。

### 今回の実装
- `_forward_with_cache()` がAttention、残差接続、LayerNorm、FFNの中間値を一度のforwardで計算
- 通常の `forward()` はcache内の出力とAttention重みを返す
- `train_last()` も同じcacheを利用し、推論と学習でforward計算の実装がずれないように変更
- cacheの出力が公開forward APIと一致すること、および系列長が保たれることをテスト

### 今回の範囲と残る課題
この段階はforward計算と中間値の共有化です。`train_sequence()` のprefix分割そのものを、全位置まとめて処理する完全な単一backwardにはまだ置き換えていません。次段階ではAttentionのQ/K/VやLayerNormの勾配を系列全体でまとめて計算し、既存のprefix方式との数値一致を検証してから切り替えます。


## Phase 18 — 系列全体の一括逆伝播

Phase 17で用意したForward Cacheを使い、Transformer Blockの系列学習をprefixごとの複製方式から、一度の系列forwardと系列全体のbackwardへ変更しました。

### 実装内容
- AttentionのQ/K/V射影結果と各headの出力をForward Cacheに保持
- FFNと2つのLayer Normalizationの勾配を全系列位置で集約
- Attentionのsoftmax勾配を全query/key位置について計算し、因果マスクを維持
- Q/K/Vおよび出力射影の勾配を行列演算で集約
- Block内の全学習パラメータを対象にglobal L2 gradient clipping
- 入力系列に対する勾配を返し、複数Block間の逆伝播に対応

### 検証
有限差分法（数値微分）を使い、入力勾配・FFN重み勾配・AttentionのQuery射影勾配が解析的な逆伝播と一致するかを確認します。既存の最終位置のみの勾配テスト、複数位置勾配、クリッピング、学習サンプルも引き続き実行します。

### 制限
この実装はPython標準ライブラリのみの教育用モデルです。GPU最適化や大規模バッチ処理ではありません。速度改善の実測はCI後に別途行い、単純な理論上の計算削減を実測値として扱いません。

## Phase 19 — ミニバッチ学習とモデル全体の勾配クリッピング

`TransformerLanguageModel.train()` に `batch_size` を追加し、各ミニバッチ内のサンプル勾配を同じ更新前パラメータから計算して平均し、一度だけ更新する方式に変更しました。

### 実装内容
- `batch_size=1` は従来相当のオンラインSGD、2以上はミニバッチSGD
- 各サンプルは更新前モデルのコピーで独立に勾配を計算
- Embedding、出力ヘッド、全Transformer Blockの勾配を平均
- 平均後の全パラメータ勾配をまとめてglobal L2 clipping
- 最後の不完全なミニバッチにも対応
- `batch_size` の不正値を検証

### 使い方
```python
model.train(
    train_samples,
    epochs=30,
    batch_size=8,
    max_gradient_norm=1.0,
)
```

### トレードオフと次の改善
この正確性優先の実装は、各サンプルでモデル全体を複製するため、メモリと処理時間の負担があります。勾配をモデル状態から分離した専用Gradient Bufferへ移行すれば、コピーなしでバッチ集約できるようになります。速度改善は別途ベンチマークし、実測前に高速化を断定しません。

## Phase 22 — Adamオプティマイザと学習率スケジューラ

ミニバッチ学習に、SGDに加えてAdamを選択できる機能を追加しました。外部ライブラリは使わず、Python標準ライブラリで一次・二次モーメント、バイアス補正、パラメータ更新を実装しています。

### 使い方

```python
model.train(
    train_samples,
    epochs=50,
    batch_size=8,
    optimizer="adam",
    learning_rate=0.001,
    max_gradient_norm=1.0,
)
```

従来のSGDは `optimizer="sgd"`（既定値）で引き続き利用できます。

### 学習率スケジューラ

```python
model.train(
    train_samples,
    epochs=50,
    batch_size=8,
    optimizer="adam",
    lr_schedule="linear",
    warmup_steps=10,
)
```

- `constant`: 学習率を一定に保つ（既定値）
- `linear`: 指定ステップ数でwarmupし、その後、学習実行内の残り更新ステップに向けて線形減衰
- `warmup_steps`: linearスケジュールでのみ指定可能

### チェックポイント

チェックポイント形式をversion 3へ拡張し、Adamのstep数、一次モーメント、二次モーメント、Optimizer名を保存・復元します。version 1・2の既存チェックポイントも引き続き読み込めます。Adamで学習を再開すると、保存時点のモーメントを引き継いで更新を続けます。

### 検証と制限

- Adamで損失が低下し、モーメントが更新されることをテスト
- checkpoint復元後に学習を続けても、復元前モデルと同じパラメータになることをテスト
- warmup付きlinear scheduleと不正設定の検証
- すべてPython標準ライブラリのみで実装

現段階のlinear scheduleは、1回の `train()` 呼び出しで指定された総更新回数を基準にします。学習を複数回に分ける場合は、各呼び出しでスケジュールが再計算されます。Validation Lossに基づくReduce-on-PlateauやEarly Stoppingは次の改善候補です。
## Phase 23 — Validation Lossによる学習制御

`TransformerLanguageModel.fit()` を追加し、学習中にValidation Lossを監視できるようにしました。既存の `train()` APIと戻り値は維持しています。

### 使い方

```python
history = model.fit(
    train_samples,
    validation_samples,
    epochs=100,
    batch_size=8,
    optimizer="adam",
    learning_rate=0.001,
    plateau_patience=5,
    plateau_factor=0.5,
    min_learning_rate=0.00001,
    early_stopping_patience=10,
    history_path="origin_training_history.json",
)
```

### 追加機能
- 各epochのTrain Loss、Validation Loss、Validation Accuracy、学習率、Adam step数を記録
- Validation Lossが指定epoch数改善しない場合に学習率を倍率で低下
- 指定した最小学習率を下回らないよう制御
- Validation Lossが改善しない状態が続いた場合にEarly Stopping
- 最良Validation Loss時点のモデルパラメータとAdamモーメントを復元
- 学習履歴をJSONへ保存し、後からグラフ化や分析に利用可能

### データの扱い
Validationデータは評価にのみ使い、勾配計算には使用しません。Testデータは引き続き学習制御に使わず、学習完了後の最終評価に限定してください。

### 注意点
- `fit()` はValidationデータを必須とします。
- `plateau_patience=None` または `early_stopping_patience=None` で各機能を無効化できます。
- Early Stoppingや学習率低下の判定はepoch単位です。
- 最良状態の復元は既定で有効です。`restore_best=False` で無効化できます。
- 学習履歴のJSONは `history_path` を指定した場合のみ保存されます。
## Phase 24 — 学習の可視化・過学習診断・実験比較

学習履歴をグラフや実験ファイルに変換し、学習結果を比較できるようにしました。追加依存ライブラリはなく、WindowsのPython標準ライブラリだけで動作します。

### 学習例で自動生成されるファイル
- `origin_training_reports/loss.svg`：Train LossとValidation Lossの推移
- `origin_training_reports/learning_rate.svg`：学習率の推移
- `origin_training_reports/history.csv`：Excelなどで開ける学習履歴
- `origin_training_reports/experiment.json`：モデル設定・学習履歴・診断結果を含む実験記録

### 過学習診断
`analyze_overfitting(history)` は、最良Validation Lossのepoch以降にTrain Lossが下がる一方、Validation Lossが上昇した場合に過学習の兆候を報告します。これは学習曲線に基づく簡易診断であり、モデルの意味理解や汎化性能を完全に判定するものではありません。Validation Lossがない場合は診断不能として返します。

### 複数実験の比較

```python
from src.origin.training_analysis import compare_experiments

results = compare_experiments([
    "experiments/baseline.json",
    "experiments/adam.json",
    "experiments/two_layers.json",
])
for result in results:
    print(result)
```

`save_experiment(history, path, metadata)` で実験を保存し、`load_experiment(path)` で再読込できます。`compare_experiments()` はBest Validation Lossの小さい順に比較結果を返します。

### 実行

```powershell
python -m examples.train_transformer_model
```

SVGはEdgeなどのブラウザで開けます。CSVはExcelで比較・集計できます。
## Phase 25 — 大規模テキストデータの準備とストリーミング学習

文章を文書単位で整理・分割し、全学習サンプルをメモリへ一括展開せずにミニバッチで学習できるデータパイプラインを追加しました。外部ライブラリは不要です。

### 追加機能
- `clean_text_documents`: 改行・制御文字の整理、短すぎる文書の除外、重複文書の除去
- `split_document_corpus`: 文書単位のTrain / Validation / Test分割。文書を分割境界で切断しない
- `iter_next_character_samples`: 文書境界をまたがない次文字サンプルの遅延生成
- `TextBatchLoader`: 固定サイズのミニバッチと、メモリ上限を指定できるbounded shuffle
- `TransformerLanguageModel.train_streaming`: バッチを順番に受け取り、全サンプルを一括保持せずに更新

### Windowsでの実行

```powershell
python -m unittest discover -s tests -v
python -m examples.train_transformer_model
```

### 基本的な使い方

```python
from src.origin import CharacterTokenizer, TextBatchLoader, clean_text_documents, split_document_corpus
from src.origin import TransformerLanguageModel

documents = clean_text_documents(raw_documents)
train_docs, validation_docs, test_docs = split_document_corpus(documents)
tokenizer = CharacterTokenizer(train_docs)  # 語彙はtrainだけから作る
loader = TextBatchLoader(train_docs, tokenizer, context_size=8, batch_size=32, shuffle_buffer_size=256)
model = TransformerLanguageModel(tokenizer.vocabulary_size, context_size=8)
losses = model.train_streaming(loader, epochs=10, optimizer="adam")
```

### データ漏洩への注意
Tokenizerの語彙はTrain文書だけから構築してください。ValidationとTestは評価専用にし、Testデータを学習・ハイパーパラメータ調整に使わないでください。文書単位の分割により、同じ文書の一部がTrainとTestへ分かれる問題を避けます。

### メモリと速度の制約
`TextBatchLoader` は文書ごとに文字ID列を作り、学習サンプル全体は一括生成しません。`shuffle_buffer_size` がシャッフル時に保持するサンプル数の上限です。ただし、現在の文字単位TokenizerとPython実装は教育・小規模実験向けです。巨大コーパスやGPU学習向けの高速実装ではなく、1文書自体が大きい場合はその文書の文字ID列を一時的に保持します。
## Phase 26 — BPEサブワードTokenizer

`BPETokenizer` を追加し、文字の隣接ペアのうち頻出するものを順番に結合して、学習コーパス専用のサブワード語彙を構築できるようにしました。Unicode文字を基礎単位にするため、日本語も扱えます。外部ライブラリは不要です。

### 追加機能
- `BPETokenizer(texts, vocab_size=1000, min_frequency=2)`: 学習文章から決定的なBPE語彙とmerge規則を学習
- `encode` / `decode`: 文字列とトークンID列を相互変換。未知文字はUNK IDへ変換
- `merge_rules`: 学習された結合規則を確認
- `to_dict` / `from_dict`: 語彙とmerge順序をJSON互換形式で保存・復元
- 次トークン学習データ生成と既存TransformerでBPE ID列を利用可能
- Transformer checkpoint version 4でBPE tokenizerをモデルと一緒に保存・復元。version 1〜3の既存チェックポイント読み込みも維持

### Windowsで試す

```powershell
python -m unittest discover -s tests -v
python -m examples.bpe_tokenizer_demo
```

### 使用例

```python
from src.origin import BPETokenizer, TransformerLanguageModel
from src.origin.sequence_dataset import create_next_character_samples

train_texts = ["同じ文章パターンを学習します。", "文章を小さな単位に分けます。"]
tokenizer = BPETokenizer(train_texts, vocab_size=500, min_frequency=2)
samples = create_next_character_samples(tokenizer, train_texts[0], context_size=8)
model = TransformerLanguageModel(tokenizer.vocabulary_size, context_size=8)
model.train(samples, epochs=10, optimizer="adam")
model.save_checkpoint("origin_bpe.json", tokenizer)
```

### 注意点・制限
- BPE語彙は必ずTrain文章だけから学習してください。Validation/TestをTokenizer学習に混ぜるとデータ漏洩になります。
- 今回はUnicode文字を基礎単位とする簡易BPEです。標準的なbyte-level BPEとは異なり、未知のUnicode文字はUNKになります。
- トークン数が減るかどうかは文章と学習済み語彙によります。短い文章や未知の文章で必ず圧縮されるわけではありません。
- BPEは表現を圧縮する仕組みであり、それ自体が意味理解を実現するわけではありません。


## Phase 27 — BPE対応の文章生成

Phase 26で追加したBPE Tokenizerを使い、文字列のpromptから続きの文章を自己回帰生成できるようにしました。

### 追加機能
- `generate_text(model, tokenizer, prompt, ...)`：入力文をTokenizerで符号化し、モデルの続きのトークンを生成してpromptに連結
- CharacterTokenizer / BPETokenizerの両方に対応
- 短いpromptは左側をUNK IDで補完し、長いpromptは末尾のcontext_sizeトークンを使用
- Temperature samplingとTop-k sampling。seed指定で再現可能
- `evaluate_generation`：文字数、distinct-1/2/3、n-gram反復率、連続同一文字の最大長、UTF-8等の置換文字数・率を診断

### 実行方法
```powershell
python -m unittest discover -s tests -v
python -m examples.text_generation_demo
```

### 重要な制限
生成品質の簡易診断は文字・n-gramの多様性、反復傾向、置換文字の有無を見るだけで、意味の自然さ・事実の正確さ・文脈理解を測るものではありません。置換文字の検出はデコード異常の可能性を示す警告であり、元データの破損箇所を特定するものではありません。生成は学習済みの小型モデルの確率分布に依存し、学習データが少ない場合は不自然な文章になります。BPEでの生成長は文字数ではなくトークン数です。短いpromptのUNK補完は簡易策であり、専用のPADトークンではありません。


## Phase 28 — 生成文章の参照ベース評価

生成結果を学習・検証用の参照文章と比較する `compare_generation_to_references` を追加しました。

- 文字単位の1-gram / 2-gram / 3-gram F1（参照側の出現回数でクリップ）
- 生成文の `distinct_n`（異なるn-gramの割合）
- `repetition_rate_n`（n-gram反復傾向）
- 複数の参照文章を指定可能

使い方：

```python
from src.origin import compare_generation_to_references

scores = compare_generation_to_references(
    "ORIGINは文章を生成します。",
    ["ORIGINは文章を予測します。", "AIは文章を生成します。"],
)
print(scores)
```

これは文字列の表層的な重なりを測る指標です。意味が同じ別表現を低く評価することがあり、文章の自然さ・事実性・推論能力を保証しません。評価結果は、同じTokenizer・同じデータ分割・同じ前処理で比較する実験補助として使います。


## Phase 29 — 学習データの品質チェック

`filter_training_documents` を追加し、学習データをモデルへ渡す前に、確認可能なルールで選別できるようにしました。

- 短すぎる文書を除外
- 文字の種類が極端に少ない文書を除外
- 同じ文字の過剰な繰り返しを検出
- 大文字・小文字を区別しない重複文書を除外（設定で無効化可能）
- 採用文書・除外理由・文字数や多様性の指標・集計値を返す

使用例：

```python
from src.origin import filter_training_documents, split_document_corpus

report = filter_training_documents(documents, min_characters=12)
train, validation, test = split_document_corpus(report["accepted"])
print(report["summary"])
print(report["rejected"])
```

品質フィルターは明示的なルールベースです。事実誤認、危険な内容、意味の有用性、文法の正しさは判定できません。必ず除外理由を確認し、必要なら閾値を調整してください。重複除去後にTrain / Validation / Testへ分割し、同一文書が複数splitへ入ることを避けます。


## Phase 30 — 検証損失による学習採否とロールバック

`train_with_quality_gate` を追加しました。学習前のValidation Lossと学習後のValidation Lossを比較し、指定した改善幅を超えた場合だけ候補モデルを採用します。

- 改善した場合：更新後のモデルを維持し、任意でチェックポイントを保存
- 改善しない場合：重みだけでなくOptimizer状態・乱数状態を含むモデル状態を復元
- チェックポイント保存に失敗した場合も、モデル状態を復元して例外を通知
- 学習データと検証データは分けて渡す

```python
from src.origin import train_with_quality_gate

result = train_with_quality_gate(
    model, train_samples, validation_samples,
    epochs=8, batch_size=4, optimizer="adam",
    checkpoint_path="origin_accepted_checkpoint.json",
    tokenizer=tokenizer,
)
print(result)
```

このゲートは指定したValidation Lossに対する改善判定です。文章の事実性・安全性・意味の品質を保証するものではありません。検証データ自体の偏りや過学習にも注意してください。


## Phase 31 — 実験台帳・チェックポイント管理

`src/origin/experiment_registry.py` を追加しました。

- `record_training_run` / `load_training_runs`: JSONL形式で採否・Validation Loss・実験メタデータを追記・読込
- `fingerprint_documents`: 学習文書のSHA-256指紋を記録し、本文は履歴へ保存しない
- `list_checkpoints`: フォルダー内のORIGINチェックポイントを一覧化
- `compare_checkpoints`: 同じ検証サンプルと同じTokenizer語彙で複数モデルを比較
- `restore_checkpoint`: チェックポイントを検証してから指定先へ復元コピー

Phase 30の `train_with_quality_gate` に `audit_log_path`、`audit_metadata`、`training_documents` を追加しました。指定すると採用・不採用の両方を実験台帳に記録します。

```python
result = train_with_quality_gate(
    model, train_samples, validation_samples,
    audit_log_path="origin_runs.jsonl",
    audit_metadata={"experiment": "baseline-v2"},
    training_documents=source_documents,
)
```

文書本文は保存せず、SHA-256指紋のみを記録します。チェックポイントの復元は元ファイルを上書きせず、別の保存先へコピーします。モデル比較には同じToken IDの意味を保つため、Tokenizer語彙が一致するチェックポイントだけを使用します。


## Phase 32 — 自己診断と重点再学習

`src/origin/self_improvement.py` を追加しました。

- `analyze_model_weaknesses`: 学習サンプルをトークン別に評価し、正解率・平均損失・誤予測先を分析
- `build_targeted_training_samples`: 苦手と判定した正解トークンを含む学習例だけを上限付きで追加
- `run_self_improvement_cycle`: 診断→重点学習データ作成→Phase 30品質ゲート→Validation再評価を実行

使用例:

```python
from src.origin.self_improvement import run_self_improvement_cycle

result = run_self_improvement_cycle(
    model, train_samples, validation_samples,
    tokenizer=tokenizer,
    epochs=1,
    max_repeats=2,
    max_extra_samples=200,
    audit_log_path="origin_self_improvement_runs.jsonl",
)
print(result["diagnosis"]["weak_tokens"])
print(result["improvement_accepted"])
```

診断にはTrainデータを使い、Validationは採否判断だけに使用します。Testデータは最終評価用に分離してください。重点再学習は既存サンプルの再重み付けに相当し、新しい知識や意味理解を自動発見するものではありません。品質ゲートが改善を確認できなければモデル状態をロールバックします。


## Phase 33 — 永続メモリと関連情報検索

`src/origin/memory.py` に、ローカルJSONファイルを使う小さな永続メモリ `MemoryStore` を追加しました。

### できること
- `add`: 情報をカテゴリ・タグ・重要度（1〜5）・任意のJSONメタデータ付きで保存
- `search`: 英単語と日本語の文字ペアを使った軽量な語句一致検索。関連度と重要度で並べ替え
- `get` / `list_memories` / `delete`: ID指定の取得、一覧、削除
- 同じカテゴリ内の同一内容は重複登録せず、タグ・重要度・メタデータを更新
- `max_entries` を超えた場合は、重要度が低く古い記憶から整理
- 一時ファイルからの置換でJSON保存を行い、書き込み途中の破損リスクを抑制

### 使い方

```python
from src.origin import MemoryStore

memory = MemoryStore("origin_memory.json", max_entries=1000)
memory.add(
    "ORIGINはWindowsで開発する",
    category="project",
    tags=["ORIGIN", "Windows"],
    importance=5,
)
results = memory.search("Windows ORIGIN", limit=5)
for item in results:
    print(item["content"], item["score"])
```

### 当時の制限と後続実装
このPhaseの初版は単語・文字ペアの一致に基づく軽量な字句検索であり、意味検索やベクトル検索ではありませんでした。後続Phaseで、ConversationSessionへの検索結果注入、APIキー単位の記憶分離、明示的な保存・削除APIを追加しています。会話を自動で記憶へ保存することはせず、利用者または呼び出し側が明示した情報だけを保存します。検索方式は現在も決定的な字句検索であり、意味検索を実装したものではありません。

## Phase 34 — 記憶を使った文章生成

Phase 33の永続メモリをTransformerの文章生成へ接続しました。`src/origin/memory_generation.py` に次の機能を追加しています。

- `generate_memory_augmented_response`: 質問に関連する記憶を検索し、質問と一緒にモデルの入力コンテキストへ詰めて回答文を生成
- `compare_memory_augmented_generation`: 同じ質問を「記憶あり」と「記憶なし」で生成し、結果を並べて確認
- 任意でPhase 28の文字n-gram参照比較も実行
- コンテキスト長を超えないよう、質問末尾を優先して保持し、残りの枠に検索記憶を入れる
- 使用した記憶、記憶・質問それぞれのトークン数、切り詰めの有無を結果に含める

### 使い方

```python
from src.origin import (
    MemoryStore, BPETokenizer, TransformerLanguageModel,
    generate_memory_augmented_response,
)

memory = MemoryStore("origin_memory.json")
memory.add("ORIGINはWindowsで開発する", category="project", importance=5)

tokenizer = BPETokenizer(["ORIGINはWindowsで開発する。"], vocab_size=100)
model = TransformerLanguageModel(tokenizer.vocabulary_size, context_size=16)

result = generate_memory_augmented_response(
    model, tokenizer, memory, "ORIGINの開発環境は？",
    memory_limit=3, max_new_tokens=40, seed=7,
)
print(result["answer"])
print(result["retrieved_memories"])
```

### Windowsでの確認

```powershell
python -m unittest discover -s tests -v
python -m examples.memory_generation_demo
```

### 重要な制限

これは検索した記憶を入力トークンへ追加するretrieval-augmented generationです。現在のORIGINは小型の次トークン予測モデルであり、記憶が回答に正しく反映される保証や、意味理解・事実性の保証はありません。コンテキストが短い場合は記憶も質問も一部しか渡せません。比較機能のn-gram指標も文字列の表面的な一致を測るだけです。Byte-BPEを使う場合のUTF-8制約と専用EOS停止は後続の共通生成経路へ揃えていますが、自然言語の回答品質そのものは別途、未使用データと人手レビューで評価する必要があります。

## Phase 35 — 質問・回答形式の学習（Instruction Tuning）

既存の因果Transformerを使い、指示文に続く回答トークンを教師あり学習する機能を追加しました。外部の学習済みモデルやAI APIは使いません。

### 追加機能
- `format_instruction_prompt`: 指示・任意入力・回答の共通フォーマット
- `create_instruction_samples`: 回答部分だけを学習ターゲットにした固定長サンプルを作成。指示文自体は正解ラベルとして学習しない
- `train_instructions`: 既存のAdam/SGD学習器で指示データを学習
- `generate_instruction_response`: 指示形式で回答文を生成
- `evaluate_instruction_model`: 未使用の質問・回答データで回答トークンのteacher-forced loss/accuracyを測定

### 最小利用例
```python
from src.origin import (
    CharacterTokenizer, TransformerLanguageModel, train_instructions,
    generate_instruction_response, format_instruction_prompt,
)

examples = [
    {"instruction": "日本の首都は？", "output": "東京です。"},
    {"instruction": "2足す3は？", "output": "5です。"},
]
training_texts = [
    format_instruction_prompt(item["instruction"]) + item["output"]
    for item in examples
]
tokenizer = CharacterTokenizer(training_texts)
model = TransformerLanguageModel(
    tokenizer.vocabulary_size, context_size=32, model_dimension=16, num_heads=2
)
train_instructions(model, tokenizer, examples, epochs=30, optimizer="adam")
print(generate_instruction_response(model, tokenizer, "日本の首都は？"))
```

### Windowsでの確認
```powershell
python -m unittest discover -s tests -v
python -m examples.instruction_tuning_demo
```

### 制限と注意
これは小規模な指示形式への追加学習機能です。encoder-decoderや高度な対話システムではありません。モデルは固定長の因果Transformerで、学習データの量・多様性・品質に強く左右されます。回答の停止トークンや安全性調整、複数ターンの会話制御はまだありません。デモの小さなデータで一般的な質問応答能力が得られたとは判断できません。Tokenizerは学習データだけで構築し、評価用データは重み更新に使わず、回答トークンの損失・正解率で比較してください。

## Phase 36 — 複数ターン会話

`ConversationSession` を追加し、ORIGINに会話履歴を引き継ぐためのセッション管理を実装しました。

- ユーザーとORIGINの発言をrole付きで保存
- JSONファイルへの自動保存・再読み込み・会話クリア
- 直近の指定ターンだけをプロンプトと永続履歴へ保持し、会話履歴ファイルの増大を制限
- 保存履歴はuser / assistantの完全なペアとして検証し、生成失敗時や保存失敗時は途中の片側ターンを残さない
- 固定長コンテキストに収め、古い完全なやり取りから切り詰めたか返却
- `MemoryStore` を任意接続して関連記憶をプロンプトに追加
- 明示的な `add_memory()` のみで記憶保存。会話を勝手に長期記憶へ保存しない
- 専用EOS ID、Byte-BPEのUTF-8安全な逐次出力、指定文字列終端を使った停止処理

### 最小利用例

```python
from src.origin import ConversationSession

session = ConversationSession(model, tokenizer, "chat_history.json", max_history_turns=8)
result = session.reply("こんにちは", memory_store=memory_store, max_new_tokens=80)
print(result["answer"])
```

### 制限

この機能は会話履歴をプロンプトへ再投入する軽量な会話ラッパーです。モデル自体に会話の意味理解が新しく備わるわけではありません。長い履歴はコンテキスト上限により切り詰められます。停止文字列はTokenizerが表現でき、モデルがその文字列を生成できるよう学習されている必要があります。専用のEOSトークンや停止トークンの学習、会話データでの本格的な追加学習は今後の課題です。


## Phase 37 — 会話データセットと返答終了の教師信号

複数ターンの会話を `system` / `user` / `assistant` の役割付きJSONLとして検証・保存・読み込みできるようにしました。会話は任意のsystemメッセージから始められ、userとassistantが交互に続き、assistantの返答で終わる必要があります。

- `validate_dialogues`: ロール順序・空メッセージを検証
- `save_dialogue_dataset` / `load_dialogue_dataset`: UTF-8 JSONL入出力
- `format_dialogue_prompt`: ロール付きプロンプトを生成
- `create_dialogue_samples`: assistantの返答部分だけを教師対象にし、user/systemの文章は損失対象から除外
- 各assistant返答の末尾に `END_TURN_TEXT` を追加し、返答終了の文字列を教師データに含める

```python
from src.origin import BPETokenizer, TransformerLanguageModel, create_dialogue_samples
from src.origin.dialogue_data import END_TURN_TEXT

# tokenizer corpusには会話文・ロールラベル・END_TURN_TEXTを含めて構築します。
# tokenizerの語彙数を確定してからモデルを作成してください。
```

**重要な制限:** 現段階の終了マーカーは専用の1トークンIDではなく、通常の文字列を既存Tokenizerで符号化したものです。既存モデルの語彙数やチェックポイント形式を変更せず安全性を保つための段階的実装です。専用EOS ID、EOS IDでの生成停止、既存チェックポイントの語彙拡張移行は次段階で行います。終了文字列を学習データに含めただけで、自然な会話能力が得られるわけではありません。


## Phase 38 — 専用EOSトークンと返答終了制御

- `<|end_turn|>` をTokenizer語彙の末尾へ専用IDとして追加。既存トークンIDは変わりません。
- CharacterTokenizer / BPETokenizerの両方でEOS文字列を1トークンとしてencode/decode。
- TokenizerのJSON形式にspecial_tokensを保存し、旧形式（special_tokensなし）も読み込み可能。
- 会話学習サンプルではassistant返答の終端をEOS ID 1個で教師データ化。
- `generate_text` と `ConversationSession.reply` はEOS IDが出た時点で返答を終了。
- `TransformerLanguageModel.resize_vocabulary(new_size)` で既存モデルにも語彙行を追加可能。既存の埋め込み・出力行は保持し、形状が変わるAdam状態は安全のためリセット。
- チェックポイント形式をv5へ更新。v1〜v4も読み込み対象として維持。

**既存モデルを会話学習へ移行する手順:** 先にTokenizerへEOSを登録し、`model.resize_vocabulary(tokenizer.vocabulary_size)` を実行してから新しいチェックポイントを保存します。学習済みのEOS出力行はランダム初期化なので、会話データで学習する必要があります。

**制限:** EOSは終了位置を制御する仕組みであり、返答内容の意味や正確さを改善するものではありません。EOSを学習していないモデルが自然に適切な位置でEOSを出すとは限りません。


## Phase 39 — 会話単位の分割と学習パイプライン

`src/origin/dialogue_pipeline.py` に、会話データを実際の学習へつなぐ処理を追加しました。

- `split_dialogues`: 会話全体を単位としてTrain / Validation / Testへ分割。同じ会話の別ターンが別splitへ混ざるデータ漏洩を防止し、seedで再現可能
- `split_dialogue_file`: JSONLを読み込んで同じ分割を実行
- `train_dialogues`: assistant返答トークンと専用EOSだけを学習対象にして学習。Validation Lossで品質ゲートを使い、Testは最後の評価だけに使用
- EOS登録後にTokenizerとモデルの語彙サイズを同期。既存トークン行は保持
- 学習会話数・各splitのターゲットトークン数・Test Lossをレポート
- `examples/dialogue_training_demo.py`: 小規模・CPUのみで動く実行例

### 使用例

```python
from src.origin import CharacterTokenizer, TransformerLanguageModel
from src.origin.dialogue_pipeline import split_dialogue_file, train_dialogues

splits = split_dialogue_file("dialogues.jsonl", seed=42)
training_text = [
    message["content"]
    for dialogue in splits["train"]
    for message in dialogue["messages"]
]
tokenizer = CharacterTokenizer(training_text + ["### ユーザー:\\n### ORIGIN:\\n"])
model = TransformerLanguageModel(
    tokenizer.vocabulary_size, context_size=64,
    model_dimension=8, num_heads=2,
)
result = train_dialogues(
    model, tokenizer, splits["train"], splits["validation"], splits["test"],
    epochs=5, batch_size=8,
)
print(result["test_metrics"])
```

### Windowsでの確認

```powershell
python -m unittest discover -s tests -v
python -m examples.dialogue_training_demo
```

### 注意点・制限

Tokenizerは必ずTrain会話だけから構築してください。このAPIはその前提を説明・支援しますが、TokenizerがValidation/Testの内容を事前に学習していないかまでは判定できません。データが少ない場合は各splitの件数が少なく、Test Lossも不安定です。Testは学習や採否判断に使いません。品質ゲートはValidationの次トークン損失だけで判断し、返答の意味・正確さ・自然さを保証しません。小さなデモでORIGINが実用的な会話AIになったことを意味しません。


## Phase 40 — UTF-8 Byte BPEと未知文字フォールバック

新しい `ByteBPETokenizer` を追加しました。従来のCharacterTokenizer / BPETokenizerはそのまま残し、既存チェックポイントのTokenizer IDを変更しません。

### 改善点
- UTF-8の全256バイトを基本語彙として持つため、学習コーパスに存在しない日本語・絵文字・異体字もUNKへ潰さず符号化
- 学習コーパス内で頻出するバイト列をBPEで結合し、繰り返しパターンのトークン数を削減
- `<|end_turn|>` などの特殊トークンを1 IDとして追加可能
- `to_dict` / `from_dict` による保存・復元
- 標準Pythonのみで動作し、外部Tokenizer・事前学習済みモデル不要

### 使用例

```python
from src.origin import ByteBPETokenizer, EOS_TOKEN

tokenizer = ByteBPETokenizer(
    ["ORIGINは日本語を学習します。", "日本語の文章を扱います。"],
    vocab_size=320,
    min_frequency=2,
)
tokenizer.add_special_tokens([EOS_TOKEN])
encoded = tokenizer.encode("未学習の文字🧠も扱えます。" + EOS_TOKEN)
print(tokenizer.decode(encoded))
```

### Windowsでの確認

```powershell
python -m unittest discover -s tests -v
python -m examples.byte_bpe_demo
```

### 使い分けと制限
- 従来の `BPETokenizer` はUnicode文字単位のBPEで、既存プロジェクトとの互換性を維持します。
- `ByteBPETokenizer` はUTF-8バイト単位なので、未知のUnicode文字も可逆に扱えます。ただし、学習コーパスにない文字列は基本的に複数バイトトークンへ分かれ、必ずしも短くなりません。
- Byte BPEの基本語彙はUNK 1個と256バイトで構成されるため、`vocab_size` は257以上が必要です。
- Unicode正規化は自動実行しません。入力文字列を勝手に変えず、元の文字列を復元する設計です。
- バイトを扱えることは、日本語の意味を理解できることを意味しません。自然な文章生成には、十分な日本語コーパスでの学習が引き続き必要です。


## Phase 41 — 日本語コーパス取り込み基盤

`src/origin/corpus_ingestion.py` に、文章ファイルを学習用データへ整理するストリーミング取り込み機能を追加しました。

- フォルダ内の `.txt` / `.jsonl` を再帰的に検索
- TXTは空行区切りの段落、JSONLは文字列または `text` / `document` フィールドを文書として読み込み
- UTF-8で読み込み、制御文字の整理、短すぎる文書・長すぎる文書・置換文字・極端に単調な文書を除外
- SHA-256ハッシュで重複文書を検出し、本文全体ではなくハッシュを保持
- seedで再現可能なTrain / Validation / Test分割
- `train.jsonl` / `validation.jsonl` / `test.jsonl` と `corpus_report.json` を出力
- TXTの段落は同一ファイルを一つの出典グループとして扱い、JSONLは `group_id` / `source` がある場合はその値で関連レコードをまとめる
- JSONLに出典情報がない行は独立文書として扱い、データセットを一つのファイルに格納した場合も行単位で分割可能
- 最初の3つの採用済み出典グループをTrain / Validation / Testへ1つずつ割り当て、グループ数が不足する場合は不足splitを明示
- 出典グループはSHA-256で記録し、元のgroup_idなどの値を成果物へ直接保存しない
- 監査では文書の完全一致に加え、同じ出典グループが複数splitに混在していないかを検証
- 各splitのSHA-256・バイト数・JSONLレコード数をレポートへ記録し、`verify_corpus_artifacts` で改変・欠損を検証
- 重複索引・出典グループ索引は一時SQLiteへ保存し、コーパス全体を一括でメモリに読み込まない

### Windowsでの実行

```powershell
python -m unittest discover -s tests -v
python -m examples.corpus_ingestion_demo
```

データ準備の例：

```python
from src.origin import ingest_corpus

report = ingest_corpus(
    ["C:/ORIGIN/corpus"],
    "data/prepared",
    min_characters=20,
    max_characters=100000,
    seed=42,
)
print(report["counts"])
print(report["source_group_counts"])

from src.origin import verify_corpus_artifacts
print(verify_corpus_artifacts(report))
```

**重要:** Tokenizerは必ず `train.jsonl` の文章だけで構築してください。Validation / Testの文章をTokenizerの学習に混ぜると評価データの情報漏洩になります。

### 制限

この段階はデータを整理・分割する基盤であり、巨大な文章データを自動で集める機能ではありません。フィルターは単純なルールで、事実性・安全性・著作権・文章の意味的な有用性を判定しません。出典メタデータがないJSONL行は独立文書として扱うため、実際には同じ元文書から派生した行であれば `group_id` または `source` を設定してください。正規化後の完全一致と明示された出典IDは検出しますが、言い換え・意味的重複・関連トピックのリークまでは検出しません。split割当ては出典グループ単位でseedにより再現可能ですが、文書件数やカテゴリで層化されません。独立した出典グループが3つ未満の場合はValidation / Testが不足し、レポートに示されます。

## ORIGIN お試しチャットアプリ

\`examples/origin_chat_app.py\` に、Python標準のTkinterで動く簡易デスクトップチャットを追加しました。外部AI APIや外部の学習済みモデルは呼び出しません。読み込むのはORIGIN自身のチェックポイントです。

### 起動方法（Windows）

\`\`\`powershell
python -m examples.origin_chat_app
\`\`\`

画面の「モデルを開く」からORIGINのチェックポイントJSONを選択してください。パスを指定して直接起動することもできます。

\`\`\`powershell
python -m examples.origin_chat_app --checkpoint checkpoints/origin.json
\`\`\`

- 日本語で質問して送信
- ORIGINの生成結果を画面に表示
- 会話履歴を \`data/origin_chat_history.json\` に保存
- 会話履歴のリセット
- 生成処理はバックグラウンドスレッドで実行し、画面操作の停止を抑制

**注意:** チェックポイントがまだない場合は、先にORIGINを学習して保存する必要があります。Phase 35〜40の小規模デモ用モデルは会話能力の評価に十分な学習をしていないため、返答が文字の羅列や不自然な文章になる可能性があります。このアプリは現在の実力を確認するためのテスト画面であり、会話品質を保証するものではありません。Tkinterの画面表示はWindows上で実際に起動して確認する必要があります。


## Phase 42 — 会話データからチェックポイントまでの一括学習

`src/origin/dialogue_workflow.py` の `train_dialogue_file()` を追加しました。ユーザーが用意した会話JSONLから、分割・Tokenizer作成・モデル初期化・学習・評価・チェックポイント保存までを一度に実行できます。

- 会話単位でTrain / Validation / Testへ分割してからTokenizerを構築
- ByteBPETokenizerはTrain会話だけで学習し、検証・テストの情報漏洩を防止
- EOS登録、モデル語彙の拡張、assistant返答だけの学習を既存パイプラインに接続
- Validation Lossの品質ゲートと、最後に一度だけ行うTest評価
- 学習済みチェックポイントと評価レポートを出力

### Windowsでの実行

```powershell
python -m examples.dialogue_workflow_demo
```

検証結果の `valid` が `True` なら、Train / Validation / Testの3ファイルがレポート作成時のSHA-256・サイズ・レコード数と一致しています。

実データで使う場合は、各会話を次のJSONL形式で保存してください（1行につき1会話）。

```json
{"messages":[{"role":"user","content":"こんにちは。"},{"role":"assistant","content":"こんにちは。今日は何を話しましょうか？"}]}
```

```python
from src.origin import train_dialogue_file

report = train_dialogue_file(
    "data/my_dialogues.jsonl",
    "checkpoints/origin_dialogue.json",
    vocab_size=512,
    context_size=128,
    model_dimension=32,
    num_heads=4,
    num_layers=2,
    epochs=2,
    batch_size=8,
)
print(report["training"]["test_metrics"])
```

小さな設定から始めてください。会話数・モデルサイズ・学習時間を増やす前に、Validation Lossと生成結果を確認します。データは自分で作成したもの、または学習利用の許諾があるものを使ってください。品質ゲートは次トークン損失の比較であり、返答の正確さ・自然さを保証しません。


## ORIGIN iOS ネイティブアプリ（初期段階）

`ios/ORIGIN.xcodeproj` にSwiftUIのネイティブiOSアプリプロジェクトを追加しました。

- iOS 17以降を対象
- ネイティブのチャット画面、入力欄、会話バブル
- ファイルアプリからORIGIN JSONチェックポイントを読み込む
- チェックポイント形式・語彙数・Context長・モデル次元・Tokenizer種別を表示できる基盤
- WebView・外部AI API・外部の学習済みモデルは使用しない
- GitHub ActionsでiOS Simulator向けの署名なしビルドを実行

### Xcodeで開く

`ios/ORIGIN.xcodeproj` をXcodeで開き、Team / Signingを自分のApple Developer設定に合わせてください。Bundle Identifierは `com.rihiii.origin` です。署名はこのプロジェクトでは設定していません。

### 現在の重要な制限

**この段階のiOSアプリは、チャットUIとチェックポイント情報の読み込みまでです。iOS上でのTransformer推論はまだ実装されていません。** メッセージを送ると推論エンジン未移植であることを案内します。Python版チェックポイントを読み込めることと、iPhone上で回答生成できることは別です。

次段階では、Python版のTransformer（Embedding / Causal Attention / LayerNorm / FFN / ByteBPE / EOS / sampling）をSwiftとAccelerate等で移植し、Python版との数値一致テストを作ってから実際の回答生成を有効化します。Simulatorビルド成功は実機動作や署名済みIPAの完成を意味しません。


## Phase 43 — iOS端末内のORIGIN推論エンジン（初期移植）

`ios/ORIGIN/ORIGINRuntime.swift` を追加し、Python版のByte BPE + Transformer推論をSwiftへ移植しました。

### 実装内容

- ORIGIN checkpoint JSONの読み込みとモデル重み形状の検証
- ByteBPETokenizerのUTF-8バイト符号化、学習済みmerge適用、特殊トークン/EOS、デコード
- Python版と同じSin/Cos位置エンコーディング
- Causal Multi-Head Self-Attention（未来位置を参照しないマスク）
- 残差接続、Layer Normalization（epsilon=1e-5）
- ReLU Feed Forward Network
- 出力Softmax相当のlogit最大値によるGreedy生成
- EOSで生成終了
- チャット画面から推論をバックグラウンド実行し、結果を表示
- 推論はiPhone内で完結し、外部AI APIを呼び出さない

### 対応チェックポイント

現時点では、Phase 40以降の `byte_bpe` Tokenizerを含むVersion 5形式を対象とします。Character / codepoint BPE Tokenizerや旧形式は明示的に未対応です。学習時と同じ会話形式でプロンプトを構築します。

### 注意事項

これは初期移植です。iOS上の推論実行・Swiftコンパイル・Pythonとの数値一致はGitHub Actionsの結果を確認中です。数値演算の順序や浮動小数点差により完全一致しない可能性があるため、次の作業では固定チェックポイントを使ったPython / Swiftのtokenizer・logit比較テストを追加します。大きなモデルではJSON読み込み時のメモリ消費や生成速度も測定が必要です。

**重要:** iOSアプリがByte BPE以外のチェックポイントを読み込めない場合は、Python側でByteBPETokenizerを使用して学習・保存してください。署名はXcode側で利用者自身のApple Developer設定を行ってください。


## Held-out dialogue evaluation

A saved checkpoint can be evaluated against a **separate held-out JSONL dataset**. This reports teacher-forced next-token loss/accuracy and character n-gram overlap diagnostics for generated answers. The lexical metrics are not measures of factuality, semantic correctness, helpfulness, or safety.

```powershell
python -m examples.evaluate_origin --checkpoint checkpoints/origin_dialogue.json --dialogues data/heldout_dialogues.jsonl --output reports/origin_evaluation.json
```

Keep the held-out file separate from training and validation data. Do not tune training settings against the held-out test set; use a validation set for model selection and reserve the held-out set for final evaluation. The evaluator does not update model weights.


## Audit dialogue data before training

Before training on a dialogue JSONL file, run the structural audit:

```powershell
python -m examples.audit_origin_dialogues --input data/dialogues.jsonl --output reports/dialogue_audit.json
```

The report includes dialogue/message counts, average lengths, exact duplicate conversations, and unusually short or long messages. These checks are only preparation signals; they cannot verify facts, meaning, safety, consent, or copyright. Review the dataset manually and remove private information and secrets before training. The audit does not modify the source dataset.


## Compare tokenizer efficiency on held-out Japanese text

ORIGIN already uses byte-level BPE in its corpus and dialogue training workflows. This analysis tool compares character, Unicode BPE, and byte-level BPE using a training-only fit and a held-out document split:

```powershell
python -m examples.analyze_origin_tokenizer --corpus-dir data/corpus --vocab-size 512
```

The JSON report includes tokens per character, UTF-8 bytes per token, token reduction versus raw UTF-8 bytes, unknown-token rate, and exact round-trip rate. The default output is `reports/tokenizer_analysis.json`; use `--output -` to print JSON only.

This is a tokenizer diagnostic, not model training or a language-quality benchmark. It does not change weights or checkpoints. A good compression score does not prove better Japanese understanding; use the held-out result alongside model loss and human review of generated answers.


## Dialogue context-window coverage report

The end-to-end dialogue trainer now includes `training_context_analysis` in its returned report. It measures the latest user prompt's token count (mean / p50 / p90 / p95 / max) and how much of that prompt remains visible after earlier conversation history is truncated to the configured `context_size`.

Use the report to choose a context window based on your actual training conversations instead of guessing. If `fully_visible_rate` is low, increase `context_size` (while accounting for the extra CPU and memory cost) or review unusually long prompts. This is a visibility diagnostic only; it does not measure comprehension or answer quality.

The standalone function is also available:

```python
from src.origin import analyze_dialogue_context_coverage
```


## Repetition-aware generation

The Transformer generator now supports an optional repetition penalty. It reduces the sampling probability of token IDs that appeared in the most recent generated-token window. The default settings preserve the previous behavior.

```python
from src.origin import generate_text

answer = generate_text(
    model,
    tokenizer,
    "### ユーザー:\\nこんにちは。\\n### ORIGIN:\\n",
    max_new_tokens=80,
    temperature=0.7,
    top_k=40,
    repetition_penalty=1.15,
    repetition_window=32,
)
```

The same `repetition_penalty` and `repetition_window` options are available on `TransformerLanguageModel.generate` and `ConversationSession.reply`. A penalty of 1.0 disables the adjustment; the window counts generated tokens, not characters. Excessive penalties can make answers unnatural or prevent useful repeated words. This is a decoding control, not a substitute for better training data or model quality.


## UTF-8-safe ByteBPE generation

`ByteBPETokenizer` now exposes the byte sequence represented by each ordinary token. `generate_text()` and `ConversationSession.reply()` detect this metadata and enable UTF-8-constrained decoding automatically when the tokenizer is ByteBPE.

- Candidate tokens that would create an invalid UTF-8 sequence are filtered before greedy or sampled selection.
- EOS is allowed only at a UTF-8 character boundary.
- The decoder looks ahead at the remaining token budget, avoiding a multi-byte character start that cannot be completed before generation ends.
- The final generated token must leave a complete UTF-8 sequence; incomplete trailing characters are not returned.
- CharacterTokenizer and Unicode BPETokenizer keep their existing generation path.

This prevents malformed byte sequences from being emitted by the ByteBPE decoder. It does **not** make the generated Japanese meaningful or grammatically correct, and it does not improve model weights. UTF-8 safety is a decoding-integrity guarantee, not a language-quality guarantee.


## Compare Japanese generation settings on held-out dialogues

Use the generation benchmark to run the same held-out prompts through greedy, balanced, and creative decoding profiles:

```powershell
python -m examples.benchmark_origin_generation --checkpoint checkpoints/origin_dialogue.json --dialogues data/heldout_dialogues.jsonl --output reports/generation_benchmark.json
```

The report stores each prompt, reference answer, generated answer, per-example metrics, profile averages, and elapsed generation time. It records output length, distinct-1/2/3, repetition rates, replacement-character rate, longest repeated character run, and character n-gram F1 against the reference. Use the same checkpoint, held-out dataset, and machine when comparing profiles.

The benchmark does not train or modify model weights. Character n-gram F1 is only a surface-overlap diagnostic; the other automatic metrics are also proxies. They cannot reliably judge semantic relevance, factuality, grammar, helpfulness, or safety. Review the generated examples manually before choosing a profile. Keep the held-out dataset separate from training and validation data.


## Prepare and audit a Japanese text corpus

Place UTF-8 `.txt` or `.jsonl` files whose usage rights have been checked under `data/corpus/` (see `data/corpus/README.md`). Prepare deduplicated splits:

```powershell
python -m examples.prepare_origin_corpus data/corpus --output-dir data/processed --seed 42
python -m examples.audit_origin_corpus --split-dir data/processed --report reports/corpus_audit.json
```

The preparation step writes `train.jsonl`, `validation.jsonl`, `test.jsonl`, and a corpus report. The audit checks missing/empty splits, malformed records, invalid characters, exact duplicate documents across splits, and descriptive Japanese-script counts. A clean audit is only a technical preflight: it does not establish licensing, consent, privacy, factual accuracy, safety, Japanese fluency, or absence of paraphrase/source leakage. Human review and source records remain required.

**Data separation:** fit the tokenizer and train model weights using `train.jsonl` only. Use `validation.jsonl` for model selection. Do not train on `test.jsonl`; reserve it for the final evaluation.


## ORIGINの実データ学習パイプライン

準備済みJSONLコーパスを再分割せずに学習へ渡し、validation lossで最良チェックポイントを選び、最後にtest splitを一度だけ評価する手順を追加しました。Windowsでのコマンドと評価上の注意は [docs/ORIGIN_TRAINING_PIPELINE.md](docs/ORIGIN_TRAINING_PIPELINE.md) を参照してください。


## Phase 44 — 保存済み会話分割とassistant-only SFTの実運用化

会話データの分割と学習を、別々の再現可能な工程として実行できるようにしました。

- prepare_origin_dialogues が会話単位でTrain / Validation / Testへ分割し、3つのJSONLファイルとして保存
- 分割ファイルの欠落・空データ・不正な会話・完全一致のsplit間重複を監査
- train_origin_sft が保存済みsplitを再分割せずに読み込み、TrainだけでByteBPE Tokenizerを構築
- User/Systemメッセージを文脈に残し、Assistant回答トークンとEOSだけを学習ターゲットにする既存SFT経路へ接続
- Validation品質ゲートで更新候補を採否判定し、Testは学習後の最終評価だけに使用
- 学習設定、分割監査、Context coverage、Assistant target数、Test loss/accuracyをJSONレポートへ保存
- 品質ゲートが更新を拒否した場合も、元のBaseline checkpointを残し、レポートに明記

### Windowsでの実行

    python -m examples.prepare_origin_dialogues data/my_dialogues.jsonl --output-dir data/dialogues/processed --seed 42
    python -m examples.train_origin_sft --split-dir data/dialogues/processed --checkpoint checkpoints/origin-sft.json --report reports/dialogue_sft_run.json
    python -m unittest discover -s tests -v

入力形式・実行オプション・評価上の注意は [docs/ORIGIN_DIALOGUE_SFT.md](docs/ORIGIN_DIALOGUE_SFT.md) を参照してください。

**重要:** この実装は会話学習の経路を整えたものであり、日本語能力の向上を証明するものではありません。実データでの学習、生成回答の人手評価、独立した未使用データでの比較が必要です。


## Phase 45 — 継続学習・実験追跡・生成品質ベンチマーク

前回追加した会話SFT経路を、継続的に改善できる実験ワークフローへ拡張しました。

- --resume-from で既存checkpointから継続学習。モデル重みだけでなくAdam状態とモデル乱数状態も復元
- Train splitからTokenizerを再構築し、保存済みTokenizerの完全一致（語彙・merge規則・特殊トークン）を確認。不一致なら学習開始前に停止
- EOSをモデル作成前に登録し、初回学習時の不要な語彙リサイズとAdam状態リセットを回避
- Validation品質ゲートで候補を採否判定し、拒否時は開始時のcheckpointを維持
- Train / Validation / TestのSHA-256と学習文書のハッシュのみをJSONL監査ログに保存。会話本文は監査ログへ複製しない
- examples/benchmark_origin_generation.py で同じ未使用プロンプトに対してGreedy / Balanced / Creativeの生成設定を比較
- GitHub Actionsに継続学習・ベンチマーク関連CLIの構文検査を追加

### 継続学習

    python -m examples.train_origin_sft --split-dir data/dialogues/processed --checkpoint checkpoints/origin-sft-v2.json --resume-from checkpoints/origin-sft.json --report reports/dialogue_sft_resume.json --epochs 2

### 生成品質の比較

    python -m examples.benchmark_origin_generation --checkpoint checkpoints/origin-sft-v2.json --dialogues data/dialogues/processed/test.jsonl --output reports/generation_benchmark.json

詳細は [docs/ORIGIN_DIALOGUE_SFT.md](docs/ORIGIN_DIALOGUE_SFT.md) を参照してください。

**注意:** 継続学習を可能にしたことと、日本語能力が向上したことは別です。実データで学習し、同じ未使用評価データと人手レビューで比較して初めて性能改善を判断できます。


## Phase 46 — PC/GPU診断とモデル規模見積もり

Windows PCでORIGINを学習する前に、実行環境とモデル規模を確認できる診断CLIを追加しました。

- OS、CPU、論理コア数、Python、物理メモリ容量を取得
- NVIDIA GPUがある場合は nvidia-smi から名前・VRAM・Compute Capabilityを取得
- PyTorchが既にインストールされている場合だけ、CUDA利用可否・GPU名・BF16対応を追加確認（依存追加やインストールは行わない）
- 語彙数、Context長、モデル次元、Head数、Layer数からパラメータ数を算出
- FP32重み容量とAdamの重み＋一次/二次モーメント容量を理論値として見積もり
- 現行ORIGINが純Python実装であり、GPUが検出されてもGPU学習には対応していないことを明示

### Windowsでの実行

    python -m examples.inspect_origin_hardware
    python -m examples.inspect_origin_hardware --vocab-size 512 --context-size 128 --model-dimension 32 --heads 4 --layers 2 --batch-size 8 --output reports/hardware.json

見積もりは数値配列の理論的な下限です。Pythonオブジェクト、勾配、Activation、データセット、一時バッファのメモリは含まれません。実際の必要メモリや学習速度を保証するものではありません。

**次の大きな工程:** この診断結果を使い、実機に合うPyTorchベースの高速学習バックエンドを別実装として追加し、現行純Python版との数値・品質比較を行います。現行版を壊さず切り替え可能にする方針です。


## Phase 47 — Optional PyTorch/CUDA会話学習バックエンド

既存の純Pythonモデルを残したまま、PyTorchによる別系統のDecoder-only Transformerを追加しました。

- 既存ByteBPE Tokenizer、保存済みTrain/Validation/Test分割、assistant-only sample builderを再利用
- User/Systemメッセージは文脈、Assistant回答とEOSだけを学習ターゲットとして維持
- PyTorch TransformerEncoder、因果Attention mask、AdamW、勾配クリッピング、ミニバッチ学習
- `--device auto|cpu|cuda|cuda:0` で実行先を選択
- Validation lossで最良重みを保存し、Test splitは最後に一度だけ評価
- Tokenizer/モデル構成が一致する場合のcheckpoint再開、AdamW状態・乱数状態の保存
- 既存JSON checkpointとは別の `.pt` 形式。元の純Pythonモデルとの互換性はありません
- PyTorchは任意依存。通常のORIGIN環境へ勝手にインストールされません

### Windows

PyTorchはPCのPython・GPUドライバーに合う公式インストール手順で導入してください。その後：

    # Install the PyTorch command selected at https://pytorch.org/get-started/locally/
    python -m examples.train_origin_torch_sft --split-dir data/dialogues/processed --checkpoint checkpoints/origin-torch-sft.pt --device auto

詳細：[docs/ORIGIN_TORCH_BACKEND.md](docs/ORIGIN_TORCH_BACKEND.md)

**制限:** 初版はサンプルをホストRAM上のTensorへ展開します。巨大コーパス向けストリーミング、混合精度、分散学習、勾配蓄積、LR schedulerは未実装です。GPU速度・必要VRAMは実機とPyTorchビルドで変わります。学習を実行した事実や日本語品質の向上を示すものではありません。


## Phase 48 — PyTorch勾配蓄積のサンプル単位補正

PyTorch SFTバックエンドの勾配蓄積を修正しました。最終ミニバッチのサイズが通常バッチより小さい場合でも、各サンプルが等しい重みで損失に寄与するように、実際のサンプル数で損失を重み付けします。

- 不完全な最終ミニバッチを含む勾配蓄積をサンプル数ベースで補正
- 同じ初期seed・同じデータで、勾配蓄積と通常の大きなバッチの更新結果を比較する回帰テストを追加
- 既存の純Pythonモデル、PyTorch checkpoint形式、API契約は変更しない

## Phase 49 — Swift iOSアプリとPython ORIGIN APIの接続

iOSアプリのチャット経路を、端末内のローカル推論からPython ORIGIN APIへのリモート推論へ切り替えました。SwiftはネイティブUIとAPIクライアントを担当し、モデル重み・Tokenizer・推論エンジンはPythonサーバー側で管理します。

- `ios/ORIGIN/ORIGINAPIClient.swift`: HTTPS対応の非同期APIクライアント
- `POST /v1/chat/completions` に会話履歴を送信し、ORIGINの応答を受信
- APIキーはiOS Keychainに保存し、ソースコードやUserDefaultsへ保存しない
- APIサーバーURLはアプリ設定から変更可能
- API未設定時は設定画面を案内し、ローカルチェックポイントをサーバー推論と誤認させない
- 既存Python APIのBearer認証・レート制限・使用量記録・管理者キー発行を利用
- Xcodeプロジェクトへ新しいSwiftファイルを登録

### APIサーバーの準備

起動方法、チェックポイント指定、管理者キーからiOS用APIキーを発行する手順、HTTPS運用上の注意は [docs/ORIGIN_API.md](docs/ORIGIN_API.md) を参照してください。

**現在の制限:** iOSクライアントは非ストリーミングJSON応答を使用します。公開HTTPSサーバーのデプロイ、実際のチェックポイント配置、実機からの接続確認はサーバー環境が必要です。GitHub ActionsのiOSビルド成功だけでは公開APIの稼働を意味しません。次段階ではストリーミング応答、API接続テスト、実機通信確認を追加します。


## ORIGIN会話エンジン — 基本会話プロンプト

既存の `ConversationSession` に、一般的な会話を目的とした既定のシステム指示を追加しました。挨拶・雑談・質問・相談・学習支援に対応する方針、分からないことを断定しない方針、会話履歴を参照する方針をモデル入力へ含めます。

```python
from src.origin import ConversationSession

chat = ConversationSession(model, tokenizer, history_path="data/chat/history.json")
result = chat.reply("こんにちは！", max_new_tokens=120)
print(result["answer"])
```

独自の振る舞いは `system_prompt="..."` で指定できます。会話履歴は従来どおり保存・再読み込みされます。

**重要な制約:** システム指示を入力に追加することは、会話能力そのものを学習済みにすることではありません。返答品質はロードしたチェックポイントと学習データに依存します。自然な雑談や幅広い質問への対応には、良質で多様な対話データによる学習と、未学習の会話を使った評価が引き続き必要です。


## ORIGIN会話・Architectルーティング

`route_request` はユーザーの発言を通常会話とプログラミング依頼に分類する、軽量で決定的な入口です。

```python
from src.origin import route_request

print(route_request("こんにちは"))
# target: conversation
print(route_request("Pythonで電卓を作って"))
# target: architect, language: python
```

- 挨拶・雑談・一般知識の質問は `conversation` へ
- 明確なコード作成・修正・レビュー依頼は `architect` へ
- Python / Java / C# / C++ を明示した場合は言語候補も返す
- 判定理由とconfidenceを返し、言語名が出ただけの質問をコード依頼と誤認しない

**制約:** 現段階はキーワードと規則によるルーティング判定です。自然言語の意味を完全に理解する分類器ではなく、Architectや会話モデルを実際に呼び出す統合ディスパッチャーでもありません。誤判定を避けるため、実際の実行経路への接続前に評価データを増やします。


## ORIGIN統合ディスパッチャー — 会話とArchitectの共有履歴

`OriginAssistant` は通常会話とプログラミング依頼を振り分け、同じ `ConversationSession` の履歴を共有します。Architectのモデル生成は `create_architect_handler` で既存モデルへ接続し、必要に応じてホスト側から独自ハンドラーも注入できます。

```python
from src.origin import (
    ConversationSession, OriginAssistant, create_architect_handler,
)

chat = ConversationSession(model, tokenizer, history_path="data/chat/history.json")
architect = create_architect_handler(model, tokenizer, max_new_tokens=512)
assistant = OriginAssistant(chat, architect_handler=architect)

result = assistant.handle("Pythonで関数を作って")
print(result["mode"], result["answer"])
print(result["execution_status"])  # "not_run"
```

- 通常会話は既存の `ConversationSession.reply` を利用
- コード依頼はArchitectハンドラーへ言語候補と共有履歴を渡す
- Architectが返した回答も同じ会話履歴へ保存
- ハンドラー未接続時は未接続状態を明示し、架空のコード回答を作らない
- 会話履歴の消去は `assistant.clear_history()` で両方に共通して反映

**接続上の境界:** 標準ハンドラーは既存モデルでコードを生成しますが、生成コードを自動コンパイル・実行・テストするものではありません。実行検証には `polyglot_runner` のDockerサンドボックスと、テストハーネスを用意した `architect_repair` を別途接続する必要があります。結果には `execution_status: not_run` を明示します。


## Architectの複数ファイル生成・自動検証・修正ループ

\`create_verified_architect_handler\` を追加し、Architectを既存のDocker実行基盤と修正ループへ接続しました。

```python
from src.origin import (
    ConversationSession,
    OriginAssistant,
    create_verified_architect_handler,
)

def trusted_task_provider(message, *, language, history):
    # ホスト側が管理するテストを返す。モデルにテストを作らせない。
    return {
        "id": "user-task-001",
        "language": language or "python",
        "prompt": message,
        "tests": TRUSTED_TEST_HARNESS,
    }

verified_architect = create_verified_architect_handler(
    model,
    tokenizer,
    task_provider=trusted_task_provider,
    max_repair_attempts=2,
)
assistant = OriginAssistant(chat, architect_handler=verified_architect)
result = assistant.handle("Pythonで計算モジュールを作って")
print(result["execution_status"], result["verified"])
```

- Python / Java / C# / C++ の複数ファイルプロジェクトをJSON形式で生成
- テストハーネスはホスト側のtask_providerからのみ受け取り、モデル生成物による自己採点を防止
- 既存のDockerサンドボックスでコンパイル・実行・テスト（ネットワーク無効、read-only root filesystem、CPU/メモリ制限）
- 通常のコンパイル・テスト失敗に限り、テストソースを見せず安全な診断情報をArchitectへ返して最大指定回数まで修正
- Docker未導入、タイムアウト、リソース制限では修正を停止し、未検証状態を明示
- 結果には生成ファイル、検証状態、修正回数、試行履歴を含める

**重要:** 検証の信頼性はホストが用意するテストの品質に依存します。テスト合格は、そのテスト範囲での動作確認であり、全要件・セキュリティ・未知の入力に対する正しさを保証しません。実際のDocker実行はDockerが利用できるホストで行う必要があります。GitHub Actionsのテストでは、サンドボックス処理をモックして統合経路を検証します。


## Phase 26 — Evidence-driven Reasoning Engine

ORIGINに、計画・複数案生成・評価・限定的な再試行を統合するReasoning Engineを追加しました。

### 推論サイクル
1. Plannerが目的、制約、不明点、受け入れ条件、実行手順を構造化
2. Solverが異なるアプローチの候補を複数生成
3. Evaluatorが各候補を評価し、スコア・証拠・問題点を返す
4. 合格候補がなければ、評価で得た具体的な問題点を次の試行へ渡す
5. 上限回数に達した場合は未検証として返し、成功を装わない

### API例
```python
from src.origin import ReasoningEngine

engine = ReasoningEngine(
    planner=my_planner,
    solver=my_solver,
    evaluator=my_evaluator,
    max_attempts=2,
    candidate_count=2,
)
result = engine.solve("Implement a robust parser")
print(result["status"], result["answer"])
```

### 重要な設計上の制限
- Planner / Solver / Evaluatorは注入式です。この追加だけでモデル自体の推論能力や重みが向上するわけではありません。
- Evaluatorは可能な限りテスト、実行結果、計算などの独立した証拠を使ってください。
- 評価が弱い場合、acceptedもその評価器の範囲内での合格にすぎません。
- decision_traceは候補・評価・証拠・問題点の要約であり、内部思考の逐語記録ではありません。
- 試行回数と候補数には上限を設け、無制限ループを防止します。


## Phase 27 — Reasoning Engine × Architect

`create_reasoning_architect_handler` connects the model-backed Architect to the bounded Reasoning Engine.

- The model first returns a structured plan: objective, constraints, unknowns, acceptance criteria, and steps.
- Architect generates multiple candidates using different implementation approaches.
- Each candidate is checked against the host-provided trusted test harness through the configured evaluator (Docker polyglot sandbox by default).
- Failed candidates receive concrete diagnostics as feedback for the next bounded attempt.
- Infrastructure failures such as unavailable sandbox or resource-limit/timeout stop further candidate generation rather than trying to bypass controls.
- The selected project, verification status, and concise decision trace are returned to the caller.

Example:
```python
from src.origin import create_reasoning_architect_handler

handler = create_reasoning_architect_handler(
    model, tokenizer, task_provider=trusted_task_provider,
    max_attempts=2, candidate_count=2,
)
```

The task provider must supply trusted tests. Passing those tests does not prove correctness outside their coverage. The planner and candidate quality remain dependent on the underlying model; this integration adds an inference-time workflow, not automatic model-weight learning.

## Phase 28 — 深い推論能力の測定基盤

Reasoning Engine / Architectの改善を、印象や「賢さ%」ではなく、同一問題セットで再現可能に比較するための推論ベンチマークを追加しました。

### 実装内容
- 数学・論理・制約処理・計画・複数段階問題を扱うJSONL形式の推論タスク
- ソルバーには問題文・分類・難易度だけを渡し、正解と許容解は評価側に隔離
- 正規化した最終回答の完全一致による保守的な採点
- カテゴリ別・難易度別の正答率、失敗内容、生成例外を記録
- タスクセット・生成回答・チェックポイントのSHA-256を保存
- 同一タスクセット・同一splitでのbaseline / candidate比較
- 検証用ベンチマークの実行コマンド

### 実行方法

~~~powershell
python -m examples.benchmark_origin_reasoning --checkpoint checkpoints/origin.pt --tasks data/reasoning_tasks/validation.jsonl --split validation --device cpu
~~~

### 評価上の注意
- 初期タスクセットは開発用の小規模なvalidationセットです。大規模で独立した評価セットではありません。
- 完全一致方式は言い換えを正解扱いしないため、意味的に正しい回答でも不正解になる場合があります。
- 最終回答の採点であり、内部の思考過程や証明の正当性を直接評価するものではありません。
- このベンチマークは推論能力を測る道具であり、実行するだけでモデルの重みや能力が向上するわけではありません。
- 最終testセットはモデル選定に使わず、候補を固定してから一度だけ評価する運用を推奨します。


## Phase 29 — 推論チェックポイントの品質ゲート

Phase 28の推論ベンチマークを、学習候補の採用判断へ接続する品質ゲートを追加しました。

- Baseline / Candidateの両方が同一の凍結タスクセット・Validation splitで完走していることを要求
- チェックポイントのSHA-256が両方に記録され、異なることを要求
- 最低評価タスク数（既定20問）を満たさない小規模セットでは採用不可
- 正答率の最低改善幅（既定1ポイント）と、許容する回帰タスク数（既定0問）を設定可能
- 改善・回帰したタスクIDと却下理由をJSON互換の判定レポートへ出力
- Test splitをモデル選定へ流用しないよう、Testでの採用判定を拒否

### 使用例

```python
from src.origin import evaluate_reasoning_checkpoint_promotion

decision = evaluate_reasoning_checkpoint_promotion(
    baseline_report,
    candidate_report,
    minimum_improvement=0.01,
    maximum_regressions=0,
    minimum_tasks=20,
)
print(decision["decision"], decision["reasons"])
```

このゲートはチェックポイントを自動配備・上書きしません。採用候補として適格かを判定するだけです。実際のリリース前には、候補を固定した後の独立Test評価、人手レビュー、モデルが記録されたチェックポイントを実際にロードしたことの確認が必要です。現在のベンチマークは最終回答の完全一致採点であり、証明の妥当性や一般的な推論能力を保証しません。


## Phase 30 — 推論失敗の人手レビュー付き改善データ化

ベンチマークで失敗した問題を、学習に使う前のレビューキューへ変換する仕組みを追加しました。

### データの流れ
1. 完走した推論ベンチマークと、同じハッシュのタスクデータを入力する。
2. 不正解タスクだけを `pending_review` として抽出する。
3. モデルの誤答は原因調査用の記録に限定し、学習ターゲットには採用しない。
4. 人間のレビュアーが正解と根拠を確認して承認する。
5. 承認済みの記録だけをJSONLへ書き出す。

### 使用例
```python
from src.origin import (
    build_reasoning_review_queue,
    approve_reasoning_feedback_item,
    write_approved_reasoning_feedback,
)

queue = build_reasoning_review_queue(benchmark_report, frozen_tasks)
approved = approve_reasoning_feedback_item(
    queue["items"][0],
    reviewer="human-reviewer",
    verified_answer="42",
    evidence="Independently recalculated and checked against the source.",
)
write_approved_reasoning_feedback(
    [*queue["items"][1:], approved],
    "data/reasoning_tasks/reviewed_feedback.jsonl",
)
```

### 安全上の制約
- ベンチマークが不完全な場合、レビューキューを作成しません。
- 問題セットのハッシュが一致しない場合、作成を拒否します。
- レビュアー名・十分な長さの根拠・信頼済み参照回答との一致がなければ承認できません。
- 未承認アイテムは学習用JSONLに出力されません。
- 出力データにはモデルの誤答を正解ターゲットとして含めません。
- この段階では学習処理を自動実行しません。承認済みデータを既存の学習パイプラインへ接続する前に、重複・分割漏洩・データ品質の追加監査が必要です。

## Phase 31 — 人手レビュー済み推論データの監査・学習形式変換

Phase 30で承認された推論フィードバックを、既存の会話SFT形式へ変換する専用アダプターを追加しました。

- 承認済みJSONLのID、レビュー担当者、根拠、元タスクID、元タスクセットSHA-256を検証
- 同じフィードバックID、正規化後に同一の問題文、同一問題文に対する異なる正解を拒否
- 既存ベンチマークのValidation/Test問題文をprotected_promptsとして渡すと、完全一致する問題文の混入を拒否
- 新規のuser / assistant会話だけを生成し、model_answerや未知の追加フィールドを学習データへコピーしない
- 既存のprepare_dialogue_splitsを利用し、会話単位でTrain / Validation / Testへ分割
- 生成後に既存のaudit_prepared_dialoguesで重複・split間漏洩を監査

### 使用例

```python
from src.origin import (
    load_approved_feedback_jsonl,
    prepare_reasoning_feedback_dialogues,
)

approved = load_approved_feedback_jsonl(
    "data/reasoning_tasks/reviewed_feedback.jsonl"
)
report = prepare_reasoning_feedback_dialogues(
    approved,
    "data/reasoning_tasks/reviewed_sft",
    protected_prompts=benchmark_validation_and_test_prompts,
    seed=42,
)
print(report["split_report"]["ready_for_training_review"])
```

出力された `data/reasoning_tasks/reviewed_sft/splits/{train,validation,test}.jsonl` は、既存の会話データ形式です。Tokenizerの学習にはTrainのみを使い、Validationはモデル選択、Testは最終評価用に分離してください。

**重要な制限:** protected_promptsとの検査は正規化した問題文の完全一致検出であり、言い換え・意味的な重複までは検出しません。レビュアー情報は記録されますが、本人性を暗号学的に証明するものではありません。この工程は学習データを準備するだけで、モデル学習や重み更新は自動実行しません。実際の学習は別途既存のSFTパイプラインで実行し、推論ベンチマークと回帰ゲートを通過させる必要があります。

## Phase 32 — レビュー済み推論フィードバックのPyTorch学習接続

Phase 31で監査・分割した人手レビュー済みフィードバックを、既存のPyTorch SFTバックエンドへ接続しました。

```python
from src.origin import (
    load_approved_feedback_jsonl,
    train_reviewed_reasoning_feedback,
)

approved = load_approved_feedback_jsonl(
    "data/reasoning_tasks/reviewed_feedback.jsonl"
)
report = train_reviewed_reasoning_feedback(
    approved,
    "runs/reasoning-feedback-001",
    "checkpoints/reasoning-feedback-001.pt",
    protected_prompts=benchmark_validation_and_test_prompts,
    resume_from="checkpoints/architect-baseline.pt",  # optional
    epochs=3,
    batch_size=16,
    context_size=256,
)
print(report["checkpoint"]["accepted"])
```

### 安全策

- 既存の出力チェックポイントがある場合は上書きせず、処理を開始しません。
- 学習は出力先と同じファイルシステム上の一時候補ファイルで行います。
- PyTorch SFTのValidation lossが改善し、品質ゲートが候補を承認した場合だけ最終チェックポイントへ原子的に昇格します。
- 不採用候補は破棄し、resume元チェックポイントは変更しません。
- TokenizerはTrain splitだけから学習し、Validation/Testはモデル選択・最終評価用に分離します。
- 人間がレビューした `expected_answer` だけをAssistant targetとして使います。元の `model_answer` は学習入力に含めません。

### 重要な制限

この処理は実際に重みを更新する学習を実行できるようにしますが、Validation lossの改善は推論能力や論理的正しさの改善を保証しません。小規模データでは過学習の可能性があります。採用判断には、学習データとは独立した推論ベンチマーク、Architectのコード実行テスト、回帰テストを別途通す必要があります。Test splitは学習中の調整に使用しないでください。

## Phase 33 — 推論能力の測定基盤を拡充

推論能力を学習前後で比較するため、検証用と最終テスト用の問題セットを分離しました。

- `data/reasoning_tasks/validation.jsonl`: 30問。モデル選択・改善判断用
- `data/reasoning_tasks/test.jsonl`: 30問。最終確認まで未使用に保つ独立テスト用
- 両セットは数学、論理、制約充足、計画、複数段階推論を含み、easy / medium / hardを網羅
- データセット整合性テストで件数、カテゴリ、難易度、ID・問題文の重複を検査
- ベンチマーク比較時に結果行、重複ID、成功数、失敗数、正答率、タスクセットSHA-256の形式と整合性を再検証
- 不正なカテゴリ・難易度型や改ざんされたレポートを拒否
- ベンチマークCLIの乱数seedを問題IDの文字数ではなく、問題ごとの一意な連番から決定

### 実行例

検証セットでモデル候補を比較します。

```powershell
python examples/benchmark_origin_reasoning.py --checkpoint checkpoints/origin.pt --tasks data/reasoning_tasks/validation.jsonl --split validation --output reports/validation.json
```

モデル選択を終えた後、最終テストを一度実施します。

```powershell
python examples/benchmark_origin_reasoning.py --checkpoint checkpoints/origin-candidate.pt --tasks data/reasoning_tasks/test.jsonl --split test --output reports/final-test.json
```

**運用ルール:** Testセットを見て学習データやハイパーパラメータを調整してはいけません。調整した場合、そのTestセットは以後、独立した最終評価として扱えません。現時点の30問ずつは初期ベンチマークであり、広い推論能力を代表する統計的に十分な規模ではありません。問題の正解は独立した人間レビューを経て継続的に拡充する必要があります。

## Phase 34 — ベースラインと候補モデルの実測比較

`examples/compare_origin_reasoning.py` を追加しました。既存のチェックポイントと追加学習後の候補チェックポイントを、同じValidation問題・同じ決定的デコード条件で順番に実行し、以下を一括で出力します。

- ベースラインの問題別回答と正答率
- 候補モデルの問題別回答と正答率
- 改善した問題・悪化した問題・変化なしの問題
- 分野別・難易度別の比較元データ
- チェックポイントSHA-256と問題セットSHA-256
- Phase 29の昇格ゲートによる判定
- 人間による最終確認が必要な理由と評価上の限界

### 実行例（Windows PowerShell）

```powershell
python examples/compare_origin_reasoning.py --baseline checkpoints/origin.pt --candidate checkpoints/origin-candidate.pt --tasks data/reasoning_tasks/validation.jsonl --output-dir reports/reasoning-experiment
```

出力先には `baseline.json`、`candidate.json`、`experiment.json` が作成されます。昇格ゲートが通っても自動デプロイは行いません。候補は最後に独立Testセットで確認する必要があります。

**現在の実行状況:** このリポジトリのGitHub上には、比較に使える実チェックポイントがまだ確認できていません。そのため、比較CLIとテストは追加しましたが、実モデル同士のスコア比較は未実施です。実行時にはベースラインと候補のチェックポイントが必要です。

## Phase 35 — Architectの検証済み修正知識

Architectの修正ループに、成功が確認された修正パターンだけを再利用する知識ストアを追加しました。

- `src/origin/architect_lessons.py` の `ArchitectLessonStore` が知識をJSONで保存
- 構文、未定義シンボル、型不一致、動作不一致、実行時エラー、性能・タイムアウト、ビルド設定を分類
- 過去の知識は同じ言語・失敗分類に合う場合だけ、次の修正プロンプトに最大3件提示
- テストに合格した評価結果（`passed=true` かつ `status=passed`）だけ登録可能
- 失敗した候補、ソースコード、テストハーネス、テスト本文は知識ストアへ保存しない
- 同じ失敗パターンは重複登録せず、最大500件を保持
- JSONは一時ファイル経由で原子的に置き換え

### 利用例

```python
from src.origin.architect_lessons import ArchitectLessonStore
from src.origin.architect_repair import repair_architect_project

lessons = ArchitectLessonStore("data/architect/verified_lessons.json")
report = repair_architect_project(
    task,
    project_files,
    generate=generate,
    evaluate=evaluate,
    max_attempts=2,
    lesson_store=lessons,
)
```

知識ストアは修正ループに任意で接続します。未接続時は従来どおり動作します。知識は修正方針の参考情報であり、正しさの根拠は毎回ホスト側のテスト評価です。保存された修正パターンが新しい課題にも必ず有効とは限らないため、必ず再コンパイル・再テストします。

**限界:** 現段階は検証済み修正パターンの蓄積であり、モデルの重みを更新する学習ではありません。実際の推論能力の向上は、独立したベンチマークで別途測定します。


## Phase 36 — Architectの複数改善案・独立検証・安全な採用

Architectが一つの修正案だけに依存せず、複数の改善仮説を立て、候補を独立に実装・評価し、条件を満たしたものだけを選択する仕組みを追加しました。

### 実装内容
- `src/origin/architect_improvement.py` に `run_architect_improvement_cycle` を追加
- 改善プランは「仮説・変更内容・期待効果・リスク・検証観点」を必須化
- 候補数は最大5件。重複プランや長すぎる計画を拒否
- 全候補は同じ不変Baselineから作成し、候補同士の変更が混ざらないよう分離
- ホスト提供テストハーネスはBaselineからコピーし、モデル側が追加・差し替えできない
- パス逸脱、予約テスト領域、言語別拡張子、プロジェクトサイズなど既存の検証を再利用
- Docker等の評価基盤が利用不能・タイムアウト・リソース制限の場合は、候補生成を止める
- Baselineが失敗している場合は、ホスト評価器に合格した候補のみ採用
- Baselineが既に合格している場合は、ホスト評価器が返す信頼済み `quality_score` がBaselineを厳密に上回る候補だけ採用
- 合格候補がなければ元のBaselineを維持
- `create_model_backed_improvement_handler` により、実際のORIGINモデルをPlanner / Implementerとして接続可能
- Architect修正ループで知識メモリの保存に失敗しても、検証済み修正そのものを失敗扱いにしないよう改善

### 使用例

モデルを使わず、Planner / Implementerをホスト側で指定する場合:

~~~python
from src.origin import run_architect_improvement_cycle

report = run_architect_improvement_cycle(
    task,
    baseline_project,
    planner=host_planner,
    implementer=host_implementer,
    evaluator=trusted_evaluator,
    max_candidates=3,
)
print(report["accepted"], report["stop_reason"])
~~~

ORIGINのモデルに改善案と実装候補を生成させる場合:

~~~python
from src.origin import create_model_backed_improvement_handler

handler = create_model_backed_improvement_handler(
    model,
    tokenizer,
    task_provider=trusted_task_provider,
    max_candidates=3,
)
result = handler(
    "このプログラムの正しさと保守性を改善してください",
    language="python",
    history=[],
)
~~~

### 重要な制限
- モデルが出す改善案の自己評価は採用判断に使いません。採否はホスト側評価器の結果で決まります。
- 既に合格しているBaselineを改善するには、評価器が安定した `quality_score` を返す必要があります。スコアがない場合はBaselineを維持します。
- 合格は提供されたテストと評価器の範囲内だけを意味します。セキュリティ、性能、仕様網羅性を自動保証するものではありません。
- この機能はコードプロジェクトを反復改善する推論時の仕組みです。モデルの重みを直接更新する学習ではありません。重みの改善はPhase 32の人手承認データ学習と、Phase 28〜34の独立ベンチマーク・品質ゲートで別途検証します。


## Phase 37 — ORIGIN本体へのArchitect改善機構の統合

Phase 36で作成した改善サイクルを、通常の OriginAssistant に接続できる検証付きArchitectハンドラーへ統合しました。

### 新しい推奨エントリーポイント

create_improving_verified_architect_handler(...) を追加しました。返される関数は OriginAssistant の architect_handler としてそのまま接続できます。

```python
from src.origin import (
    OriginAssistant,
    ArchitectLessonStore,
    create_improving_verified_architect_handler,
)

lessons = ArchitectLessonStore("data/architect_lessons.json")
architect = create_improving_verified_architect_handler(
    model,
    tokenizer,
    task_provider=trusted_task_provider,
    lesson_store=lessons,
    max_candidates=3,
)
assistant = OriginAssistant(
    conversation_session,
    architect_handler=architect,
)
result = assistant.handle("Pythonでこの機能を実装してください")
```

### 統合された処理
1. OriginAssistantが従来どおり会話依頼とプログラミング依頼を振り分け
2. Architectがホスト提供の課題定義・テストを受け取り、初期プロジェクトを生成
3. Plannerが複数の改善仮説を作成
4. Implementerが各候補を同一Baselineから独立生成
5. ホスト評価器が候補を検証し、採用条件を満たす場合のみ選択
6. 採用後に既存の修正ループで最終確認
7. 検証済みの失敗パターンをArchitectLessonStoreに保存し、次回の計画へ参考情報として渡す

### 後方互換性
- create_verified_architect_handler(...) は既定で従来どおりの修正ループを維持します。
- improvement_candidates=1..5 を指定すると、同じハンドラーに改善サイクルを追加できます。
- create_improving_verified_architect_handler(...) は改善サイクルを既定で有効にする簡易ファクトリーです。
- 通常会話のルーティング、会話履歴、4言語の言語別テストハーネスは維持します。

### 安全策
- テストハーネスはホスト側が提供し、モデルが追加・変更できません。
- 改善候補はホスト評価器で確認した後に限り、既存修正ループへ渡されます。
- 既存の検証済みBaselineを上書きする改善には、信頼できる品質スコアによる厳密な改善判定が必要です。
- 記憶の読み書きに失敗しても、コード生成・検証処理そのものを不必要に失敗させません。
- プロンプトがモデルのコンテキスト長を超える場合は、明示的なエラーで停止します。

### 制限
この統合は推論時のコード改善ワークフローです。モデルの重みは更新しません。モデル自身の改善能力を主張するには、実チェックポイントでの固定ベンチマーク比較と、人手承認済みデータによる学習・品質ゲートが別途必要です。


## Reasoning checkpoint registry

Windowsでの基準モデル登録、候補チェックポイントの登録、人間による有効化、ロールバック、SHA-256監査の手順は [docs/ORIGIN_REASONING_CHECKPOINTS.md](docs/ORIGIN_REASONING_CHECKPOINTS.md) を参照してください。登録・有効化は管理台帳上の操作であり、APIやデスクトップアプリの実行モデルを自動で切り替えるものではありません。


## Phase 50 — 形式的な真理検証と証明書の再検証

Reasoning Engineに、モデルの自己評価や文章上の自信とは独立して、限定された形式言語の主張を機械的に検査する層を追加しました。

### 実装した検証方式

- 命題論理: ! / not、& / and、| / or、-> / implies、<-> / iff、括弧、真偽定数を解析し、前提を満たす全ての真理値割り当てを調べます。
- 反例提示: 結論が導けない場合、前提がすべて真で結論が偽になる具体的な割り当てを返します。
- 矛盾前提の区別: 前提が同時に成立しない場合は **vacuously_proved** とし、通常の **proved** と混同しません。
- 算術: 整数・小数を有理数へ変換し、加減乗除・制限付き整数乗・比較を厳密に計算します。Pythonの eval は使用しません。
- 証明書: 結果・対象式・検査条件をSHA-256で指紋化し、再検証時には式をもう一度計算して内容全体を照合します。
- Reasoning Engine連携: 候補に formal_claims を付け、create_formal_verification_evaluator で信頼済み評価器を包むと、形式的主張が未証明・反証・矛盾前提の場合に候補の採用を止めます。

### 使用例

~~~python
from src.origin import (
    ReasoningEngine,
    TruthVerificationEngine,
    create_formal_verification_evaluator,
)

verifier = TruthVerificationEngine(max_variables=12)
proof = verifier.verify_propositional_entailment(
    ["P", "P -> Q"],
    "Q",
)
print(proof["status"])  # proved

trusted_evaluator = create_formal_verification_evaluator(host_evaluator)
engine = ReasoningEngine(
    planner,
    solver,
    trusted_evaluator,
)
~~~

呼び出し側が必須にしたい証明義務は `ReasoningEngine.solve(..., required_formal_claims=[...])` に渡せます。これらはPlannerのcontextとSolverに渡すplanへ明示され、Solverが返す候補に含まれていなくても、すべての候補へ必ず追加されます。候補側の任意主張よりも必須項目を優先し、合計16件の上限を守ります。必須項目の内容を信頼できるかどうかは呼び出し側が管理してください。

Solverが返す候補に、検査したい形式的主張を明示します。

~~~python
{
    "answer": "42",
    "formal_claims": [
        {"kind": "arithmetic", "expression": "6 * 7 == 42"},
        {
            "kind": "propositional_entailment",
            "premises": ["P", "P -> Q"],
            "conclusion": "Q",
        },
    ],
}
~~~

### 判定の読み方

| 状態 | 意味 |
|---|---|
| proved | 対応する形式体系の範囲内で全検査に合格 |
| disproved | 反例または不成立の算術比較を検出 |
| vacuously_proved | 前提が矛盾しているため、通常の証明としては採用不可 |
| unknown | 未対応構文・入力不備・計算上限などで判定できない |

### 重要な限界

- これは命題論理と限定的な有理数算術の証明器です。自然言語の主張、実世界の事実、ソースの信頼性、一般数学全体を証明するものではありません。
- 命題論理は変数数に上限を設けた全探索です。上限を超えた場合は推測せず unknown を返します。
- 算術式に変数、関数呼び出し、属性参照、任意コード実行は認めません。
- SHA-256は証明書内容の改変検出と再計算照合に使うもので、発行者の本人性や外部情報の真正性を保証する電子署名ではありません。
- 形式的主張が証明されても、候補全体の正しさは保証されません。採用には引き続きホスト側の信頼済みテスト・評価が必要です。形式証明は信頼済み評価の代替ではなく、追加の拒否ゲートです。


## Phase 51 — 有限モデル上の述語論理（∀・∃）検証

Phase 50の命題論理・厳密算術に加え、明示された有限領域と述語解釈の上で、全称量化子・存在量化子を含む閉じた論理式を評価できるようにしました。

### 対応する式

- 量化子: **forall x.** / **exists x.** と **∀x.** / **∃x.**
- 述語: **Human(x)**、**Loves(x, y)** のような1〜8引数の述語
- 等号・不等号: **x = y**、**x != y**（および **==** / **≠**）
- 論理演算: **not** / **!**、**and** / **&**、**or** / **|**、**->** / **implies**、**<->** / **iff**
- 括弧と入れ子の量化子

### 使用例

~~~python
from src.origin import FiniteModelVerificationEngine

structure = {
    "domain": ["socrates", "plato"],
    "constants": {
        "socrates": "socrates",
        "plato": "plato",
    },
    "predicates": {
        "Human": {
            "arity": 1,
            "tuples": [["socrates"], ["plato"]],
        },
        "Mortal": {
            "arity": 1,
            "tuples": [["socrates"], ["plato"]],
        },
        "Loves": {
            "arity": 2,
            "tuples": [["socrates", "plato"]],
        },
    },
}

verifier = FiniteModelVerificationEngine()
result = verifier.verify_formula(
    "forall x. Human(x) -> Mortal(x)",
    structure,
)
print(result["status"])  # verified_in_model
~~~

### 証拠の記録

- forall が成立しない場合、最初に見つかった反例要素を記録
- exists が成立する場合、成立を示す証人要素を記録
- 入れ子の量化子はそれぞれの評価結果を追跡
- 証明書はSHA-256で封印し、式・有限構造・上限値・証拠記録を再計算して照合
- 未解釈の述語、未定義の定数、自由変数、上限超過は unknown として停止

### 判定と証明範囲

| 状態 | 意味 |
|---|---|
| verified_in_model | 指定された有限構造の上で式が真 |
| disproved_in_model | 指定された有限構造の上で式が偽 |
| unknown | 構文・解釈・計算上限などの理由で評価できない |

verified_in_model は一般のすべてのモデルでの論理的妥当性を意味しません。指定された有限構造の中だけで成立した結果です。実世界の事実や未指定の対象について主張する場合は、別の信頼できる証拠が必要です。Reasoning Engineへ渡す場合も、この範囲情報を結果に保持します。

### 計算上限

- 領域の要素数: 既定16、最大64
- 数式トークン数: 既定256、最大512
- 評価ステップ: 既定50,000、最大250,000
- 述語の最大引数数: 既定8、最大16
- 証拠トレースの記録数にも上限を設定

上限に達した場合、途中までの結果を真偽判定として返さず unknown にします。


## Phase 52 — 有限モデル・反例モデルの自動探索

Phase 51の有限モデル評価器を使い、指定された有限領域と述語の引数数に対して、可能な述語解釈を列挙し、条件を満たすモデルや反例モデルを探せるようにしました。

### できること

- 式を真にする有限モデルを探索
- 式を偽にする反例モデルを探索
- 見つかった構造をそのまま返し、Phase 51の評価器による検証結果を添付
- 探索したモデル数、全候補数、探索完了の有無を記録
- SHA-256証明書を再探索して照合

### 使用例

~~~python
from src.origin import FiniteModelSearchEngine

searcher = FiniteModelSearchEngine()
model = searcher.find_model(
    "exists x. Human(x)",
    ["socrates"],
    predicate_arities={"Human": 1},
)
print(model["status"])  # model_found

countermodel = searcher.find_countermodel(
    "forall x. Human(x) -> Mortal(x)",
    ["socrates"],
    predicate_arities={"Human": 1, "Mortal": 1},
)
print(countermodel["status"])  # countermodel_found
~~~

### 探索結果の意味

| 状態 | 意味 |
|---|---|
| model_found | 指定条件を真にする構造を発見 |
| countermodel_found | 指定条件を偽にする構造を発見 |
| no_model_for_given_domain | 指定領域・述語署名の全解釈を調べたがモデルなし |
| no_countermodel_for_given_domain | 指定領域・述語署名の全解釈を調べたが反例なし |
| search_limit_exceeded | 全候補を調べる前に探索上限へ到達 |
| unknown | 入力・署名・解釈に不備があり探索できない |

### 重要な限界

- 探索対象は呼び出し側が指定した有限領域と述語署名に限定されます。
- no_model_for_given_domain は、別の領域サイズや一般のモデルでもモデルが存在しないという証明ではありません。
- no_countermodel_for_given_domain も、すべての領域における論理的妥当性の証明ではありません。
- 探索上限を超えた場合は search_limit_exceeded とし、完全探索したように装いません。
- モデル探索は証拠候補を見つける補助機能です。発見したモデルの意味と用途は、人間または信頼済み上位評価器が確認してください。

### 計算上限

- 有限領域: 既定最大8要素
- 可能なground atom: 既定最大16
- 列挙する述語解釈: 既定最大4,096モデル
- 1モデルごとの評価ステップと全探索を通した累積評価ステップの両方に上限を設定
- 数式トークン・述語引数数にも上限を設定

可能な解釈数はground atom数をnとして2のn乗です。モデル数が上限を超える設定では、見つからなかったことを不可能性の証明とは扱いません。


## Phase 53 — 独立した自然演繹証明チェッカー

命題論理の証明を、AIの自己評価ではなく、独立した規則チェッカーで検査できるようにしました。

### 検査できる推論規則

- 前提の導入と、既出行の再掲
- 論理積の導入（and introduction）
- 論理積の左・右除去（and elimination）
- 含意除去（modus ponens）
- 論理和の左・右導入（or introduction）
- 仮定をサブ証明内に限定した含意導入（implication introduction）

各行は先に導出された可視の行だけを参照できます。サブ証明の内部行は外側へ持ち出せず、含意導入では指定した仮定だけを解除します。規則と式の不一致、未来行への参照、仮定スコープの漏出、重複ID、未知の規則は受理しません。

### 使用例

```python
from src.origin import (
    NaturalDeductionProofChecker,
    verify_natural_deduction_certificate,
)

checker = NaturalDeductionProofChecker()
certificate = checker.verify_proof(
    premises=["P", "P -> Q"],
    conclusion="Q",
    steps=[
        {"id": "p", "rule": "premise", "formula": "P", "premise_index": 0},
        {"id": "pq", "rule": "premise", "formula": "P -> Q", "premise_index": 1},
        {"id": "q", "rule": "implies_elim", "formula": "Q",
         "references": ["p", "pq"]},
    ],
)

print(certificate["status"])  # proved
print(verify_natural_deduction_certificate(certificate))  # True
```

証明書には前提・結論・全証明行・検査上限を記録し、SHA-256で封印します。再検査関数は保存済みの判定を信用せず、規則適用を最初からやり直して全項目を照合します。ハッシュは改ざん検知と再現性のためのもので、作成者の電子署名ではありません。

### 完成範囲と制限

この段階で検査できるのは、実装済みの命題論理規則による証明です。述語論理の一般証明、解消法（resolution）、自動証明探索、数学全般の証明を完成したという意味ではありません。上限を超えて確認できない場合は unknown とし、未検査を成功扱いしません。


今回のチェッカーは `TruthVerificationEngine.verify_claim` にも接続されています。候補の形式主張では、`kind: "natural_deduction_proof"` と前提・結論・証明行を渡すことで検査を要求できます。これにより Reasoning Engine の既存形式検証ゲートからも、規則違反の証明を拒否できます。


## Phase 54 — 解消法による命題論理の自動証明

Phase 53で追加した独立チェッカーに加え、ORIGINが命題論理の証明を自動探索する解消法エンジンを追加しました。

### 証明の仕組み

1. 前提と結論を命題論理式として解析
2. 前提と結論の否定を結合
3. 否定標準形からCNF（連言標準形）へ変換
4. 相補リテラルを持つ節を解消し、新しい節を導出
5. 空節が得られた場合に限り、解消法による反証が成立したと判定

### 使用例

```python
from src.origin import ResolutionProver, verify_resolution_certificate

prover = ResolutionProver()
result = prover.prove(
    premises=["P", "P -> Q"],
    conclusion="Q",
)

print(result["status"])  # proved
print(verify_resolution_certificate(result))  # True
```

### 判定結果

| 状態 | 意味 |
|---|---|
| proved | 前提と結論の否定から空節を導出 |
| vacuously_proved | 前提自体が矛盾しているため、通常の証明と区別 |
| disproved | 前提を満たし、結論を偽にする具体的な割当を発見 |
| unknown | 構文・変換・探索の上限などで判定できない |

### 証明書と上限

証明書には入力節、各解消ステップの親節番号・ピボット・導出節、探索上限を記録します。再検査関数は同じ入力と上限で探索を再実行し、証明書全体を照合します。SHA-256は内容の改ざん検知に使いますが、電子署名や外部機関による認証ではありません。

変数数、CNF節数、節幅、解消ステップ数、節ペア検査数に上限を設けています。上限到達時はunknownとし、途中結果を証明として採用しません。探索対象は命題論理であり、述語論理や数学全般の自動証明を意味するものではありません。

### Reasoning Engineとの接続

形式主張で `kind: "resolution_entailment"` を指定すると、TruthVerificationEngineから自動証明を要求できます。反例が見つかった主張や、前提が矛盾している主張は通常のprovedとして扱いません。


## Phase 55 — 解消法証明書の独立検査カーネル

Phase 54の証明書検証を強化し、探索を同じ条件で再実行するだけではなく、保存された各推論を個別に検査するようにしました。

- 入力節が元の前提と結論の否定から正しく構成されたことを再計算
- 入力CNFと元の論理式が、上限内の全真理値割当で同じ意味を持つことを確認
- 各導出節について、参照先が既に存在すること、親節番号の順序、相補ピボット、導出節の一致を確認
- 同じ節の重複導出、誤った親参照、不正なピボットを拒否
- 最後に空節へ到達したこと、前提矛盾による空虚な証明でないかを確認
- 反例証明書は前提を満たし結論を偽にする割当であることを直接検査
- SHA-256を付け直した改ざん証明書も検査規則で拒否

unknownの結果は証明として扱わず、探索を再実行して同じ停止理由・上限結果になるかを確認します。独立検査カーネルも命題論理の範囲であり、述語論理の一般証明にはまだ対応していません。


## 証明器v1の完成度と計測基準

完成度は、次の10項目を同じ重みで数えます。機能の実装だけでは完了にせず、対応する回帰テストとGitHub Actionsの成功を確認してから完了にします。これは本プロジェクトで定めた証明器v1のロードマップに対する進捗であり、数学の全問題を解ける割合を表すものではありません。

| 項目 | 状態 |
|---|---:|
| 1. 命題論理の解析・真理値検証 | 100% |
| 2. 厳密な有理数算術の検証 | 100% |
| 3. 有限モデル上の述語論理の検証 | 100% |
| 4. 有限モデル・反例モデルの探索 | 100% |
| 5. 自然演繹の独立した証明検査 | 100% |
| 6. 解消法による命題論理の自動証明 | 100% |
| 7. 解消法証明書の独立検査 | 100% |
| 8. 限定規則内の自然演繹証明の自動構築 | 100% |
| 9. 有界Horn節に対する一階単一化・SLD解消法 | 100% |
| 10. 証明の最適化・中断再開・原因分析の統合 | 100% |

**現在の証明器v1完成度: 100%（10 / 10項目）**

Phase 56の100%は、実装済みの限定規則（論理積・論理和の導入、含意導入、前提、再掲、論理積除去、モーダスポネンス）で証明構築・独立検査・回帰テストまで完了したことを示します。完全な自然演繹体系や任意の命題論理式を必ず証明できるという意味ではありません。

各Phase内の完成度と全体完成度は分けて表示します。新しい項目を追加しても、完了条件を満たすまでは全体の数字を上げません。


## Phase 56 — 自然演繹の自動証明構築

独立チェッカーが受理する証明規則を使い、ORIGIN自身が証明手順を組み立てる機能を追加しました。

- 前提からの前向き推論（論理積の除去・モーダスポネンス）
- 結論が論理積の場合の部分目標への分解
- 結論が論理和の場合の左右の分岐探索
- 結論が含意の場合の仮定導入と入れ子サブ証明
- 証明ステップ数・サブ証明深度・数式トークン数の上限
- 構築した証明をNaturalDeductionProofCheckerへ必ず渡し、独立検査を通過した場合だけ proved を返す
- 証明が見つからない場合は unknown とし、反証と混同しない
- 探索結果の封印と再構築による証明書照合

この探索は、実装済み規則の範囲で動く bounded search です。否定導入・論理和除去を含む完全な自然演繹探索ではありません。未対応の証明が見つからなくても、命題が偽であるとは結論しません。

### 使用例

```python
from src.origin import NaturalDeductionProofBuilder

builder = NaturalDeductionProofBuilder()
result = builder.build_proof(
    premises=["P", "P -> Q"],
    conclusion="Q",
)
print(result["status"])  # proved
print(result["proof"]["status"])  # independent checker: proved
```

形式主張では `kind: "natural_deduction_search"` を指定して同じ自動構築を要求できます。

## Reasoning Engine — 評価器障害時のフェイルクローズ改善

信頼済み評価器が例外を投げた場合や、評価結果が契約に合わない場合に、Reasoning Engine全体が例外終了せず、候補を必ず不合格として記録するようにしました。

- 評価器例外は `evaluator_unavailable` として記録
- 不正な戻り値は `invalid_evaluator_response` として記録
- どちらも passed=false、score=0、retryable=false に固定
- 評価器が利用不能なときに別候補を生成しても検証不能なので、即時停止
- 評価器とReviewerの例外メッセージを結果へ保存せず、例外型のみを診断情報として記録
- 失敗分類をdecision_traceへ記録し、次の再試行には失敗カテゴリも伝達
- 評価器停止時に検証済み記憶へ保存せず、診断記憶へ分離することをテストで確認
- retryableは真偽値として厳密に検査し、不正型は評価契約違反として拒否

評価器が停止しているときにAI自身の判断へフォールバックすることはありません。候補は未検証のままであり、検証済み記憶へ保存されません。


## Phase 57 — 一階述語論理の単一化とHorn節SLD解消法

Horn節に対するbounded SLD解消法を追加しました。命題論理の真偽値だけでなく、項を持つ述語の間で変数を単一化し、複数の規則を連鎖させて問い合わせを証明できます。

### 項・原子式の形式

- 変数: `{"var": "x"}`
- 定数: `{"const": "socrates"}`
- 関数項: `{"fun": "parent", "args": [{"var": "x"}]}`
- 原子式: `{"predicate": "Human", "terms": [{"const": "socrates"}]}`
- Horn節: `{"head": 原子式, "body": [原子式, ...]}`

### 使用例

```python
from src.origin import FirstOrderHornProver, verify_first_order_horn_certificate

clauses = [
    {"head": {"predicate": "Parent", "terms": [{"const": "alice"}, {"const": "bob"}]}, "body": []},
    {"head": {"predicate": "Parent", "terms": [{"const": "bob"}, {"const": "carol"}]}, "body": []},
    {
        "head": {"predicate": "Grandparent", "terms": [{"var": "x"}, {"var": "z"}]},
        "body": [
            {"predicate": "Parent", "terms": [{"var": "x"}, {"var": "y"}]},
            {"predicate": "Parent", "terms": [{"var": "y"}, {"var": "z"}]},
        ],
    },
]
query = {"predicate": "Grandparent", "terms": [{"const": "alice"}, {"var": "who"}]}
proof = FirstOrderHornProver().prove(clauses, query)
print(proof["status"])  # proved
print(proof["answers"])  # who = carol
print(verify_first_order_horn_certificate(proof))  # True
```

### 安全性・探索範囲

- 変数・定数・関数項を再帰的に単一化し、無限項を生む循環代入はoccurs checkで拒否
- 各節を使うたびに変数名を標準化して別名化し、異なる節の変数が誤って衝突しないようにする
- 関数項の入れ子、節数、探索ステップ、探索深度、回答数に上限を設定
- 証明が得られた場合のみ `proved`。上限到達や探索範囲内で導出できない場合は `unknown`
- 証明書は入力・探索条件・導出経路・回答を含み、再実行照合で改ざんを検知
- `kind: "first_order_horn"` としてTruthVerificationEngineおよびReasoning Engineの形式主張に接続

これはHorn節に限定した一階述語論理のSLD解消法です。任意の一階述語論理式、否定を含む一般節集合、完全な一階論理解決手続きまで実装したものではありません。探索失敗を反証とは扱いません。


## Phase 58 — 証明ワークフローの最適化・保存・再開・原因分析

複数の形式的証明義務をまとめて処理し、途中で停止しても安全に続きから再開できるProofWorkflowを追加しました。

### 主な機能

- 命題論理の証明では解消法を先に試し、unknownの場合に真理値検証へフォールバック
- 一階Horn節の証明ではSLD解消法を選択
- 各証明義務について使用した戦略、判定、結果、失敗診断を記録
- claim単位のバッチ処理と中断再開
- SHA-256で封印したチェックポイントの整合性検査
- JSON形式のチェックポイント保存・読み込み
- 一時ファイルへの書き込み後にatomic replaceすることで、保存途中のファイル破損を抑制
- チェックポイントと再開時の証明義務が一致しない場合は再開を拒否
- 改ざん・不正なチェックポイントは拒否し、保存時にも検証
- 診断分類: 成功、反例発見、資源上限、入力・構文エラー、導出未発見、未対応・不完全

### 使用例

```python
from src.origin import ProofWorkflow

workflow = ProofWorkflow()
claims = [
    {"kind": "propositional_entailment",
     "premises": ["P", "P -> Q"], "conclusion": "Q"},
    {"kind": "arithmetic", "expression": "6 * 7 == 42"},
]

# まず1件だけ処理
partial = workflow.run(claims, max_claims=1)
workflow.save_checkpoint(partial["checkpoint"], "proof-state.json")

# 保存したチェックポイントから残りを再開
checkpoint = workflow.load_checkpoint("proof-state.json")
completed = workflow.resume(claims, checkpoint)
print(completed["status"])  # completed
print(completed["proof_status"])  # proved
```

### 判定上の注意

- `completed` はワークフロー上の全項目を処理した意味であり、全項目が証明された意味ではありません。各結果の `status` と `diagnosis` を必ず確認してください。
- `unknown` は反証ではなく、探索範囲・構文・資源制限などにより結論できなかった状態です。
- チェックポイントのハッシュは改ざん検知用であり、暗号学的な署名や外部保存先の真正性を保証しません。
- 保存・再開は証明義務と処理済み結果を継続する機能です。プロセス内部の再帰スタックそのものを保存する機能ではありません。
- このワークフローは証明戦略の選択と運用を最適化しますが、未対応の論理体系を証明可能にするものではありません。


### Phase 57・58の完了確認

- Phase 57: 変数の単一化、関数項、occurs check、節変数の標準化、SLD解消法、上限時のunknown判定、形式主張への接続を実装し、回帰テストを追加
- Phase 58: 解消法優先の戦略選択、真理値検証へのフォールバック、チェックポイントの整合性検査、atomic JSON保存・再開、失敗原因の分類を実装し、回帰テストを追加
- GitHub Actions Run #1297: **772 tests passed / 19 skipped / 0 failures**
- PyTorch backend integration: success
- すべてのCIジョブと実行例: success

**証明器v1の定義済み10項目は、実装・回帰テスト・CI成功まで完了しました。**

ただし100%は、このREADMEに明示した証明器v1の範囲に対する完成度です。特に一階述語論理はHorn節に限定したSLD解消法であり、任意の一階論理式に対する完全な自動定理証明を意味しません。自然演繹も実装済み規則の範囲に限定されます。今後、より広い論理体系を実装する場合は、新しい評価項目と完了基準を追加して計測します。


## 会話データ分割の再現性と整合性

会話データは会話単位でTrain / Validation / Testに固定分割します。JSONLレコードの任意フィールド `group_id` に同じ元文書・同じ出典を示すIDを設定すると、関連する会話を同じsplitへまとめます。完全一致する会話が異なる `group_id` を介して複数の出典グループを結び付ける場合も、グループを統合してから分割します。 `group_id` は分割ファイル内にも保持されるため、個人情報や機密情報ではなく、非機密の不透明なIDを指定してください。

分割後は `dialogue_split_manifest.json` に各ファイルのSHA-256、バイト数、レコード数を保存します。学習用splitを読み込む `load_prepared_dialogue_splits` は、マニフェストが存在する場合、ファイル改変や欠損を検出すると学習開始を拒否します。 分割の再生成中は中断マーカーを置き、処理が途中で止まったデータセットも学習時に拒否します。

```python
from src.origin import (
    prepare_dialogue_splits,
    verify_prepared_dialogue_artifacts,
    load_prepared_dialogue_splits,
)

report = prepare_dialogue_splits(
    "dialogues.jsonl",
    "data/dialogue_splits",
    seed=42,
)
print(report["artifact_verification"])

verification = verify_prepared_dialogue_artifacts("data/dialogue_splits")
if not verification["valid"]:
    raise RuntimeError(verification["mismatches"])

splits, audit = load_prepared_dialogue_splits("data/dialogue_splits")
```

マニフェストがない過去のsplitディレクトリは後方互換のため読み込み可能ですが、改変検証は未実施として監査結果に明示します。SHA-256はファイルの不整合検出用であり、データ作成者や出典の真正性を証明する電子署名ではありません。Tokenizerの語彙構築にはTrain splitだけを使用し、Validationはモデル選択、Testは最終評価専用とします。


## 通常コーパス学習の成果物整合性

`train_origin.py --data-mode prepared` は、学習前に `corpus_report.json` の存在・分割ファイルの配置・SHA-256・バイト数・レコード数を検証します。`.corpus_ingestion_in_progress` マーカーが残っている場合、マニフェストが古いsplitを指している場合、別ディレクトリのファイルを指している場合、分割ファイルが変更されている場合は学習を開始しません。監査による読み込みの前後でも同じファイル指紋を再検証します。

学習中も、Validation lossが改善して候補checkpointを保存する直前、学習完了後、Test評価の後に元のファイル指紋を照合します。これにより、学習の途中で分割データやマニフェストが置き換えられた候補を公開しません。checkpointの `training_metadata` にデータソース、seed、各splitのSHA-256とファイル指紋を保存します。

マニフェストを持たない旧形式のprepared splitも互換性のため利用できます。この場合は現在のファイル指紋を計算して実行中の変更を検出しますが、マニフェストによる過去の取り込み成果物の検証済みとは扱わず、レポートとcheckpointに未導入状態を明示します。
## Transformerチェックポイントの整合性と再開

Transformer checkpoint version 7はモデルパラメータ、Tokenizer、Optimizer状態、学習履歴に加えて学習データのメタデータを保存します。ファイル内容を正規化したJSONからSHA-256を計算し、読み込み時にチェックサムを検証します。version 1〜5の既存checkpointも引き続き読み込み可能です。

保存時は同じディレクトリへ一時ファイルを作成し、flush・fsync後に原子的に置き換えます。途中で保存に失敗した場合、以前のcheckpointを残します。

準備済み会話データからSFTを再開する場合は、Train / Validation / Testの各JSONLのSHA-256をcheckpointへ記録します。次回の再開ではTokenizerの一致だけでなく、3つのsplitすべてのハッシュも一致することを要求します。ValidationやTestだけが変更され、Tokenizerの語彙が同じままでも、異なるデータセットとして再開を拒否します。

SHA-256は偶発的な破損や予期しない変更を検出するためのもので、秘密鍵による署名やデータ提供元の真正性を証明するものではありません。


## 大規模コーパスの重複排除と再実行保護

`ingest_corpus` は、正規化した文書のSHA-256を一時SQLiteデータベースの主キーとして保存し、重複の有無をディスク上で確認します。SQLiteのページキャッシュは2 MiBに制限し、全コーパス分のハッシュ集合をPythonのRAMへ保持しません。一時データベースは取り込み終了時に削除されます。

Train / Validation / Testのファイルは個別に置き換えられるため、置換開始から新しいレポートの保存までは `.corpus_ingestion_in_progress` マーカーを残します。この間は、以前のレポートに記録されたハッシュが一致しているように見えても、成果物検証は必ず失敗します。途中停止後は同じ入力から `ingest_corpus` を再実行して3分割とレポートを作り直してください。

処理時間とPython側のピーク追跡メモリは次のベンチマークで測定できます。

```bash
python -m examples.benchmark_corpus_ingestion --documents 10000
```

このベンチマークのtracemalloc値はPythonで追跡された割り当て量です。SQLiteのネイティブページキャッシュやOSのファイルキャッシュを含むプロセス全体のRSSではありません。


## 対話SFTのepoch単位シャッフルと途中再開

準備済み会話データをストリーミング学習するとき、各epochのbounded shuffleは同じ並びを繰り返さず、固定seedと絶対epoch番号から再現可能な別々の順序を作ります。シャッフル用のsample bufferは `batch_size * 8` 件に制限し、会話・学習サンプル全体はRAMへ展開しません。

学習checkpointの `training_metadata` には完了epoch数 `epochs_completed` と学習seedを保存します。再開時はTrain / Validation / TestのSHA-256、Tokenizer、モデル構成、seed、batch size、learning rate、quality gate設定が一致することを確認します。完了epoch数や3分割の指紋、学習seedが欠けた旧checkpointは再開せず、新しいSFT基準checkpointの作成を要求します。条件を満たした場合だけ、保存済みepoch数の次のシャッフル順から学習を続けます。Validation quality gateが候補を却下した場合はモデルとOptimizer状態を元へ戻し、完了epoch数も進めません。

この再開保証は同じデータ・Tokenizer・学習設定・seedを使う範囲の再現性です。異なるコーパスや学習設定へcheckpointを流用するための互換性を意味しません。

## Phase 59 — ORIGIN自身によるArchitect改訂案の生成

ORIGINのTransformer checkpointとTokenizerを使い、Architectが通常の検証に合格しなかった場合に、改訂仕様と実装ソースの候補を生成する経路を追加しました。外部LLM APIは使いません。利用は `revision_candidate_provider` を明示した場合だけ有効です。

この機能は**提案生成専用**です。生成されたコードは常に `generated_unverified` のままであり、Architectの信頼済み評価器へ自動投入せず、実行許可・自動知識昇格・自動マージを行いません。

- 候補ID・言語・検証ケースIDを明示的に照合
- 仕様の `affected_files` と生成ファイル集合の完全一致を要求
- 不正パス、reserved領域、非対応拡張子、NUL、ファイル数・サイズ超過を拒否
- 仕様と実装manifestの両方にSHA-256を付与し、成果物側へ仕様digestを結合
- 生成ソースは40ファイルまで、1ファイル128 KBまで、全体256 KBまで

詳しい契約と制限は [Architect改訂案生成の設計](docs/ARCHITECT_MODEL_REVISION_GENERATION.md) を参照してください。実際のcheckpointによる生成品質、意味的正しさ、コンパイル成功は別途評価が必要です。

## Phase 60 — 会話コンテキスト・記憶保存の堅牢化

Architect 1.2の会話・記憶機能に、以下の追加ガードを実装しました。

- 会話履歴のJSON保存は一時ファイルをflush / fsyncしてからatomic replace。破損したUTF-8履歴は読み込みエラーとして扱います。
- context上限では古い会話履歴、低優先度の参考知識、保存記憶の順に削減します。最新の質問は切り捨てず、質問と最小指示文だけでも収まらない場合は生成を開始しません。
- 小さいcontextでsystem promptや指示を短縮した場合も含め、使用token数と各領域の切り詰め状態を生成結果に記録します。
- Byte-BPEの増分UTF-8 streamでstop sequenceを検出すると自己回帰生成を終了します。停止文字列そのものや、その先頭になり得る断片は利用者向けstreamに送信しません。
- 長期記憶のadd / upsert / deleteで保存に失敗した場合、プロセス内の記憶状態も保存前へ戻します。
- temperature / repetition penalty / seedは巨大整数やboolを含め、生成前に有限値・型の契約を検査します。

対応する回帰テストは `tests/test_conversation.py`、`tests/test_memory.py`、`tests/test_transformer_language_model.py` に追加しています。