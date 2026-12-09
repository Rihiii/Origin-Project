# Project ORIGIN

独立したAIを、基礎から自分たちで作るプロジェクトです。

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
