# ORIGIN Architect Dropout 比較実験レポート（2026-12-12）

## 目的

同一の実験用データ・モデル規模・学習予算で、Dropout 0.0 と 0.1 を比較し、過学習と生成診断への影響を確認する。これは研究用比較であり、モデル品質の認定ではない。

## 比較条件

| 項目 | Run #22 | Run #26 |
|---|---:|---:|
| Dropout | 0.0 | 0.1 |
| モデル | cached-v1 | cached-v1 |
| 語彙サイズ | 1025 | 1025 |
| Context | 128 | 128 |
| Dimension / Heads / Layers | 96 / 4 / 3 | 96 / 4 / 3 |
| Train / Validation / Test token samples | 16384 / 4096 / 4096 | 16384 / 4096 / 4096 |
| Epochs | 6 | 6 |
| Best epoch | 4 | 4 |

## 学習結果

| 指標 | Run #22（Dropout 0.0） | Run #26（Dropout 0.1） |
|---|---:|---:|
| Baseline validation loss | 7.07771 | 7.07771 |
| Best/final validation loss | 4.87975 | 4.92111 |
| Test loss | 4.66939 | 4.66552 |
| Test next-token accuracy | 18.41% | 18.36% |

Dropout 0.1 は Test loss を約0.00387だけ下げた一方、Validation loss は約0.04136悪化した。Test accuracy も約0.05ポイント低下した。差は小さく、単一run同士の比較であり、Dropout 0.1 が優れているとは結論できない。

Run #26 の train loss は epoch 1 の 5.950 から epoch 6 の 2.089 まで低下した。Validation loss は epoch 4 の 4.921 が最良で、その後 epoch 6 に 5.125 へ悪化した。Dropout 0.1 でも過学習傾向は残る。

## 生成診断

| 指標 | Run #22 | Run #26 |
|---|---:|---:|
| Greedy reference character similarity | 19.56% | 21.97% |
| Sampling reference character similarity | 19.93% | 19.15% |
| Empty generations | 0 | 0 |
| 明白な反復崩壊ヒューリスティック | 検出なし | 検出なし |

文字列類似度は表層的な文字の重なりにすぎず、意味・正確性・有用性・安全性・自然な日本語を測定しない。Run #26 の生成例には日本語として不自然な断片、プログラミング言語名の混在、文脈に合わない語の連結が残っている。したがって、会話品質が改善したとは判断できない。

## データ側の主要な制約

Run #26 のコーパス診断では、1,152件・96トピック・質問文1,152種類に対し、既知の定型導入文を除いた回答本文は288種類だった。回答本文の再利用率は75%で、各トピック内に同じ回答本文を使い回す構造が強い。

全件が `template_augmented_original` かつ `synthetic_draft_requires_human_review` である。これは独立した専門家対話データでも、人間によるレビュー済みデータでもない。モデルの学習を長くしたりDropoutだけを調整したりしても、このデータ上の制約は解消しない。

## 結論と次の実験方針

1. Dropout 0.1 は採用決定とせず、実験値として記録する。
2. まずテンプレート回答の使い回しを減らし、独立した回答本文を持つ多様な対話データを増やす。
3. 説明・比較・手順・反例・デバッグ・計算など、タスク種別ごとの評価セットを用意する。
4. 文字列類似度や次トークン精度だけで品質承認しない。タスクごとの機械検証可能な採点と、検証不能な項目の明示を分ける。
5. 生成品質の根拠が得られるまで、候補チェックポイントは実験専用とし、Origin-Chat・本番APIへ接続しない。

## 安全分類

- `experimental_only`
- 人間レビュー未実施
- 自動品質承認なし
- 本番デプロイ不可
- このレポートは実験比較であり、ORIGIN ETERNIS / Architect の完成や一般的な推論能力を示さない。
