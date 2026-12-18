# ORIGIN Companion 12層再現記録（2026-12-18）

このディレクトリは、12層の日本語事前学習チェックポイントとSFT用データを用いた再現実験の記録です。

## 状態

- 12層の日本語事前学習：完了済み
- 対話SFT：128サンプルだけのCPU実験を実施
- 全件SFT：未完了
- ORIGIN Companion本番APIへの配置：未実施

**この記録は、完成済みの全件SFTモデルを意味しません。**

## モデル構成

| 項目 | 値 |
|---|---:|
| Architecture | cached-v1 |
| Vocabulary size | 3,073 |
| Context size | 384 |
| Model dimension | 96 |
| Attention heads | 4 |
| Transformer layers | 12 |
| Feed-forward dimension | 384 |
| Dropout | 0.1 |

## データ構成

| Split | 対話数 | Assistant学習サンプル数 |
|---|---:|---:|
| Train | 1,856 | 912,383 |
| Validation | 232 | 110,219 |
| Test | 232 | 121,230 |

監査結果では、split内の完全重複、split間の完全重複、group_idによるsplit間リークは検出されませんでした。言い換えや話題リークの不存在まで保証するものではありません。

## 実験結果

完了済み事前学習レポート：

- Validation loss: 8.1805 → 7.7460
- Test loss: 7.8181

小規模SFT（128 / 912,383 train samples、約0.014%）：

- Validation loss: 7.9006 → 7.8692
- Test loss: 7.4418（32サンプルのみ）
- 生成試験では句読点「・・・・」の反復が残存

したがって、run #19より日本語会話が改善したとは判定していません。小規模SFTチェックポイントを本番APIへ設定しないでください。

## 再現パッケージ

この実験で作成したローカル再現ZIP：

- ファイル名: `ORIGIN-Companion-12L-Reproduction.zip`
- サイズ: 46,083,249 bytes
- SHA-256: `e3f3611d99f28af9678bed364c27bd344c70a0327e5181e5ab1c7f2c79349477`

ZIPには、事前学習チェックポイント、128サンプルSFT実験チェックポイント、train/validation/test JSONL、監査・ライセンスmanifest、学習コード、実行スクリプト、レポートを収録しています。

このGitHubコミットにはモデルのバイナリ重みを含めていません。再現ZIP自体はChatGPTの会話添付ファイルとして提供しています。GitHub上でモデル重みを配布する場合は、Release asset等へのバイナリ登録が別途必要です。

## 完成版として公開するための基準

1. 912,383件のtrain sampleを使用したSFTを完了する。
2. Validationによるモデル選択後、held-out testを一度評価する。
3. run #19と同じmulti-turn benchmarkで比較する。
4. 日本語の自然さ、文脈維持、指示追従、反復抑制を生成ベンチマークで確認する。
5. 改善が確認できたcheckpoint、report、SHA-256をまとめて配布する。
