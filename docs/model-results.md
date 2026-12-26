# ORIGIN 優秀モデル学習結果

自律改善ループで得られた優秀モデルの記録です（2026-12-26時点）。
各モデルの能力と学習させた文は [model-capabilities.md](model-capabilities.md) を参照してください。
checkpointバイナリ（各23,958,105バイト）はサイズのためこのリポジトリのmainには置かず、
APIブランチ `feature/api-cors-for-chat` の `checkpoints/cycle<N>/` にbase64分割partsとして配置し、
Render build時に復元・SHA-256検証しています。第120はAPI未配置のためpartsはありません。

| サイクル | selection_score | quality_score | loss | baseline崩壊率 | api_like崩壊率 | 特徴 |
|---|---|---|---|---|---|---|
| 122 | 74.10 | 63.66 | 3.864 | 0.0 | 0.033 | 最良。自己紹介＋能力説明に接近 |
| 63 | 70.34 | 58.13 | 3.858 | 0.0 | 0.0 | 安定。自己認識はまだ |
| 82 | 69.48 | 57.29 | 3.855 | 0.0 | 0.0 | 安定 |
| 120 | 63.25 | 56.56 | 3.845 | 0.0 | 0.1 | 自己認識安定 |
| 99 | 58.88 | 53.84 | 3.854 | 0.1 | 0.033 | 自己認識成立 |
| 114 | 46.30 | 51.74 | 3.877 | 0.2 | 0.3 | 自己認識＋挨拶成立 |

## 第122サイクル（最良、API反映済み）
- 設定: data_profile=identity_intro_strong、response_start_tokens=4、weight_decay=0.0、eos_weight=5.0、epochs=12
- 定性: 「あなたは誰ですか？」→「私はORIGINというAIです。日本語で会話したり、私はORIです。」
  「何ができますか？」→「日本語で会話したり、日本語で会話したり、話したり、話したり、質問に答えたりできます。」
  挨拶への過剰一般化と複合質問での崩壊が残る。
- checkpoint: APIブランチ `checkpoints/cycle122/`、SHA-256 `c71666830e5fc39f587e0678864f569f4db8e26cd1970b9cc6864f87718d0874`

## 第63サイクル
- 設定: data_profile=identity_diverse、weight_decay=0.0、eos_weight=5.0、response_start_weight=1.5、bold_continuation_weight=2.5、epochs=12
- 定性: 「あなたは誰ですか？」→「私はありません。」、「ありがとう。助かりました。」→「もちろん、お手伝いします。」
- checkpoint: APIブランチ `checkpoints/cycle63/`、SHA-256 `d92c32d61e48b71827178eef718cfc1294f64bd783387e24786d772ced5becee`

## 第82サイクル
- 設定: data_profile=identity_diverse、response_start_tokens=4、weight_decay=0.0、epochs=12、eos_weight=5.0
- 定性: 「あなたは誰ですか？」→「私はありません。」、「ありがとう。助かりました。」→「もちろん、お手伝いします。」
- checkpoint: APIブランチ `checkpoints/cycle82/`、SHA-256 `e19e2219c3aff161a8bc26a5eea32c860ace91ad9425bc20f21d2186b662e3f2`

## 第120サイクル
- 設定: data_profile=identity_intro、response_start_tokens=4、bold_continuation_weight=2.0、weight_decay=0.0、eos_weight=5.0、epochs=12
- 定性: 「あなたは誰ですか？」→「私はORIGINというAIです。」、「こんにちは」→「私は！」
- checkpoint: API未配置、SHA-256 `45e42208970f70c77c3e1c3d1727ac0f4327c18fa5ddbb80cc4f42ccda996820`

## 第99サイクル
- 設定: data_profile=identity_boost_mid、response_start_tokens=4、weight_decay=0.0、epochs=12、eos_weight=5.0
- 定性: 「あなたは誰ですか？」→「私はORIGINというAIです。」、「こんにちは」→「私は！」
- checkpoint: APIブランチ `checkpoints/cycle99/`、SHA-256 `5145cafd678c7d81da493dbf7cd7a2b688805c4354d93d1301d1c83b753fcfbc`

## 第114サイクル
- 設定: data_profile=identity_boost_mid6、response_start_tokens=4、dropout=0.15、weight_decay=0.0、eos_weight=5.0、epochs=12
- 定性: 「あなたは誰ですか？」→「私はORIGINというAIです。」、「こんにちは」→「こんにちは！」
- checkpoint: APIブランチ `checkpoints/cycle114/`、SHA-256 `b67d6a367094f63aec98c644162035033b3132a3b0368b20ea3be3cb9ac92bd3`

判定はいずれもNEEDS_DECISIONまたはGATE_REJECTEDで、ゲート合格ではありません。
selection_scoreは日本語品質スコアから崩壊・上限ペナルティを引いた選定指標です。
