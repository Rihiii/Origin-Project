# ORIGIN モデル能力と学習文

各モデルが「何ができるか」と「どんな文を学習させたか」の記録です（2026-12-26時点）。
スコア・checkpointの場所・SHA-256は [model-results.md](model-results.md) を参照してください。
能力は定性テスト（baseline: temperature 0.2 / top_k 20、固定seed）の実際の応答に基づきます。
できていないことも正直に書いています。自然な会話全般にはまだ到達していません。

## 共通の学習データ

全モデル共通で、日本語会話データ（OysterCoreAI SFT-General-Japanese-60K、OASST2日本語、
自作curated会話など）で学習しています。その上に、モデルごとに下記の
`data_profile` の追加文を train split のみに繰り返し投入しています。

### identity_diverse（第63・82）

自己紹介・挨拶・感謝など20問を2回繰り返して追加。例:

- 「あなたは誰ですか？」→「私はORIGINというAIです。日本語で自然に会話できるように学習しています。」
- 「こんにちは」→「こんにちは。今日はどんなことを話しましょうか？」
- 「何ができますか？」→「日本語で会話したり、質問に答えたりできます。まだ学習中です。」

### identity_boost_mid / identity_boost_mid6（第99・114）

短い自己紹介文を中心に30問を追加（midは7回、mid6は6回繰り返し）。例:

- 「あなたは誰ですか？」→「私はORIGINというAIです。」
- 「お名前は？」→「私の名前はORIGINです。」
- 「こんにちは」→「こんにちは！」
- 「何ができますか？」→「日本語で会話できます。」

### identity_intro / identity_intro_lite / identity_intro_strong（第118〜125）

自己紹介＋能力説明の二文回答を中心に66問を追加
（introは3回、liteは2回、strongは4回繰り返し）。
同じ意図の言い換え（丁寧形・くだけた形・短い形・複合形）も含みます。例:

- 「あなたは誰ですか？」→「私はORIGINというAIです。日本語で会話したり、質問に答えたりできます。」
- 「君は誰？」→「私はORIGINというAIです。日本語でお話しできます。」
- 「自己紹介して、できることも教えてください。」→「私はORIGINというAIです。日本語で会話したり、分からないことを正直に伝えたりできます。」
- 「何ができますか？」→「日本語で会話したり、質問に答えたりできます。まだ学習中です。」
- 「できることは？」→「日本語で会話したり、質問に答えたりできます。まだ学習中です。」
- 「こんにちは、あなたは誰ですか？」→「こんにちは。私はORIGINというAIです。日本語で会話できます。」
- 「こんにちは」→「こんにちは！」（挨拶は短い別回答にして過剰一般化を抑制）
- 「ありがとう。助かりました。」→「どういたしまして。」

## モデルごとの能力

### 第122サイクル（最良、API反映済み）

- スコア: selection_score 74.10、quality_score 63.66、loss 3.864、baseline崩壊率0.0、api_like崩壊率0.033
- 設定: data_profile=identity_intro_strong、response_start_tokens=4、weight_decay=0.0、eos_weight=5.0、epochs=12
- できること:
  - 自己紹介＋能力説明の二文回答に近づいた。
    「あなたは誰ですか？」→「私はORIGINというAIです。日本語で会話したり、私はORIです。」
  - 能力質問に能力で答え始めた。
    「何ができますか？」→「日本語で会話したり、日本語で会話したり、話したり、話したり、質問に答えたりできます。」（繰り返しが混ざる）
- できないこと:
  - 挨拶にも自己紹介文を返す過剰一般化。
    「こんにちは」→「私はORIGINというAIです。日本語で会話したり、あなたができます。」
  - 複合質問「自己紹介して、できることも教えてください。」では反復崩壊。

### 第63サイクル

- スコア: selection_score 70.34、quality_score 58.13、loss 3.858、baseline崩壊率0.0、api_like崩壊率0.0
- 設定: data_profile=identity_diverse、weight_decay=0.0、eos_weight=5.0、response_start_weight=1.5、bold_continuation_weight=2.5、epochs=12
- できること: 崩壊が少なく安定。感謝に自然に応答。
  「ありがとう。助かりました。」→「もちろん、お手伝いします。」
- できないこと: 自己認識がまだ。
  「あなたは誰ですか？」→「私はありません。」、「こんにちは」→「私は！私は私のだね。」

### 第82サイクル

- スコア: selection_score 69.48、quality_score 57.29、loss 3.855、baseline崩壊率0.0、api_like崩壊率0.0
- 設定: data_profile=identity_diverse、response_start_tokens=4、weight_decay=0.0、epochs=12、eos_weight=5.0
- できること: 第63と同様に崩壊なしで安定。感謝への応答も自然。
- できないこと: 自己認識・挨拶が不自然。
  「あなたは誰ですか？」→「私はありません。」、「こんにちは」→「私はい、私は私のだね。」

### 第99サイクル

- スコア: selection_score 58.88、quality_score 53.84、loss 3.854、baseline崩壊率0.1、api_like崩壊率0.033
- 設定: data_profile=identity_boost_mid、response_start_tokens=4、weight_decay=0.0、epochs=12、eos_weight=5.0
- できること: 自己認識が成立。「あなたは誰ですか？」→「私はORIGINというAIです。」
- できないこと: 挨拶・感謝にも自己紹介文を返す過剰一般化。
  「こんにちは」→「私は！」、「ありがとう。助かりました。」→「私はORIGINというAIです。」

### 第114サイクル

- スコア: selection_score 46.30、quality_score 51.74、loss 3.877、baseline崩壊率0.2、api_like崩壊率0.3
- 設定: data_profile=identity_boost_mid6、response_start_tokens=4、dropout=0.15、weight_decay=0.0、eos_weight=5.0、epochs=12
- できること: 自己認識と挨拶の両方が成立。
  「あなたは誰ですか？」→「私はORIGINというAIです。」、「こんにちは」→「こんにちは！」
- できないこと: 感謝にも自己紹介文。崩壊率が高め。
  「ありがとう。助かりました。」→「私の名前はORIGINというAIです。」

## 自己認識集中実験（第118〜124）

2026-12-25の指示で、自己認識に集中する15サイクル実験（第118〜132）を実施中です。
identity_intro系の学習文（上記）を使い、設定を少しずつ変えて比較しています。

| サイクル | 設定の違い | selection_score | baseline崩壊率 | 能力の要点 |
|---|---|---|---|---|
| 118 | identity_intro×rst4 | 61.71 | 0.1 | 言い換え頑健性あり（「君は誰？」「お名前は？」→「私はORIGINというAIです。」）。能力説明は未到達 |
| 119 | identity_intro×rst4×dropout0.15 | 58.86 | 0.0 | 自己認識安定。挨拶・能力質問にも自己紹介文 |
| 120 | identity_intro×rst4×bold2.0 | 63.25 | 0.0 | 自己認識安定。「こんにちは」→「私は！」 |
| 121 | identity_intro_lite×rst4×dropout0.15 | 60.90 | 0.0 | 自己認識成立、感謝も自然（「もちろん、お手伝いします。」）。能力説明未到達 |
| 122 | identity_intro_strong×rst4 | 74.10 | 0.0 | 最良。自己紹介＋能力説明に接近（上記） |
| 123 | identity_intro×rst8 | 63.49 | 0.1 | 自己認識安定。挨拶の崩れと過剰一般化 |
| 124 | identity_intro×rst4×weight_decay0.05 | 63.52 | 0.1 | 自己認識成立。挨拶の崩れと過剰一般化 |

### 第125サイクル（学習中／回収中）

- 設定: data_profile=identity_intro、response_start_tokens=4、epochs=11
- 学習文は identity_intro の66問（上記）です。
- 2026-12-26時点で学習・回収が完了しておらず、能力・スコアは未確定です。
  完了後にこのファイルへ追記します。

## まとめ

- 安定性（崩壊の少なさ）は第63・82が強く、自己認識は第99以降、能力説明は第122で初めて近づきました。
- 共通の課題は過剰一般化（挨拶・感謝・能力質問にも自己紹介文を返す）と、
  学習した文以外への意味理解です。
- 最終目標は、学習した文でなくても日本語の意味を理解して依頼に合った答え方をすることです。
