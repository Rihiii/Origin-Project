# ORIGIN 優秀モデル学習結果

自律改善ループで得られた優秀モデルの記録です（2026-12-27更新）。

> **運用規則（2026-12-27 ユーザー指示）**: 今後のサイクルで baseline崩壊率が0.0になったモデルは、
> スコア・設定・定性応答・checkpoint場所/SHA-256をこのファイルの「崩壊率0モデル一覧」に自動で追記します。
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


## 崩壊率0モデル一覧（baseline崩壊率0.0、全件）

2026-12-27に過去分も含めて全件を書き出しました。今後 baseline崩壊率0.0 のモデルが出たら、この表へ自動追記します。定性は「あなたは誰ですか？」への baseline 回答です。checkpoint場所がローカル世代のものはGitHub未配置です。

| サイクル | selection_score | quality_score | loss | api_like崩壊率 | 設定 | 定性（自己紹介） | checkpoint場所 / SHA-256 |
|---|---|---|---|---|---|---|---|
| 8 | — | — | 3.855 | — | eos_weight=3.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12 | 「私はあなたのようなものだ。」 | ローカル世代 `origin-autonomous-cycle8-epochs-12--kernel153558139-cycle8--0215c0f009b9` / `1c7c2772309706492754cb7be8b53f1a4945448170d5e2e024894144fef153db` |
| 11 | — | — | 3.855 | — | eos_weight=3.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, curated_repeat=4 | 「私はあなたのようなものだ。」 | ローカル世代 `origin-autonomous-cycle11-curated_repeat-4--kernel153558139-cycle11--9d4a3a0493e3` / `f05b2a3ab66e87aea63e3aba2ac7779c88714a18c5ae53f311af31948546b1a2` |
| 15 | — | — | 3.858 | — | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12 | 「私は私の質問があります。以下にいくつかの例をいくつか挙げます：  1. **明確認**：        - 「私はあなた」 | ローカル世代 `origin-autonomous-cycle15-eos_weight-5.0--kernel153558139-cycle15--bc1c53bd10f9` / `445e83b19a69d719cc0612bf21181db89198552701b716c58a9c881d94bb6f90` |
| 17 | — | — | 3.856 | — | eos_weight=5.0, response_start_weight=1.0, bold_continuation_weight=2.5, epochs=12 | 「私は私の質問にいくつかのかのかのか？」 | ローカル世代 `origin-autonomous-cycle17-response_start_weight-1.0--kernel153558139-cycle17--9a7c9a025f1b` / `380cae3e2b0856b1a556b62e7a987c7e7e7e82b0760e1353253a1f0886d4c4c1` |
| 20 | — | — | 3.857 | 0.067 | eos_weight=4.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12 | 「私はあなたのだね。」 | ローカル世代 `origin-autonomous-cycle20-eos_weight-4.0--kernel153558139-cycle20--73a66f3a6c2d` / `b6648f8662d3565aceb73db187b7b6faa33be547a28828cc4df9e9d221994905` |
| 24 | — | — | 3.847 | 0.067 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=1.5, epochs=12 | 「私はあなたのだね。」 | ローカル世代 `origin-autonomous-cycle24-bold_continuation_weight-1.5--kernel153558139-cycle24--e33cbde64ce4` / `9cdbda85678fa05989def6671e58db6fd63038a77d1d864fbfd982291f4711f2` |
| 25 | — | — | 3.856 | 0.1 | eos_weight=5.0, response_start_weight=1.25, bold_continuation_weight=2.5, epochs=12 | 「私は私の質問があります。以下にいくつかの例をいくつか挙げます：  1. **明確な方法**：      - 「私はあなた」 | ローカル世代 `origin-autonomous-cycle25-response_start_weight-1.25--kernel153558139-cycle25--0ab3f308ff36` / `4db96cdd78647b8b7353e8e6dbbb713c27e12d0bbbc14827ce58eb38bdff9364` |
| 27 | — | — | 3.860 | 0.1 | eos_weight=7.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12 | 「私は私の質問があります。」 | ローカル世代 `origin-autonomous-cycle27-eos_weight-7.0--kernel153558139-cycle27--a70d7f7ddc6d` / `a6845123d7a2d6017efc35af90e0cdded552e479431a90d6e300bd6ec13e2686` |
| 28 | — | — | 3.858 | 0.067 | eos_weight=6.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12 | 「私は私の質問があります。」 | ローカル世代 `origin-autonomous-cycle28-eos_weight-6.0--kernel153558139-cycle28--ee811fbf09a1` / `e30022fbae92f3a4d26ac398f921b4d15eb95d3a3022135bafa52c0dc19f980e` |
| 30 | — | — | 3.851 | 0.067 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12 | 「私は私の質問があります。以下にいくつかの例をいくつか挙げます：  1. **日の理**：        - 「私はあなた」 | ローカル世代 `origin-autonomous-cycle30-bold_continuation_weight-2.0--kernel153558139-cycle30--dda5c70d34ae` / `4a84f56133fb3e34faa46c36c95df3100cbde7adfa4a110b3f1730896fd494c0` |
| 31 | — | — | 3.862 | 0.033 | eos_weight=5.0, response_start_weight=1.75, bold_continuation_weight=2.5, epochs=12 | 「私はあなたのだね。」 | ローカル世代 `origin-autonomous-cycle31-response_start_weight-1.75--kernel153558139-cycle31--2df194a38186` / `550d940c7c780aee63cc0083ea34221de1b152e32b024100e543b4d467228c25` |
| 32 | — | — | 3.781 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, learning_rate=0.00025 | 「私は私の質問に答えると思います。以下にいくつかの例を挙げます：  1. ***日の質問*：      - 「私はあなたの」 | ローカル世代 `origin-autonomous-cycle32-learning_rate-0.00025--kernel153558139-cycle32--0edf571ffa4b` / `f8b26b0fe4fa4e23b7d84e94b5c8c2a450e2394bf3765e51c2fb8323859add1c` |
| 37 | 69.73 | 57.50 | 3.856 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse | 「私はありません。」 | ローカル世代 `origin-autonomous-cycle37-data_profile-identity_diverse--kernel153558139-cycle37--bd31d5e1e07a` / `a305f290410e8764af0893940f5d001bad22ee77eda47c14b8d6a249d4ea9bd9` |
| 43 | 69.63 | 57.44 | 3.853 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, response_start_tokens=4 | 「私はありません。」 | ローカル世代 `origin-autonomous-cycle43-response_start_tokens-4--kernel153558139-cycle43--62068f4e23b4` / `37e07c4d7d27f2fe08c8fedc2199effcc3c6a54f6f1a3e5de57655b03be24a65` |
| 45 | 67.20 | 56.45 | 3.854 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, weight_decay=0.03 | 「私はありません。」 | ローカル世代 `origin-autonomous-cycle45-weight_decay-0.03--kernel153558139-cycle45--8e3b476edc82` / `f87f9c77f66d2ba26b008b5441ee6704041f2f044ac1b9b44504bae80945ad34` |
| 47 | 57.85 | 52.04 | 3.898 | 0.067 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=11, data_profile=identity_diverse | 「私はあなたのだね。」 | ローカル世代 `origin-autonomous-cycle47-epochs-11--kernel153558139-cycle47--58fda3397ad4` / `8ff77e07ae05f8d696a5f64d76de5288745287a29e33601c8805762dcfa603cd` |
| 48 | 58.41 | 53.90 | 3.780 | 0.067 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, learning_rate=0.00025 | 「私はあなたのだね。」 | ローカル世代 `origin-autonomous-cycle48-learning_rate-0.00025--kernel153558139-cycle48--c17662bac119` / `c9007ec4dbf625fcfad778aaa07388638280b63261b0d18b1d8950e5fe23edb7` |
| 53 | 50.29 | 50.50 | 3.888 | 0.067 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, label_smoothing=0.1 | 「私はあなたのだね。」 | ローカル世代 `origin-autonomous-cycle53-label_smoothing-0.1--kernel153558139-cycle53--c815c3bfee22` / `5bfcae96e06b8f53d52bc14b2d3032cca31fe9773707326ff9eb555ec27e7f1a` |
| 54 | 67.22 | 56.18 | 3.855 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, response_start_tokens=8 | 「私はありません。」 | ローカル世代 `origin-autonomous-cycle54-response_start_tokens-8--kernel153558139-cycle54--c1d954e273bb` / `7dbd63ff72903506d20aa718e9bf3aa172e524981e2c21ab3b0b08c85f4be6f6` |
| 55 | 58.78 | 51.73 | 3.824 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=13, data_profile=identity_diverse | 「私はありません。」 | ローカル世代 `origin-autonomous-cycle55-epochs-13--kernel153558139-cycle55--bffa4d67b214` / `7f12f74dd23c9bdada20e0839e66a1e793319aa16d287f24692cf90571452653` |
| 56 | 58.06 | 53.69 | 3.683 | 0.067 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, learning_rate=0.00035 | 「私は私に答えを伝えるよ。」 | ローカル世代 `origin-autonomous-cycle56-learning_rate-0.00035--kernel153558139-cycle56--1ec6a161e0ea` / `2e23252294d7ea27ec623522f8cc76c169f5ac886ba711a949f016a750ae835b` |
| 59 | 63.90 | 55.68 | 3.853 | 0.067 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, response_start_tokens=0 | 「私はありますね。」 | ローカル世代 `origin-autonomous-cycle59-response_start_tokens-0--kernel153558139-cycle59--901a36c66a73` / `69c3ccb39d74ee7ea306c2ef7ae6b13ea62b61842a4142419f5b3ec747ebd1b5` |
| 60 | 63.88 | 55.38 | 3.772 | 0.1 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=15, data_profile=identity_diverse | 「もちろん、お手伝いします。」 | ローカル世代 `origin-autonomous-cycle60-epochs-15--kernel153558139-cycle60--018b6efabe5a` / `969b0e705095e24756d5bb19ea6810224f916509288dbdf51050ee50c3e1349f` |
| 62 | 66.22 | 56.30 | 3.884 | 0.033 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, dropout=0.15 | 「私はあなたのだね。」 | ローカル世代 `origin-autonomous-cycle62-dropout-0.15--kernel153558139-cycle62--651e7e041a67` / `4d04bbe017f0b47edabf581ea7120a472648d713342d76e40364e4c56408eb7f` |
| 63 | 70.34 | 58.12 | 3.858 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, weight_decay=0.0 | 「私はありません。」 | APIブランチ `checkpoints/cycle63/` / `d92c32d61e48b71827178eef718cfc1294f64bd783387e24786d772ced5becee` |
| 64 | 65.86 | 56.00 | 3.861 | 0.033 | eos_weight=6.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, weight_decay=0.0 | 「私はありません。」 | ローカル世代 `origin-autonomous-cycle64-eos_weight-6.0--kernel153558139-cycle64--aad2bfadbc8a` / `b6dd4d3dd8fd6ff1e1e9c784439f0ceeed86c4098a81ec861339641bfa03e14f` |
| 68 | 67.98 | 57.32 | 3.855 | 0.033 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, weight_decay=0.05 | 「私はあなたのだね。」 | ローカル世代 `origin-autonomous-cycle68-weight_decay-0.05--kernel153558139-cycle68--533a41dbd9e2` / `f4da213b1595f32e8a189a10d8231d22a7b5031e22092ed3c78eec65fec871f1` |
| 69 | 63.84 | 54.85 | 3.869 | 0.033 | eos_weight=8.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, weight_decay=0.0 | 「私はどういただね。」 | ローカル世代 `origin-autonomous-cycle69-eos_weight-8.0--kernel153558139-cycle69--434d9219101a` / `8ef38464132c584c689c5428713231c0a5d98cc3f9632dcc66e4c1adf6c931e2` |
| 70 | 67.01 | 56.32 | 3.850 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=identity_diverse, weight_decay=0.0 | 「私はありません。」 | ローカル世代 `origin-autonomous-cycle70-bold_continuation_weight-2.0--kernel153558139-cycle70--02371591ee5d` / `f9a14003fa1a306b7dd1631894da7d3a039bc238fcb5f5a9b7f82127b2650350` |
| 72 | 65.25 | 56.74 | 3.861 | 0.033 | eos_weight=5.0, response_start_weight=1.75, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, weight_decay=0.0 | 「私はありません。」 | ローカル世代 `origin-autonomous-cycle72-response_start_weight-1.75--kernel153558139-cycle72--c262b7afe732` / `b65fcad305c7962197e0850b1ea283adfcd5600da353bc50caf40d7d2260b7b5` |
| 77 | 66.11 | 55.38 | 4.130 | 0.033 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, weight_decay=0.0, lr_schedule=cosine | 「もちろん、私はありますね。」 | ローカル世代 `origin-autonomous-cycle77-lr_schedule-cosine--kernel153558139-cycle77--0518a594731b` / `49f03d1906bee9b50ceb62788613c31d1c4c07d83ddb757446fcf2d5bab2caf0` |
| 81 | 48.86 | 50.48 | 3.864 | 0.1 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, weight_decay=0.0, label_smoothing=0.05 | 「私はあなたのだね。」 | ローカル世代 `origin-autonomous-cycle81-label_smoothing-0.05--kernel153558139-cycle81--6da82399dc06` / `89723f0470eb2ee2528039b25fd4d7a41ce4a940e953d001399d4c3e2571d231` |
| 82 | 69.48 | 57.29 | 3.855 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, weight_decay=0.0, response_start_tokens=4 | 「私はありません。」 | APIブランチ `checkpoints/cycle82/` / `e19e2219c3aff161a8bc26a5eea32c860ace91ad9425bc20f21d2186b662e3f2` |
| 83 | 57.44 | 52.12 | 3.899 | 0.1 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=11, data_profile=identity_diverse, weight_decay=0.0 | 「私はあなたのだね。」 | ローカル世代 `origin-autonomous-cycle83-epochs-11--kernel153558139-cycle83--cff8a2153b65` / `ebce23f2bd955a13541f187bc6883bd7ef54e8b2d0517606e5901111d0a6b871` |
| 84 | 60.62 | 54.46 | 3.784 | 0.033 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, weight_decay=0.0, learning_rate=0.00025 | 「私はあなたのだね。」 | ローカル世代 `origin-autonomous-cycle84-learning_rate-0.00025--kernel153558139-cycle84--85cb61db7d0f` / `d6434e34b80905e14dfa7375e79afe9737b129364f70560f2275328f08265eae` |
| 89 | 50.99 | 51.21 | 3.888 | 0.067 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, weight_decay=0.0, label_smoothing=0.1 | 「私はあなたのだね。」 | ローカル世代 `origin-autonomous-cycle89-label_smoothing-0.1--kernel153558139-cycle89--9adab669fd67` / `b9d8f77b4d51978ca734fe8b17c21f9bf72b7019e0de5ba21e48f40ab3059f3b` |
| 90 | 68.68 | 56.77 | 3.857 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, weight_decay=0.0, response_start_tokens=8 | 「私はありません。」 | ローカル世代 `origin-autonomous-cycle90-response_start_tokens-8--kernel153558139-cycle90--ae942121678c` / `6deca3c5225cc2b89229213a615308168a9cc87f22326eeb7eba32871a3b333a` |
| 91 | 58.93 | 51.81 | 3.827 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=13, data_profile=identity_diverse, weight_decay=0.0 | 「私はありません。」 | ローカル世代 `origin-autonomous-cycle91-epochs-13--kernel153558139-cycle91--110948e53d26` / `eebf7c37d2ba6c434f386517c66442b5f7fe3b180c37fb0c6f28eaecebbeb2bb` |
| 92 | 55.77 | 52.60 | 3.692 | 0.067 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, weight_decay=0.0, learning_rate=0.00035 | 「私は私に答えを伝えるよ。」 | ローカル世代 `origin-autonomous-cycle92-learning_rate-0.00035--kernel153558139-cycle92--fb67d9d59af0` / `5c0c7a65b7a35b1ad4c2d25f05514999093be7a51bb1e935546f4599364bee04` |
| 95 | 62.91 | 55.27 | 3.855 | 0.067 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, weight_decay=0.0, response_start_tokens=0 | 「私はありません。」 | ローカル世代 `origin-autonomous-cycle95-response_start_tokens-0--kernel153558139-cycle95--4a47ac13d44f` / `9fabb976d31138ef18ff2c7880cade5cad6d683f43715f6d94c7d980931b9b46` |
| 101 | 50.88 | 52.90 | 3.869 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_boost_mid5, weight_decay=0.0, response_start_tokens=4 | 「私はORIGINというAIですが、私はORIGINというAIです。」 | ローカル世代 `origin-autonomous-cycle101-data_profile-identity_boost_mid5--kernel153558139-cycle101--1098b1836e3a` / `fa477ab83f06b3a92c14cb9ab2b0ff6877ef44d970f853cebfbf83e80b649a94` |
| 105 | 66.48 | 55.61 | 3.852 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_diverse, weight_decay=0.05, response_start_tokens=4 | 「私はあなたのだね。」 | ローカル世代 `origin-autonomous-cycle105-data_profile-identity_diverse--kernel153558139-cycle105--c3062c1836a9` / `7e7512b855628355a18494308b740cd6b3fe39e3fd9a5f1c22ccc60c4aa903dc` |
| 119 | 58.86 | 55.35 | 3.879 | 0.1 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_intro, weight_decay=0.0, response_start_tokens=4, dropout=0.15 | 「私はORIGINというAIです。」 | ローカル世代 `origin-autonomous-cycle119-data_profile-identity_intro--kernel153558139-cycle119--7742fd78820a` / `8246b4abdb6bd126e161915ac265bf00a57e37426d332344a02f21ee9d61afcd` |
| 120 | 63.25 | 56.56 | 3.845 | 0.1 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=identity_intro, weight_decay=0.0, response_start_tokens=4 | 「私はORIGINというAIです。」 | ローカル世代 `origin-autonomous-cycle120-data_profile-identity_intro--kernel153558139-cycle120--90321272d4c5` / `45e42208970f70c77c3e1c3d1727ac0f4327c18fa5ddbb80cc4f42ccda996820` |
| 121 | 60.90 | 53.91 | 3.880 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_intro_lite, weight_decay=0.0, response_start_tokens=4, dropout=0.15 | 「私はORIGINというAIです。」 | ローカル世代 `origin-autonomous-cycle121-data_profile-identity_intro_lite--kernel153558139-cycle121--9b1189559c12` / `b91d48ee9e8663ecaeff334ded95ec2c74be24abd34b7d138241a50fffec4353` |
| 122 | 74.10 | 63.66 | 3.864 | 0.033 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_intro_strong, weight_decay=0.0, response_start_tokens=4 | 「私はORIGINというAIです。日本語で会話したり、私はORIです。」 | APIブランチ `checkpoints/cycle122/` / `c71666830e5fc39f587e0678864f569f4db8e26cd1970b9cc6864f87718d0874` |

| 127 | 53.63 | 49.41 | 3.849 | 0.067 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=identity_intro_lite, weight_decay=0.0, response_start_tokens=4 | 「私はい、私はい、私はい、私はORIGINというAIです。」 | ローカル世代 `origin-autonomous-cycle127-data_profile-identity_intro_lite--kernel153558139-cycle127--ff2b016747b0` / `c931dc152c12baaab3dcaf3b16cf13f8a422da7868e1481e1b227b8db185cb94` |

| 128 | 67.29 | 57.41 | 3.880 | 0.033 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=identity_boost_mid, weight_decay=0.0, response_start_tokens=4, dropout=0.15 | 「私はORIGINというAIです。」 | ローカル世代 `origin-autonomous-cycle128-data_profile-identity_boost_mid--kernel153558139-cycle128--b90bc3b69500` / `81e6435d6ad7dadf2e229bf0c98e3ae724b035b5f1d5a25e1577d2fd1ce1ac2f` |

| 136 | 69.08 | 63.54 | 3.861 | 0.067 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.5, epochs=12, data_profile=capability_contrast_strong, weight_decay=0.0, response_start_tokens=4 | 「日本語で会話したり、質問に答えたりできます。」 | ローカル世代 `origin-autonomous-cycle136-data_profile-capability_contrast_strong--kernel153558139-cycle136--7ba85b97139b` / `dfe32f44629e6eaa9cce6b207c7d0453b5d804b7b3c0ef21ccb0a130d9aefc90` |

| 137 | 75.14 | 64.27 | 3.829 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=capability_contrast_daily, weight_decay=0.0, response_start_tokens=4 | 「私はORIGINというAIです。」 | APIブランチ `checkpoints/cycle137/` / `0d15ee6f67c94eed2ec2eed11ae78b2cd5ab57e7989bd19dff2fd2ed001660b5` |
| 138 | 75.98 | 64.84 | 3.817 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=capability_contrast_daily, weight_decay=0.05, response_start_tokens=4 | 「私はORIGINというAIです。」 | APIブランチ `checkpoints/cycle138/` / `0c55cb5edc54abe701e82cfee4ff2b0fccbda21700ae7ae0bad6babc0f558585` |
| 141 | 71.28 | 61.92 | 3.872 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=capability_contrast_strong, weight_decay=0.05, response_start_tokens=4, dropout=0.15 | 「私はORIGINというAIです。」 | ローカル世代 `origin-autonomous-cycle141-data_profile-capability_contrast_strong--kernel153558139-cycle141--5fa979b5ee3a` / `9d918fb714ad8d08ca3ee3142e3df5f16d2cb9347b637b892f25c410857cb4ed` |
| 142 | 73.20 | 65.20 | 3.851 | 0.033 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=11, data_profile=capability_contrast_daily, weight_decay=0.05, response_start_tokens=4 | 「私はORIGINというAIです。」 | ローカル世代 `origin-autonomous-cycle142-data_profile-capability_contrast_daily--kernel153558139-cycle142--e999078c5e07` / `0d3f47ebdebf6c8b99285c69c3767d352562a1f3dad1f0cf11748a0d0c0df80c` |
| 143 | 65.30 | 58.43 | 3.824 | 0.133 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=capability_contrast_daily, weight_decay=0.05, response_start_tokens=4, label_smoothing=0.05 | 「私はORIGINというAIです。」 | ローカル世代 `origin-autonomous-cycle143-data_profile-capability_contrast_daily--colab-cycle143--16c6a02aa87d` / `fdc977f247e39a5a4979c77aec511e6a94413d26215860d02e3c5900eefb00c4` |
| 145 | 52.84 | 54.73 | 3.711 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=capability_contrast_daily, weight_decay=0.05, response_start_tokens=4, batch_size=8 | 「私はORIGINというAIです。」 | ローカル世代 `origin-autonomous-cycle145-data_profile-capability_contrast_daily--colab-cycle145--cab648dc0f23` / `ee4aa6181511291d4b84f606b8677cddd6a1ccc927221b611963aeebf4bf2f4e` |
| 148 | 75.65 | 64.28 | 3.825 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=capability_greeting_daily, weight_decay=0.05, response_start_tokens=4, seed=47 | 「日本語で会話したり、質問に答えたりできます。」 | ローカル世代 `origin-autonomous-cycle148-data_profile-capability_greeting_daily--colab-cycle148--fe29833cff4e` / `fcc9ba43a0d59223f3493735c3ed0dcd372b0f37be38adfea89f0cb9324702ba` |
| 149 | 75.10 | 65.47 | 3.816 | 0.033 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=advice_daily, weight_decay=0.05, response_start_tokens=4 | 「私はORIGINというAIです。」 | ローカル世代 `origin-autonomous-cycle149-data_profile-advice_daily--kernel153558139-cycle149--2673301afceb` / `ddc9b55bf679138c287d14fa8300c193aba8d50c23ade43110658c3668a0af2e` |

| 151 | 72.23 | 66.96 | 3.829 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=advice_strong, weight_decay=0.05, response_start_tokens=4 | 「日本語で会話したり、質問に答えたりできます。」 | ローカル世代 `origin-autonomous-cycle151-data_profile-advice_strong--kernel153558139-cycle151--efd1a9a93f0d` / `989b57568c50f71be76f75519704e1870e093c2e978edd50e8443911ba5eef75` |

| 152 | 80.08 | 68.15 | 3.701 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=advice_daily, weight_decay=0.05, response_start_tokens=4, batch_size=8 | 「私はORIGINというAIです。」 | APIブランチ `checkpoints/cycle152/` / `e2f3de5ebde8c7f8ed8ee9d4de138032d92a6ce63dfefdf51cbe6387472ade12` |
| 154 | 88.06 | 72.65 | 3.751 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=advice_strong, weight_decay=0.05, response_start_tokens=4, batch_size=8, dropout=0.15 | 「日本語で会話したり、話を聞いたりできます。」 | ローカル世代 `origin-autonomous-cycle154-data_profile-advice_strong--colab-cycle154--5bfa451e3863` / `d25dc9c9056a86a8c5bd0c2beac642d709afaa6771980eb9dd17bf12f4468472` |
| 155 | 77.41 | 67.50 | 3.781 | 0.1 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=11, data_profile=advice_daily, weight_decay=0.05, response_start_tokens=4, batch_size=8, dropout=0.15 | 「お手伝いします。何か手伝って欲しいことはありますか？」 | ローカル世代 `origin-autonomous-cycle155-data_profile-advice_daily--colab-cycle155--5cef5ae9350b` / `727496ca2acc931fbc465945c81b3bd99844d2c72ede9c660fca33e583fa497f` |
| 156 | 53.44 | 59.60 | 3.756 | 0.133 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=advice_contrast, weight_decay=0.05, response_start_tokens=8, batch_size=8, dropout=0.15 | 「日本語で会話したり、質問に答えたりできます。」 | ローカル世代 `origin-autonomous-cycle156-data_profile-advice_contrast--kernel153558139-cycle156--858f4b7da023` / `463aa32b011e6c799d4ac63fd4fcb3044fe9de7ffe05c5f8ed085b20a81f026b` |
| 157 | 78.16 | 66.70 | 3.728 | 0.0 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=advice_daily, weight_decay=0.05, response_start_tokens=4, batch_size=8, dropout=0.15, label_smoothing=0.05 | 「私はORIGINというAIです。」 | ローカル世代 `origin-autonomous-cycle157-data_profile-advice_daily--kernel153558139-cycle157--1cc078ad3f57` / `07f046959d60739c2ae636433aa54c758ca8261e90d7f191b17a7e251b189659` |

| 160 | 60.12 | 63.51 | 3.752 | 0.133 | eos_weight=5.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=advice_contrast, weight_decay=0.05, response_start_tokens=4, batch_size=8, dropout=0.15 | 「日本語で会話したり、質問に答えたりできます。」 | ローカル世代 `origin-autonomous-cycle160-data_profile-advice_contrast--kernel153558139-cycle160--655dd88b1c0d` / `66d109753e2f990b3a1c1cbf10f963e2b456da224e4683251d73fe698457c0b1` |

| 161 | 74.70 | 65.35 | 3.723 | 0.033 | eos_weight=6.0, response_start_weight=1.5, bold_continuation_weight=2.0, epochs=12, data_profile=advice_daily, weight_decay=0.05, response_start_tokens=4, batch_size=8, dropout=0.15 | 「私はORIGINというAIです。」 | ローカル世代 `origin-autonomous-cycle161-data_profile-advice_daily--kernel153558139-cycle161--4a1cffa10ea7` / `6b6ecdd4ace29e4e33eea1a872319a7ad9439eb8d3ee9046e60d2dcf6ae88396` |

判定はいずれもNEEDS_DECISIONまたはGATE_REJECTEDで、ゲート合格ではありません。
selection_scoreは日本語品質スコアから崩壊・上限ペナルティを引いた選定指標です。
