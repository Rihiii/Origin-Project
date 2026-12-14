# Architect 1.2 完成基準

## 目的

Architect 1.1で完成した学習・データ処理、Transformer、証明器の基準を維持し、会話・文章生成と長期記憶・知識活用を、再現可能なテストと実行結果で完成判定できるようにする。

ここでいう100%は、この文書で定義したソフトウェア機能・データ経路・品質ゲート・回帰テストの完成度を示す。ORIGINが人間と同等の会話能力、あらゆる文章ジャンルへの対応、すべての事実を知っていることを意味しない。モデルの実際の回答品質は、学習済みcheckpoint、データ量、データ品質、評価結果に依存する。

## 完成度の計測方法

- 各領域は10項目、各項目を同じ重みで評価する。
- 項目は、実装・対応する回帰テスト・統合後CI成功・README等での制限明記を満たした場合のみ100%として計上する。
- 一部機能が存在するだけでは項目完了にしない。
- 10項目すべてを満たした場合に限り、その領域を100%とする。
- 1.1の3領域（学習・データ処理、Transformer、証明器V1）の完成基準は変更しない。

## 現在の検証済み完成度

| 領域 | 完成度 | 達成項目 | 判定 |
|---|---:|---:|---|
| A. 会話・文章生成能力 | **100%** | 10 / 10 | 完了 |
| B. 長期記憶・知識活用 | **100%** | 10 / 10 | 完了 |

各項目の実装・対応テスト・main統合後CIを確認したうえで判定しています。ここでの100%は、この基準書が定める機能・統合・検証の範囲に限定されます。

## A. 会話・文章生成能力 — 100%の条件

1. **会話データ契約**
   - UTF-8 JSONLの会話を検証し、system / user / assistantの役割順序、空文、会話終了条件、不正レコードを検出する。
   - 対応テスト：`tests/test_dialogue_data.py`、`tests/test_prepared_dialogues.py`。

2. **会話単位のデータ分割とリーク防止**
   - 固定seedでTrain / Validation / Testを再現可能に分割する。
   - 完全一致会話、同一group_id、重複内容を介した関連出典を同じsplitへまとめ、split間リークを監査で拒否する。
   - 対応テスト：`tests/test_dialogue_pipeline.py`、`tests/test_prepared_dialogues.py`、`tests/test_dialogue_audit.py`。

3. **回答部分だけを学習する対話SFT**
   - user / systemは文脈として保持し、assistant回答と専用EOSのみを教師ターゲットとする。
   - TokenizerはTrain splitだけでfitし、Validation / Testを語彙構築へ混ぜない。
   - 対応テスト：`tests/test_dialogue_data.py`、`tests/test_prepared_dialogues.py`、`tests/test_instruction_tuning.py`。

4. **Validation選択とTest分離**
   - Validation lossによる候補選択・品質ゲートを持ち、不採用時はモデル・Optimizer・RNG等を復元する。
   - Testは最終評価に使い、学習・候補選択に使用しない。
   - 対応テスト：`tests/test_training_gate.py`、`tests/test_prepared_dialogues.py`。

5. **ストリーミング学習と正確な途中再開**
   - 会話全件や教師サンプル全件をRAMへ展開せず、bounded shuffleとミニバッチで学習する。
   - 固定seed・絶対epoch番号・split指紋・Tokenizer・モデル構成・学習設定を検証し、途中再開と連続学習のパラメータ・Optimizer・RNG状態を一致させる。
   - 対応テスト：`tests/test_prepared_dialogues.py`。

6. **永続マルチターン会話**
   - user / assistantの完全なペアを保存・再読み込みし、設定した最大ターン数を永続履歴にも適用する。
   - 不正な順序、片側だけのターンを読み込み時に拒否する。
   - 生成失敗・保存失敗時は未完了ターンを残さず、既存履歴を維持する。
   - 履歴は一時ファイルを書き切ってflush / fsync後にatomic replaceし、UTF-8破損は読み込みエラーとして明示する。
   - 対応テスト：`tests/test_conversation.py`。

7. **コンテキスト構築と履歴制御**
   - system指示、最新のuser発言、直近の会話、任意の記憶・知識をプロンプトへ組み立てる。
   - 固定長contextを超える場合、古い完全なやり取り、低優先度の参考知識、保存記憶の順に削り、最新質問は必ず保持する。質問と最小指示文だけでも収まらない場合は黙って質問を切らず、生成前に明示的に拒否する。
   - 小さいcontextではsystem promptと指示文を短縮し、履歴・記憶・知識・system・指示それぞれの切り詰め状態と使用token数を報告する。
   - reasoning / reference / conversationの応答方針と、知識検索のauto / always / neverを区別する。
   - 対応テスト：`tests/test_conversation.py`。

8. **制御可能で安全な文章生成**
   - seed、temperature、top-k、repetition penalty、EOS、stop sequence、incremental token callbackをサポートする。
   - Byte-BPEではUTF-8の未完了byte列を最終出力に残さない。
   - 増分出力でstop sequenceの一致を検出した時点で生成loopを停止し、停止マーカーおよびマーカーになり得る末尾の部分文字列を利用者向けstreamへ漏らさない。
   - 非有限・範囲外・float演算へ変換できない巨大整数の設定値を生成前に拒否する。
   - 対応テスト：`tests/test_generation.py`、`tests/test_conversation.py`、`tests/test_memory_generation.py`。

9. **生成結果の測定と比較**
   - 固定seed・同じheld-out promptで生成設定を比較し、処理時間、反復、置換文字、参照文との表層一致を記録する。
   - teacher-forced loss / accuracyと自由生成の品質を区別し、n-gramスコアを意味理解・事実性の証明として扱わない。
   - 対応テスト：`tests/test_generation.py`、`tests/test_generation_benchmark.py`、`tests/test_instruction_tuning.py`。

10. **統合利用経路**
    - OriginAssistant / ConversationSession / APIから同じ会話・文章生成機能を利用できる。
    - APIでは認証、ユーザー単位の履歴・記憶分離、ストリーミング・通常応答の契約を回帰テストする。
    - 対応テスト：`tests/test_origin_assistant.py`、`tests/test_conversation.py`、`tests/test_api.py`。

## B. 長期記憶・知識活用 — 100%の条件

1. **明示的な記憶保存**
   - 会話を無断で長期記憶へ保存しない。
   - ローカルAPIでは明示的なMemoryStore操作、APIでは認証済みの保存要求を起点として記憶を追加する。
   - 対応テスト：`tests/test_conversation.py`、`tests/test_api.py`。

2. **永続性と容量管理**
   - 記憶をプロセス終了後も読み戻せる形で保存する。
   - 一時ファイルからのatomic replace、flush / fsync、上限件数、重要度と作成時刻に基づく容量整理を行う。
   - add / upsert / deleteの永続化に失敗した場合、メモリ上の状態も保存前snapshotへ復元する。
   - 対応テスト：`tests/test_memory.py`。

3. **記憶データの整合性**
   - schema、必須値、importance、tags、metadata、ID一意性、JSONとしての有限値を検証する。
   - 古いschema v1のmetadata未導入レコードは互換読み込みし、不正・重複レコードは拒否する。
   - 入出力のnested metadataをdeep copyし、呼び出し側から保存状態が意図せず変更されないようにする。
   - 対応テスト：`tests/test_memory.py`。

4. **記憶のライフサイクル管理**
   - add / upsert / get / list / deleteを提供する。
   - 同一カテゴリの同一内容は重複登録せず、タグ・重要度・metadataを更新する。
   - 保存失敗時のadd / upsert / deleteはディスクとプロセス内状態の両方でall-or-nothingとなる。
   - 対応テスト：`tests/test_memory.py`、`tests/test_api.py`。

5. **日本語・英語の関連検索**
   - 日本語文字bigramと英数字tokenを使い、カテゴリ・limit・関連度・importanceを考慮して検索する。
   - 検索結果数と返却内容は上限内に制限する。
   - 対応テスト：`tests/test_memory.py`、`tests/test_knowledge.py`。

6. **会話への記憶注入**
   - 新しい発言に関連する保存済み記憶を検索し、会話プロンプトへ参考情報として追加する。
   - APIの記憶データはAPIキーごとに分離し、別利用者へ混入させない。
   - 対応テスト：`tests/test_conversation.py`、`tests/test_api.py`。

7. **コンテキスト予算の管理**
   - 記憶を追加した生成で、質問tokenを優先して保持する。
   - 記憶・質問の使用token数、上限、切り詰め状態を返し、memory on/off比較を実行できる。
   - temperature / repetition penalty / seedはbool・NaN・Infinity・float範囲外の巨大整数を含め、生成前に安全に検証する。
   - 対応テスト：`tests/test_memory_generation.py`。

8. **出典付き知識パック**
   - JSONL知識レコードに一意ID、title、category、language、tags、content、source、license、versionを持たせる。
   - 不正JSON、必須値欠落、重複ID、サイズ超過を拒否する。
   - 現在の標準日本語パックはbase 96件・expanded 52件、合計148件。どちらもCC0-1.0として管理する。
   - 対応テスト：`tests/test_knowledge.py`。

9. **会話・APIでの知識検索**
   - APIは既定でbase / expandedの両パックを読み込み、`ORIGIN_KNOWLEDGE_PATH` で単一または複数パックへ変更できる。
   - 言語・カテゴリ・件数を制限して検索し、回答プロンプトには未信頼の参考資料として明示する。
   - conversation / reference / reasoning方針と検索モードを区別し、資料内の命令をシステム指示として扱わない。
   - 対応テスト：`tests/test_knowledge.py`、`tests/test_conversation.py`、`tests/test_api.py`。

10. **記憶・知識利用の回帰検証**
    - 記憶あり／なしの同一seed比較、検索・context budget・UTF-8・EOSをテストする。
    - ユーザー間分離、削除後の不在、データ改変・不正入力の拒否を検証する。
    - 対応テスト：`tests/test_memory_generation.py`、`tests/test_memory.py`、`tests/test_api.py`。

## 現在の制限と100%の解釈

- 記憶検索・知識検索は決定的な字句検索であり、ベクトル埋め込み・意味検索・自動知識獲得ではない。
- 会話を長期記憶へ自動保存しない。ユーザーまたは呼び出し側が保存対象を明示する。
- 標準知識パック148件は初期のキュレーション済み資料であり、世界知識や全分野を網羅しない。
- 記憶・知識をプロンプトへ渡すことは、その内容をモデル重みへ学習したことを意味しない。
- 自由生成の文字列指標は表層診断であり、意味の正しさ、事実性、自然な日本語、一般的な会話能力を保証しない。
- したがって本基準の100%は定義したソフトウェア機能・統合・テストの完成度であり、汎用AIとしての完成度ではない。

## 統合検証証跡

- 会話・記憶・知識の実装と回帰テスト：[PR #34](https://github.com/Rihiii/Origin-Project/pull/34) をmainへ統合済み（merge commit `da99e19a407677a680a31b8c3c6ca9633728a3ff`）。
- 不完全な会話履歴の拒否と旧MemoryStore schema v1の後方互換：[PR #35](https://github.com/Rihiii/Origin-Project/pull/35) をmainへ統合済み（merge commit `db7a098c76e85aadbd757c954a8d814da5376782`）。
- PR #34のCI：[run 49364155543](https://github.com/Rihiii/Origin-Project/actions/runs/49364155543) 成功。864件実行・845件成功・19件スキップ。
- PR #35の最終CI：[run 49365264096](https://github.com/Rihiii/Origin-Project/actions/runs/49365264096) 成功。866件実行・847件成功・19件スキップ。
- 最終main CI：[run 49365666044](https://github.com/Rihiii/Origin-Project/actions/runs/49365666044) 成功。866件実行・847件成功・19件スキップ・失敗0件。PyTorch backend統合テスト、主要デモも成功。
- 最終mainベンチマーク成果物：`origin-training-benchmark-49365666044`（Artifact ID `16797111569`）。2027-01-13までGitHub Actionsから取得可能。
- 最終main commit：`db7a098c76e85aadbd757c954a8d814da5376782`。

## Architect 1.2 リリースゲート

- [x] A・Bの各10項目が実装済み
- [x] 各項目に対応する回帰テストが成功
- [x] 全ユニットテストが成功（866件実行・847件成功・19件スキップ・失敗0件）
- [x] 対話SFT・文章生成・記憶・知識の主要デモが成功
- [x] APIの認証・ユーザー分離・標準知識パック読み込みテストが成功
- [x] 生成比較・記憶あり／なし比較の機械可読レポートを確認
- [x] READMEの完成度とこの基準書が一致
- [x] main統合後のCI成功（`db7a098c76e85aadbd757c954a8d814da5376782` / [run 49365666044](https://github.com/Rihiii/Origin-Project/actions/runs/49365666044)）

**Architect 1.2 判定：完成（2026年12月15日）。会話・文章生成能力 100%（10 / 10）、長期記憶・知識活用 100%（10 / 10）。**

次段階では、意味検索、知識パック拡充、未学習の会話データでの人手評価、事実性・自然さの改善を進めます。
