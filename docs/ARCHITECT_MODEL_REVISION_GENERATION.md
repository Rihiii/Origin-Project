# Architect改訂案のモデル生成

## 目的

ORIGIN自身のTransformerモデルとTokenizerを使い、Architectの通常の候補がホスト提供テストに合格しなかった場合に、改訂仕様と実装案を生成します。外部LLM APIへの依存はありません。

この経路はArchitect 1.1の完成基準を変更するものではなく、次期段階の任意機能です。checkpointを読み込んでhandlerへ渡すのはホスト側の責務です。

## 有効化

`create_reasoning_architect_handler` に `revision_candidate_provider` を明示的に渡した場合だけ動作します。Providerは、通常のArchitectが返した計画や失敗診断を参考にして、改訂候補を返すホスト側関数です。

候補には少なくとも次の値が必要です。

- `candidate_id`：空でない候補識別子
- `is_verified: false`：未検証であること
- `proposal_status: "proposed_unverified"`：提案状態であること
- `automatic_execution: false`：自動実行を禁止
- `automatic_knowledge_promotion: false`：自動知識昇格を禁止
- `validation_cases`：最大20件の言語別ケース。各case IDは一意で、evaluation splitは `principle_revision_validation`

## 生成手順

1. ORIGINモデルが仕様JSONを生成します。候補ID、言語、検証ケースID、目的、変更対象ファイル、対象symbol、前提条件、事後条件、制約、未解決の仮定を検査します。
2. 仕様に記載された `affected_files` と完全一致するファイル集合だけを生成可能にします。候補ID・言語の省略や不一致は受け付けません。
3. 生成されたsource path、拡張子、予約領域、パス階層、ファイルサイズ、全体サイズ、NUL文字、大小文字を無視したパス衝突を検査します。
4. 仕様とファイルmanifestにSHA-256を付与し、ファイルmanifestには仕様digestも記録します。
5. 成果物を `generated_unverified` として返します。

## リソース上限

| 対象 | 上限 |
|---|---:|
| 候補コンテキスト | UTF-8で16,000 bytes |
| 検証ケース | 20件 |
| 生成ファイル | 40件 |
| 単一ファイル | 128,000 bytes |
| 成果物全体 | 256,000 bytes |
| パス長 | 240文字 |
| パス階層 | 12階層 |

## 安全境界

- 生成コードは通常の信頼済み評価器へ渡しません。
- 生成コードを実行しません。テストファイルやテストハーネスも生成ファイルに含めません。
- `execution_authorized` と `automatic_knowledge_promotion` は常にfalseです。
- 自動マージ、自動checkpoint昇格、自動学習データへの登録は行いません。
- Providerの出力とモデル生成物は未信頼入力として扱います。
- JSON不正、context超過、ID不一致、パス不一致はfail closedで拒否します。

## テストと既知の制限

`tests/test_architect_model_generation.py` は、仕様とファイル生成の契約、ID結合、パス安全性、サイズ上限、digest結合をFake generatorで検査します。`tests/test_architect_reasoning.py` は通常の評価経路から生成案が分離されていることを検査します。

これらは実checkpointの文章品質、コードの意味的正しさ、コンパイル成功、実行安全性を証明しません。小規模・未学習checkpointではJSONを生成できない場合があります。実運用前にホスト管理の信頼済みテストカタログ、Docker等の隔離評価、レビュー担当者の承認、独立したcheckpoint昇格ゲートを接続する必要があります。