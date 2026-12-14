# Architect 1.1 完成基準

## 目的

ORIGINの基礎機能を、定義した範囲で検証可能な完成状態にし、Architect 1.1として固定する。完成率は項目の存在数ではなく、実装・自動テスト・実行確認・制限の明記を満たした項目だけを計上する。

証明器V1は、READMEに定義した10項目の範囲で100%（CI確認済み）。任意の一階論理や完全な数学証明を意味しない。

## 現在の検証済み完成度

| 領域 | 完成度 | 達成項目 | 判定 |
|---|---:|---:|---|
| 学習・データ処理パイプライン | **100%** | 10 / 10 | 完了 |
| ニューラルネットワーク・Transformer基盤 | **100%** | 10 / 10 | 完了 |
| 証明器V1 | **100%** | 10 / 10 | 完了 |

各領域の100%は、この文書に列挙した項目について実装・回帰テスト・実行確認・制限事項の明記を確認した結果です。定義範囲外の機能や、商用LLM相当の能力まで完成したという意味ではありません。

## A. 学習・データ処理パイプライン — 100%の条件

各項目は、実装に加えて対応する自動テストとCI成功が必要。

1. TXT / JSONLの入力、文字コード異常・不正レコードの扱い。
2. 正規化、長さ・文字品質フィルター、重複排除と除外理由の集計。
3. 再現可能なTrain / Validation / Test分割。小規模データでも分割不足を明示し、可能な場合は各splitを確保する。
4. 文書・会話単位の分割と、重複データ・同一会話ターンによるsplit間リーク防止。
   - 通常コーパスでも同一出典グループが複数splitへ分散しないことを保証し、監査時にsource-group digestの交差を検出する。
5. TokenizerをTrainデータだけで学習し、Validation / Testの内容を語彙構築へ混入させない。
6. 会話のrole境界、assistantのみの教師ターゲット、専用EOSの整合性。
7. Validationによる品質ゲート、候補不採用時のモデル・Optimizer状態の復元。Testは最終評価専用。
8. チェックポイント、Tokenizer、学習履歴、データ指紋の再現可能な保存と復元。
   - 会話SFTのcheckpointにTrain / Validation / TestそれぞれのSHA-256を保存し、再開時はTokenizer一致に加えて3分割すべてのデータ指紋一致を確認する。
9. ファイル入力から学習・評価・チェックポイント出力までの一括実行と失敗時の明確な診断。
10. 大規模入力時のメモリ・処理時間測定、異常入力・中断・再実行・成果物整合性の検証。重複索引のメタデータはディスクへ退避し、RAM使用量をコーパス文書件数に比例させない。

### 今回の変更

- コーパス取り込み時、最初の3件の採用済み・重複除外後文書をTrain / Validation / Testへ1件ずつ割り当てる。3件未満の場合は不足splitをレポートに明示する。
- レポート形式をversion 2へ更新し、splitごとの件数、空split、学習用3分割の準備状態を出力する。
- 小規模データのsplit保証と、3件未満の不足報告を回帰テストに追加。

この変更は小規模コーパスの分割欠落を防ぐ改善であり、パイプライン全体の100%認定ではない。

- コーパス出力ファイルごとにSHA-256・バイト数・JSONLレコード数を記録し、verify_corpus_artifactsで後から改変や欠損を検出できるようにした。
- 会話データに任意のgroup_idを保持し、同一出典・同一元文書から派生した会話を同じsplitへまとめる。監査時にもgroup_idのハッシュだけを使ってsplit間リークを検出し、識別子そのものは監査レポートへ出さない。
- 会話Train / Validation / Testの各JSONLにもSHA-256・バイト数・レコード数のマニフェストを原子的に保存し、学習前の読み込み時に改変・欠損を拒否する。マニフェスト未導入の旧データは互換扱いとして明示する。
- 分割の更新開始時に中断マーカーを作成し、成果物検証完了後にのみ削除する。途中停止した分割は学習で読み込めないようにし、再生成を要求する。
- テキストファイル読み込みをコンテキスト管理下に置き、ファイルハンドルを確実に閉じるようにした。
- コーパス取り込みのSHA-256重複索引をPythonのメモリ内setから一時SQLiteデータベースへ移行し、ページキャッシュを2 MiBに制限。取り込み後は一時DBを削除し、文書件数に比例したハッシュ集合をRAMへ保持しない。
- 通常Transformer学習CLIもprepared corpusの `corpus_report.json`、split出力先、SHA-256・バイト数・レコード数を検証。中断マーカー、欠損・改変、マニフェストの別パス参照を拒否し、意味監査の前後で同じファイル指紋を再照合する。
- `train_origin.py` はValidationで候補checkpointを保存する直前、Test評価の前後に同じsplit指紋を再検証し、学習途中のデータ差し替えで候補が公開されないようにする。checkpointへsplit SHA-256と学習seedを記録する。
- 3つのsplitを個別に置換する間は`.corpus_ingestion_in_progress`を保持し、レポートが保存されるまで検証を拒否。置換途中の障害後も古いレポートを誤って有効扱いせず、再実行で復旧できるテストを追加。
- 1,200件のユニーク文書と重複120件を使うディスク索引の回帰テスト、および大規模入力の時間・Python追跡メモリを測るベンチマークCLIを追加。
- TXT / JSONLの入力ファイルはUTF-8全体を64 KiB単位で先行検査し、末尾の不正byteによって同一ファイルの前半文書だけが部分採用されることを防ぐ。出力先は絶対パスでレポートへ保存し、作業ディレクトリ変更後も成果物検証を再現できる（PR #21をmainへ統合し、PR CI・統合後CIで確認済み）。

### A. パイプライン追加検証
- 準備済みJSONLを1行ずつ読むiteratorを追加し、既存のlist readerは互換APIとして維持。
- Train / Validation / Testのprepared corpusを学習CLIで全件list化せず、Byte-BPEのfrom_stream・再オープン可能なTextBatchLoader・逐次評価へ接続。
- split内の正規化後重複排除も一時SQLiteで行い、Python側に文書ハッシュ集合を保持しない。
- TextBatchLoaderのcallable document factoryは毎epochに新しいiteratorを開くことを検証し、同じone-shot generatorを再利用する誤実装を拒否。
- evaluate / evaluate_lossはサンプルを一度だけ消費し、集計値のみ保持。Validation/Testサンプル全件のメモリ展開を回避。
- 対話SFTも準備済みJSONLを逐次読み込み、Byte-BPEのストリームfit・assistant-only target iterator・bounded shuffle mini-batch・train_streaming・Validation/Test単一パス評価に接続する。会話全件とサンプル全件をPythonメモリへ展開しない。
- 対話SFTの品質ゲートはValidation factoryをbaseline/candidateごとに再オープンし、拒否時はモデル・Optimizer・RNG状態を復元する。コンテキスト被覆率の正確なpercentileは一時SQLiteに保存して算出。
- 通常コーパスのTXT / JSONLも出典グループ単位でTrain / Validation / Testへ割り当て、同一グループが複数splitへ混在した場合は監査で拒否する。TXTは同一ファイル単位、JSONLはgroup_id / sourceを優先し、どちらも出典IDそのものではなくSHA-256を成果物へ保存する（PR #28をmainへ統合し、PR CI・統合後CIで確認済み）。
- SFTのTrain / Validation / TestファイルSHA-256を学習前後で再検証し、split改変時は候補の来歴を無効として失敗させる。監査ログはsplit hashesを保持し、個別テキストhash一覧を生成しない。
- SFT候補checkpointの公開はTrain / Validation / Testの最終SHA-256検証後に限定する。学習中のデータ改変・評価異常があればbaseline checkpointを維持し、未検証候補を保存しない。
- 対話SFTのbounded shuffleは絶対epoch番号とseedからepochごとの異なる順序を再現。checkpointへ完了epoch数とseedを保存し、再開時は同じseedを要求して次のepochから続行する。Validation quality gateが候補を却下した場合、モデル・Optimizer・完了epoch数を進めない。 再開時は3分割指紋・Tokenizer・モデル構成・batch size・learning rate・quality gate設定も一致させ、不完全な旧metadataのcheckpointを拒否する。
- 通常・ストリーミング両方のValidation quality gateで、改善閾値にNaN / Infinity / float演算範囲外の整数が入ることを拒否し、評価や学習を開始する前に設定エラーを返す。

## B. ニューラルネットワーク・Transformer基盤 — 100%の条件

1. トークナイザー・Embedding・位置情報の入出力契約と保存形式。
2. Causal Attentionが未来情報を参照しないことのテスト。
3. Multi-Head Attentionの形状、マスク、学習可能射影のテスト。
4. Transformer Blockの残差接続、LayerNorm、FFNの前向き計算。
5. Embeddingから出力ヘッドまでの全パラメータの誤差逆伝播。
6. 主要な入力・Attention・FFN・LayerNorm・Embedding勾配の有限差分検証。
7. 複数Blockのend-to-end学習と勾配伝播。
8. ミニバッチ、Gradient Clipping、SGD / Adam、学習率スケジュールの再現可能な更新。
9. チェックポイントの保存・復元・旧形式互換性・Optimizer状態の継続学習。
10. 固定seedの学習ベンチマーク、学習前後の損失評価、CPU基準実装と任意PyTorch backendの統合検証。
   - benchmark_trainingは固定seed・batch size別に学習前loss、最終epoch loss、学習後評価loss、経過時間、samples/secをJSON出力し、同一設定でloss metricsが再現する単体テストを実行する。
   - CIはJSONベンチマーク結果を30日間のworkflow artifactとして保存し、PR / release candidateごとの数値を後から比較できるようにする。

### 今回の検証・強化

- Transformer Block単体は全12パラメータ群、モデル全体はEmbedding・出力層・2層Transformerの全12群×2層を中心差分で照合する回帰テストを追加。繰り返し出現するTokenのEmbedding勾配集約と、3層までの勾配伝播も確認する。
- 独立したMulti-Head Attentionの学習経路についても、Query / Key / Value / Output各射影の全要素を中心差分で照合する。逆伝播が完了する前に出力射影を更新しない順序を保証し、非有限・不正な学習率を拒否する。
- Transformer checkpointをversion 7へ更新。SHA-256チェックサムでパラメータ・Tokenizer・Optimizer状態・学習履歴・学習データメタデータの偶発的破損を検出する。
- チェックポイントは同じディレクトリに一時ファイルを書き、flush・fsync後に原子的に置き換える。置換失敗時に既存ファイルを保持する回帰テストを追加。
- 学習履歴とTrain / Validation / Testのデータ指紋、Tokenizer学習split、学習設定をcheckpointへ保存・復元。再開時にsplitが差し替えられていた場合、Tokenizer語彙が同じでも学習を拒否する。
- checkpointの重み・Optimizer数値に対してshapeだけでなく有限値検証を追加。古いversion 1〜5形式の読み込み経路は維持する。
- Transformer本体のコンストラクタ・train・fitで、学習率、Gradient Clipping、学習率スケジューラの値が有限な数値かを検証する。NaN / Infinityによる重み破損を防ぎ、異常設定を更新開始前に拒否する。
- TransformerBlock / Multi-Head Attentionの直接APIでも次元を正の整数に限定し、LayerNorm epsilon、Affine係数、学習率、Gradient Clippingに有限値検証を適用。巨大整数を含む範囲外値・NaN / Infinityを更新前に拒否する。
- Transformer本体のvocabulary / context / model / head / layer / FFN dimensionsとtrain / fitのepoch数を正の整数として検証し、0 headsの除算例外や小数epochを防止。
- 低レベルAttention APIの位置次元を厳密な整数に限定し、bool・数値文字列・非有限値・浮動小数点演算で表現できない巨大整数を拒否。Attention scoreが有限入力からoverflowした場合もsoftmaxへNaNを伝播させず、明確な例外で停止する回帰テストを追加。
- 学習epochごとに元のサンプル順から独立したシャッフルコピーを作成。checkpointに保存したRNG状態・Adam状態と合わせ、複数回のtrain()呼び出しを挟んだ再開でも連続学習と同じ更新になることを2層モデルで検証。

SHA-256は偶発的な破損や差し替えの検出用であり、署名付きの真正性証明ではない。

100%はこのリポジトリの基準Transformer実装と検証範囲の完成を意味する。大規模GPU学習、商用LLM相当の品質、意味理解の完成を意味しない。

## A・B領域の統合検証証跡

- 通常コーパスの出典グループ単位分割は [PR #28](https://github.com/Rihiii/Origin-Project/pull/28) をmainへ統合済み。統合後main CIで回帰テストを確認。
- 通常コーパス学習CLIのmanifest / snapshot enforcementは [PR #33](https://github.com/Rihiii/Origin-Project/pull/33) をmainへ統合済み。PR CIと統合後main CIの両方で確認。
- 対話SFTのepoch単位bounded shuffle・seedとepochからの順序再現・checkpoint再開は [PR #32](https://github.com/Rihiii/Origin-Project/pull/32) をmainへ統合済み。PR CI [49361220579](https://github.com/Rihiii/Origin-Project/actions/runs/49361220579) と統合後CIで確認。
- リリース候補コードコミット：`2e5a742396f4582ed287388a180d0d2e891e8a01`（PR #33までの成果物整合性ガードを含む）。
- 統合後main CI：[run 49362858307](https://github.com/Rihiii/Origin-Project/actions/runs/49362858307) は成功。ユニットテスト852件を実行し、833件成功・19件スキップ・失敗0件。標準環境で省略されたoptional PyTorch依存テストとは別に、PyTorch backendジョブの23件もすべて成功。
- Transformer学習、BPE / Byte-BPE、データ品質、コーパス取り込み、対話データ・対話学習、品質ゲート、メモリ、文章生成、ミニバッチ学習など、workflow内の主要デモとベンチマーク工程がすべて成功。
- ベンチマーク成果物：`origin-training-benchmark-49362858307`（Artifact ID `16793969598`）。2027-01-13までGitHub Actionsから取得可能。

## C. Architect 1.1 リリースゲート

- [x] A・Bの各項目が実装済み
- [x] 対応する回帰テストが追加済み
- [x] 全ユニットテストが成功（852件実行、833件成功、19件スキップ、失敗0件）
- [x] 学習・データ処理・Transformerの主要デモが成功
- [x] PyTorch backend統合テストが成功
- [x] 再現可能なベンチマーク結果と制限事項を記録
- [x] READMEの進捗値と実際の検証結果が一致
- [x] リリース候補コミットを固定し、CI成功を確認（`2e5a742396f4582ed287388a180d0d2e891e8a01` / [CI run 49362858307](https://github.com/Rihiii/Origin-Project/actions/runs/49362858307)）

**Architect 1.1 判定：完成（2026年12月15日）。**


すべてを満たした時点でArchitect 1.1完成とする。その後の新機能・性能改善は1.1の基準値を保ったまま、次の開発段階として積み上げる。
