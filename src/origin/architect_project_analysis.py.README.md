# architect_project_analysis.py の説明書

## 1. 目的

Architect が受け取った複数ファイルのソースコードについて、ファイル依存関係、Python のシンボル定義・参照、変更影響範囲、回帰テストの優先順位を調べるためのモジュールです。

このモジュールは静的解析です。プログラムを実行した結果や、コンパイラによる意味解析と同等の保証は行いません。

## 2. 主な機能

| 関数 | 役割 |
|---|---|
| `analyze_architect_project` | ファイル依存グラフ、未解決参照、循環依存を分析 |
| `analyze_architect_change_impact` | 変更前後を比較し、影響ファイルと回帰テスト候補を算出 |
| `analyze_architect_symbols` | Python の定義と明示的な import 参照を抽出 |
| `analyze_architect_symbol_impact` | Python の関数・クラス定義の変更と参照元を追跡 |
| `select_architect_regression_tests` | 関連しそうなテストを先に提示。ただし全テスト実行を必須とする |

内部関数には、言語別依存関係の抽出、Python AST 解析、他言語の字句解析、循環依存検出、識別子の正規化などがあります。

## 3. 識別子の正規化

`_identifier_tokens` は、名前を小文字の単語・数字の集合へ変換します。

- `calculate_boundary` → `calculate`, `boundary`
- `HTTPClient` → `http`, `client`
- `retry-limit` → `retry`, `limit`
- `package.service.run` → `package`, `service`, `run`

この処理は回帰テスト候補の順位付けに使います。名前が一致しても、テストが実際に対象コードを検証している証拠にはなりません。

## 4. 入力と制限

- 言語名は `normalize_language` で正規化します。
- プロジェクト入力はファイルパスとソース文字列のマッピングです。
- 解析対象は最大 `MAX_FILES = 64` ファイルです。
- ソース合計サイズは `MAX_SOURCE_BYTES = 48,000` バイトまでです。
- 対象拡張子は Python、Java、C#、C++ の各ソース形式に限定されます。
- 危険な相対パス、絶対パス、不正な区切りを拒否します。
- `__origin_tests__/` 配下はプロジェクト解析対象から除外します。

## 5. 言語ごとの対応状況

| 言語 | ファイル依存関係 | AST によるシンボル解析 | テスト優先順位 |
|---|---|---|---|
| Python | 対応 | 対応 | 対応 |
| Java | 静的ヒューリスティック | 字句ベースの型・メソッド候補 | 未対応 |
| C# | 静的ヒューリスティック | 字句ベースの型・メソッド候補 | 未対応 |
| C++ | include の静的解析 | 字句ベースの型・関数候補 | 未対応 |

Java・C#・C++は限定的な字句解析を行いますが、コンパイラASTや意味解析ではありません。対応範囲と限界は `polyglot_symbol_analysis.py.README.md` を参照してください。

## 6. 主な戻り値

### 推移的シンボル影響

`analyze_architect_symbol_impact` は、変更されたシンボルを起点に参照関係を逆向きにたどり、直接参照元だけでなく、その参照元をさらに利用する上位シンボルも候補として返します。

- `transitive_affected_symbols`: 影響候補シンボルと変更点からの最短深度
- `transitive_affected_files`: 推移的な影響候補ファイル
- `impact_chains`: 変更シンボルから影響候補へ至る参照経路
- `impact_analysis_limits`: 最大深度・ノード数・打ち切り有無

探索は循環参照を避ける幅優先探索で、深さ12・変更シンボルあたり最大500ノードに制限します。Pythonでもimport参照の静的追跡であり、実行時の呼び出し関係を完全に示すものではありません。Java・C#・C++では字句上の候補であり、意味解析ではありません。



### プロジェクト解析

Java・C#・C++では、`symbol_analysis` に字句ベースの宣言候補と参照候補が含まれます。参照候補には参照元シンボル・参照種別・行列が付き、変更影響レポートにも引き継がれます。意味解析の保証はありません。

- `files`: 解析対象ファイル
- `dependency_graph`: ファイルから依存先への一覧
- `dependents`: 各ファイルを参照するファイル
- `unresolved_external_references`: 解決できなかった外部参照
- `dependency_cycles`: 検出した循環依存
- `symbol_analysis`: 言語別シンボル解析結果
- `analysis_limits`: 解析上の制約

### 変更影響解析

- `added_files`, `modified_files`, `removed_files`
- `affected_dependents`
- `requires_regression_tests`
- `symbol_impact`（参照元シンボル、参照種別、行・列も含む）
- `test_prioritization`

### 回帰テスト順位付け

- `priority_tests`: 関連度が高い順の候補
- `all_tests`: 検出した全テスト
- `must_run_full_suite`: 常に `true`

## 7. 安全上の重要事項

**優先順位付けはテストの省略許可ではありません。**

`must_run_full_suite` は常に `true` です。優先テストで早いフィードバックを得た後、信頼できる全テストを実行してください。解析結果だけを根拠に変更を採用してはいけません。

## 8. テスト

対応するテストファイルは `tests/test_architect_project_analysis.py` です。

リポジトリのルートで次を実行します。

```bash
python -m unittest tests.test_architect_project_analysis -v
```

実際の CI 実行結果は GitHub Actions の記録で別途確認してください。

## 9. 変更履歴

- 複合識別子を snake_case、kebab-case、ドット区切り、CamelCase に分割する処理を追加。
- テスト名、参照識別子、変更シンボル、変更ファイル名の照合に共通正規化を適用。
- 複合識別子の回帰テストを追加。
