# test_architect_project_analysis.py の説明書

## 1. 目的

`src/origin/architect_project_analysis.py` の静的解析機能を検証する unittest テスト群です。

このテストは解析器の期待動作を確認するものであり、実際の Java・C#・C++ コンパイラや Python 実行時の全挙動を証明するものではありません。

## 2. テスト対象

| テスト領域 | 確認内容 |
|---|---|
| Python ファイル依存 | import 関係と推移的な依存元 |
| Python シンボル解析 | 関数・クラス定義、別名 import、参照 |
| 変更影響 | 追加・変更・削除による影響ファイル |
| 循環依存 | ファイル間の循環参照 |
| Java | package / class import の静的解決、型・メソッド候補の抽出 |
| C# | namespace 依存の静的解決、型・メソッド候補の抽出 |
| C++ | ローカルヘッダー include の解決、型・関数候補の抽出 |
| 入力検証 | 危険なパス、対応外拡張子、上限 |
| 回帰テスト順位付け | 名前・シンボルに基づく候補抽出と全件実行必須の維持 |

## 3. 識別子正規化と複合識別子のテスト

`test_identifier_tokenizer_handles_snake_kebab_dot_camel_and_digits` は、snake_case、kebab-case、ドット区切り、CamelCase、数字を含む名前が単語単位に分割されることを確認します。

`test_regression_test_prioritization_splits_compound_identifiers` は、次のような名前を対象にします。

- `test_calculate_boundary`
- `test_HTTPClient_retry_limit`
- `test_unrelated`

変更シンボルに含まれる `calculate` と `HTTPClient` を識別子単位に分割し、関連度の高いテストが先に並ぶことを確認します。

順位付けはヒューリスティックです。テストを実行したことにはならず、無関係なテストを省略してよいことにもなりません。

## 4. Java・C#・C++のシンボル解析テスト

- Java: クラス・メソッド・別ファイルの型参照候補を確認します。
- C#: クラス・メソッドを抽出し、コメントと文字列中の名前を参照として扱わないことを確認します。
- C++: 構造体・関数候補を抽出し、関数定義の変更と参照ファイルへの影響候補を確認します。

これらは字句解析の回帰テストであり、コンパイラによる意味解析の正しさを保証するものではありません。

## 5. 実行方法

リポジトリのルートで実行します。

```bash
python -m unittest tests.test_architect_project_analysis -v
```

全体テストを実行する場合は、プロジェクトの CI 設定に従ってください。

## 6. テスト追加時のルール

1. 正常系だけでなく、空入力・不正入力・未対応言語を確認する。
2. 解析不能な場合に、誤って `analyzed` と報告しないことを確認する。
3. テスト順位付けを変更しても `must_run_full_suite` が `true` のままであることを確認する。
4. テスト用の入力コードは文字列として明確に記述し、改行エスケープを確認する。
5. 新しいテストを追加したら、この説明書の対象一覧も更新する。

## 7. 変更履歴

- snake_case と CamelCase を含む複合識別子の順位付けテストを追加。
- テストソース文字列の改行エスケープを修正。
- Java・C#・C++のシンボル抽出と変更影響候補のテストを追加。
