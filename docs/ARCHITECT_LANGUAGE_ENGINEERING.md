## Architect専門モデルの言語別エンジニアリング規約

`src/origin/architect_languages.py` はPython / Java / C# / C++の言語別プロファイルを一元管理します。Architectの計画・実装プロンプトに、拡張子、ホスト側ビルド契約、各言語の設計規約、重点境界条件を渡します。

- Python: unittest前提、型・入力検証、可変デフォルト引数などの回避。
- Java: javac/UTF-8、ファイル名とpublic class名、null/overflow等。
- C#: SDK-style csprojとdotnet build、nullable・リソース管理等。
- C++: C++20、RAII・所有権・未定義動作回避等。

`src/origin/architect_plan_validation.py` はReasoning PlannerのJSONをコード生成前に検証し、objective・constraints・unknowns・acceptance criteria・stepsの構造と上限を保証します。モデルが不完全な計画を返した場合は、曖昧なまま実装に進まずエラーにします。

これはプロンプト品質と入力構造の強化であり、各言語での性能向上を証明するものではありません。性能は言語別の独立したコンパイル・テストベンチマークで確認します。
