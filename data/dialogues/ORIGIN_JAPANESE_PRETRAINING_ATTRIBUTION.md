# ORIGIN 日本語事前学習データの出典表示

事前学習の実験では、Hugging Face上の `Podtech/llm-jp-corpus-v4-ja_wiki` を使用します。

- データセット: https://huggingface.co/datasets/Podtech/llm-jp-corpus-v4-ja_wiki
- 元コーパス: LLM-jp Corpus v4（日本語Wikipediaサブコーパス）
- 上流プロジェクト: https://gitlab.llm-jp.nii.ac.jp/datasets/llm-jp-corpus-v4
- 表示ライセンス: CC BY-SA 3.0
- 原著作者: 日本語版Wikipedia各記事の執筆者
- コーパス構築: LLM-jp Corpus Building Working Group
- 実際に取得した不変リビジョン、記事ID、出典URL、splitごとのSHA-256は実行時の `pretraining_manifest.json` に記録します。

## 取り扱い

このデータは日本語の基礎的な文章生成を学ぶための小規模な事前学習用です。会話の自然さを直接教えるデータではありません。会話SFTは別の会話データで行います。

モデルチェックポイントや派生物を再配布する前に、CC BY-SA 3.0の帰属表示とShareAlike条件について確認してください。これは法的判断ではありません。
