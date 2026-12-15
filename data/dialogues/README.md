# ORIGIN Architect foundation dialogue corpus

This directory contains Japanese conversation and programming seed data for the **Architect specialist**.

## Current corpus

- Knowledge records: 96
- Dialogue examples: 1152
- Topics represented: 96
- Examples per topic: 12
- Source knowledge: `knowledge/base_ja.jsonl`
- Dialogue file: `architect_foundation_ja.jsonl`

The records cover conversation practice, general programming, Python, Java, C#, C++, algorithms, data structures, software engineering, databases, APIs, security, AI/ML and mathematics.

## How next-token learning works

The dialogue records are ordinary role-labelled conversations. The existing ORIGIN dialogue pipeline formats the messages and creates **assistant-only causal next-token targets** through `iter_dialogue_samples`. The Byte-BPE tokenizer learns reusable subword units from the training split. During training, the model learns a distribution over likely next tokens conditioned on the preceding context.

This is the correct place to learn statistical continuations such as which token or phrase tends to follow another in a particular context. There is no separate table of ChatGPT's private token probabilities here, and a likely continuation is not necessarily a true or useful answer.

## Quality and safety status

**All examples are synthetic, template-augmented drafts. They are not human-reviewed training approvals.** Twelve prompt forms are generated for each source knowledge record. This creates broad coverage and a usable seed corpus, but it does not create twelve independent expert-authored explanations.

Before using these records to update Architect weights:

1. Review factual correctness and code-specific details.
2. Remove weak, repetitive, or misleading examples.
3. Split by topic/source before training and keep validation/test examples held out.
4. Run the corpus audit and Architect's code/reasoning benchmarks.
5. Keep candidate checkpoints separate; do not auto-activate them.

The knowledge store remains a supporting reference source. Reasoning requests should be solved from the problem's premises, compared against alternatives, and tested where possible. Retrieval must not become the default answer strategy.

See `architect_foundation_manifest.json` for machine-readable counts and limitations.


## 自然会話コーパスとの連携

自然会話用データは `NATURAL_CONVERSATION_JA.md` と `natural_conversation_ja.jsonl` を参照してください。コーパスは120会話で、追加20会話には評価用の `scenario_tags` が付いています。タグはベンチマークでテスト範囲を分類するためのものであり、タグ数や生成成功数を会話品質スコアとは見なしません。


## 独立した会話能力テスト

`conversation_capability_eval_ja.jsonl` は学習コーパスへ追加しない独立した未学習評価セットです。12会話を使い、話題切替・訂正・曖昧な参照・条件追跡・話題再開・口調調整・不確実性・安全判断などを確認します。会話学習ワークフローはcheckpointの学習後にこのファイルを別途評価し、通常のheld-out benchmarkとは別のレポートに保存します。
