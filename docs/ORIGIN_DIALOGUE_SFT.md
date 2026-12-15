# ORIGIN dialogue SFT workflow

This workflow trains the from-scratch ORIGIN Transformer on conversation data you supply. It does not download or use a pretrained model or an external AI API.

## 1. Input format

Create a UTF-8 JSONL file with one complete conversation per line. Each record has a messages array. Roles are system (optional, first only), user, and assistant; messages alternate and every conversation ends with an assistant answer.

    {"messages":[{"role":"system","content":"丁寧で正確に答えてください。"},{"role":"user","content":"光合成とは何ですか？"},{"role":"assistant","content":"光合成は、植物などが光エネルギーを使って有機物を作るしくみです。"}]}
    {"messages":[{"role":"user","content":"日本の首都はどこですか？"},{"role":"assistant","content":"日本の首都は東京です。"}]}

Use only data you have permission to use. Remove secrets and personal information. Keep source, license, consent and collection notes separately; the JSONL format alone does not prove that data is lawful or suitable.

## 2. Prepare fixed conversation-level splits

    python -m examples.prepare_origin_dialogues data/my_dialogues.jsonl --output-dir data/dialogues/processed --seed 42

The command writes train.jsonl, validation.jsonl, and test.jsonl. Whole conversations are kept together; exact duplicate conversations are grouped before splitting. It then audits missing/empty files, exact duplicates within each split, and exact cross-split duplicates. A split set containing repeated conversations is rejected before training. The split files are persisted so later training does not silently reshuffle them.

At least three unique conversations are required. Very small datasets produce unstable validation/test estimates; more data is needed for meaningful evaluation.

## 3. Train ORIGIN using assistant-only targets

    python -m examples.train_origin_sft --split-dir data/dialogues/processed --checkpoint checkpoints/origin-sft.json --report reports/dialogue_sft_run.json --epochs 2 --context-size 128 --model-dimension 32 --heads 4 --layers 2 --batch-size 8

The tokenizer is fitted only on the training conversations. User/system tokens remain in the model context, but loss targets are created only for assistant answer tokens and the end-of-turn marker. Validation is used by the quality gate; test is evaluated after training and is not used for updates or checkpoint selection.

The quality gate saves the updated candidate only when validation loss improves. If it rejects the update, the output checkpoint remains the starting baseline. Use --no-quality-gate only when you intentionally want to keep the trained candidate regardless of validation loss. Every run also writes a JSONL provenance record by default to reports/training_audit.jsonl; it stores SHA-256 fingerprints of training documents and split files, not raw conversation text.

## 4. Continue training from a checkpoint

After a successful run, continue training without random reinitialization:

    python -m examples.train_origin_sft --split-dir data/dialogues/processed --checkpoint checkpoints/origin-sft-v2.json --resume-from checkpoints/origin-sft.json --report reports/dialogue_sft_resume.json --epochs 2

The resume path must have the exact same tokenizer (including merge rules) and model dimensions. The checkpoint restores model weights, Adam optimizer moments, and model RNG state. The tokenizer is rebuilt from the current Train split and compared to the saved tokenizer; mismatches stop before training. The output checkpoint starts as a copy of the resumed baseline, so a rejected quality-gate update does not destroy it. To disable the audit log, pass --audit-log with an empty value.

## 5. Inspect the report

reports/dialogue_sft_run.json contains:
- exact persisted split counts and audit results;
- tokenizer fit split and vocabulary size;
- context-window coverage diagnostics;
- assistant-only target-token counts;
- validation-gate decision and training loss;
- held-out test loss/accuracy;
- model configuration and limitations.

Loss and next-token accuracy are teacher-forced token metrics. They do not establish that answers are factually correct, useful, safe, coherent, or natural Japanese. Review generated responses manually and evaluate on a separate held-out prompt set before making quality claims.

## 6. Benchmark generation profiles on held-out dialogues

Use the Test split (or a separate held-out prompt set) to compare greedy, balanced, and creative decoding on identical prompts:

    python -m examples.benchmark_origin_generation --checkpoint checkpoints/origin-sft.json --dialogues data/dialogues/processed/test.jsonl --output reports/generation_benchmark.json --max-new-tokens 96

The report contains full generated examples and lexical/repetition/speed diagnostics. These automatic metrics are only diagnostics; manually review relevance, factuality, Japanese grammar, instruction following and safety. Never select hyperparameters repeatedly against the final Test split.

## 7. Small CPU-friendly smoke run

    python -m examples.train_origin_sft --split-dir data/dialogues/processed --checkpoint checkpoints/origin-sft-smoke.json --report reports/origin-sft-smoke.json --vocab-size 270 --context-size 16 --model-dimension 8 --heads 2 --layers 1 --epochs 1 --batch-size 2 --no-quality-gate

A smoke run proves that the code path executes; it does not meaningfully train Japanese conversational ability. For actual quality work, use a larger, carefully reviewed dataset and compare checkpoints on the same untouched evaluation set.


## 8. PyTorch版の会話セッション

PyTorchチェックポイント用の対話CLIは、会話履歴を完全なユーザー/ORIGINのペアで保存します。既定では直近100往復を保存し、実際にプロンプトへ入れる履歴はモデルのcontext token数に合わせて古い往復から削ります。最新のユーザー発言は途中で切り詰めず、contextに収まらない場合は明示的に入力を短くするよう伝えます。

```bash
python -m examples.chat_origin_torch --checkpoint checkpoints/origin-torch-sft.pt
```

既定の会話履歴は `data/origin_torch_chat_history.json` に保存されます。`/reset` で履歴を消去し、`/exit` で終了できます。履歴はローカルファイルなので、共有端末ではファイルの取り扱いに注意してください。\n\nPyTorch版CLIでは、必要な事実だけを `/remember 内容` で明示保存し、関連する質問で参考情報として検索します。`/memories` で保存一覧を確認できます。通常の会話は自動的に長期記憶へ保存されません。長期記憶ファイルは `data/origin_torch_memory.json` です。


## 9. 会話全体の品質評価

学習済みPyTorchチェックポイントは、単発の質問だけでなく、複数往復を通した会話で評価します。

```bash
python -m examples.benchmark_origin_conversation --checkpoint artifacts/origin-conversation.pt --dialogues data/dialogues/processed/test.jsonl --output reports/conversation_benchmark.json --device cpu
```

このベンチマークは各会話の流れに沿ってモデルの回答を生成し、ユーザー発言・参考回答・生成回答・文脈使用量を一つのレポートにまとめます。自然さ、意図の充足、文脈の一貫性、語調、事実性は人手で採点します。応答文字数や重複率だけで自然会話の完成度を判定しません。


## 10. 大規模な日本語応答データの併用

ORIGIN独自の複数ターン会話教材に加え、[OysterCoreAI/SFT-General-Japanese-60K](https://huggingface.co/datasets/OysterCoreAI/SFT-General-Japanese-60K) のApache-2.0公開データを補助教材として使います。元データは1ユーザー発話と1アシスタント応答の2ターン形式です。そのため、長い会話の代替ではなく、日本語の応答表現や指示への回答を補う用途に限定します。

学習ワークフローは固定リビジョンの5,000件シャードを取得します。日本語、2ターン構造、公開データセットの品質チェック、全品質スコア4/5以上、行単位のApache-2.0出典を確認し、条件を満たさないレコードを除外します。100件のORIGIN独自の複数ターン会話と統合してから、会話単位で学習・検証・テストに分割します。

実験アーティファクトには元データのLICENSE、ATTRIBUTION、取得したシャードのSHA-256、変換件数を記録します。元データは合成を含む指示・応答データであり、人間同士の自然な複数ターン雑談とは異なります。品質スコアも個々の事実の正しさを保証しません。自然さや文脈の一貫性は、別途生成結果を人手で評価します。


## 11. APIからPyTorch会話モデルを使う

PyTorch学習済みチェックポイントはAPIの既存ルーターから利用できます。実験アーティファクトの `origin-conversation.pt` をサーバーのチェックポイント領域へ配置し、環境変数を次のように設定します。

```text
ORIGIN_CHECKPOINT_PATH=checkpoints/origin-conversation.pt
ORIGIN_BACKEND=pytorch
ORIGIN_TORCH_DEVICE=cpu
```

APIは拡張子から自動選択もできますが、検証中は `ORIGIN_BACKEND=pytorch` を明示します。PyTorch APIの会話履歴と記憶はAPIキーごとに分離され、履歴は最大100往復を保存します。各リクエストの入力にはモデルのcontext token上限に収まる最近の完全な往復だけを渡します。長期記憶は `POST /v1/memories` による明示保存であり、通常会話は自動保存しません。


## 12. 日本語基礎モデルの事前学習

会話SFTをランダム初期化モデルに直接適用するだけでは、日本語の文章そのものを生成する能力が十分に育たない場合があります。そこで、ORIGINの実験ワークフローは二段階に分けています。

1. **基礎事前学習**：日本語文章から次トークンを予測する。初期実験では、LLM-jp Corpus v4の日本語Wikipediaサブコーパスを小規模に抽出します。
2. **会話SFT**：同じトークナイザーとモデル重みを引き継ぎ、品質フィルター済み日本語の指示応答データとORIGIN独自の複数ターン会話で応答方法を調整します。事前学習が2エポックの場合、SFTは既定で追加4エポック実施するよう、チェックポイントの完了エポック数を加算します。

事前学習用データは、[Podtech/llm-jp-corpus-v4-ja_wiki](https://huggingface.co/datasets/Podtech/llm-jp-corpus-v4-ja_wiki) から日本語Wikipedia記事の本文・記事ID・出典URLを保持して取得します。データカードが示すライセンスは **CC BY-SA 3.0** です。元のLLM-jp Corpus v4と日本語版Wikipediaの寄与者に関する表示を、データマニフェストとアーティファクトに含めます。モデル重みを外部配布する前に、帰属表示とShareAlike条件の適用範囲を確認してください。

基礎事前学習の出力は `artifacts/origin-japanese-pretrain.pt`、会話調整後のチェックポイントは `artifacts/origin-conversation.pt` です。事前学習チェックポイントからトークナイザーを再利用するため、会話SFT時に別の語彙へ作り直すことはありません。

小さな抽出データ・小規模モデルによる実験であり、これだけで日本語や会話が完成することを保証しません。必ず未使用の会話で生成結果を確認し、自然さ・文脈の一貫性・事実性を別途評価します。


## 13. 複数往復の日本語会話データ

会話SFTでは、[kunishou/oasst2-chat-68k-ja](https://huggingface.co/datasets/kunishou/oasst2-chat-68k-ja) から複数往復の会話を追加できます。公開カードではApache-2.0、68,480件、会話長2〜7発言、ShareGPT形式とされています。日本語版はOpenAssistant/OASST2をDeepLで自動翻訳した派生データです。そのため、元の人間の会話の意図は含まれていても、日本語表現に翻訳調の不自然さが残る可能性があります。<Cite refs={["turn186417view0","turn966091search9"]}/>

このプロジェクトでは4〜6発言の完全なuser/assistantペアだけを抽出し、各発言の日本語比率、長さ、明らかなテンプレート回答、初回質問の重複を確認します。同じ初回質問に対する別回答を複数取り込まず、1つの会話経路に絞ります。取得リビジョン、ライセンス、件数、除外数、マニフェストを保存します。

このデータを「自然な日本語の正解集」とみなさず、主に複数ターンの応答形式と文脈継続を学ぶ補助信号として使います。ORIGIN独自会話と、品質フィルター済み日本語指示応答データも別に維持します。


## 14. 100往復履歴の関連発言検索

PyTorch版セッションは履歴を最大100往復まで保存します。各質問では直近2往復を優先し、そのうえで過去の履歴から日本語文字bigramと英単語による決定的な語彙一致で最大3往復を選びます。選んだ履歴は時系列順にプロンプトへ入れ、context上限を超える場合は関連度の低い古い発言から外します。これは意味ベクトル検索ではなく語彙検索なので、言い換えや暗黙の参照をすべて理解できるものではありません。重要な情報は引き続き \`/remember\` で明示保存してください。
