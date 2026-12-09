# ORIGIN dialogue SFT workflow

This workflow trains the from-scratch ORIGIN Transformer on conversation data you supply. It does not download or use a pretrained model or an external AI API.

## 1. Input format

Create a UTF-8 JSONL file with one complete conversation per line. Each record has a messages array. Roles are system (optional, first only), user, and assistant; messages alternate and every conversation ends with an assistant answer.

    {"messages":[{"role":"system","content":"丁寧で正確に答えてください。"},{"role":"user","content":"光合成とは何ですか？"},{"role":"assistant","content":"光合成は、植物などが光エネルギーを使って有機物を作るしくみです。"}]}
    {"messages":[{"role":"user","content":"日本の首都はどこですか？"},{"role":"assistant","content":"日本の首都は東京です。"}]}

Use only data you have permission to use. Remove secrets and personal information. Keep source, license, consent and collection notes separately; the JSONL format alone does not prove that data is lawful or suitable.

## 2. Prepare fixed conversation-level splits

    python -m examples.prepare_origin_dialogues data/my_dialogues.jsonl --output-dir data/dialogues/processed --seed 42

The command writes train.jsonl, validation.jsonl, and test.jsonl. Whole conversations are kept together; exact duplicate conversations are grouped before splitting. It then audits missing/empty files and exact cross-split duplicates. The split files are persisted so later training does not silently reshuffle them.

At least three unique conversations are required. Very small datasets produce unstable validation/test estimates; more data is needed for meaningful evaluation.

## 3. Train ORIGIN using assistant-only targets

    python -m examples.train_origin_sft --split-dir data/dialogues/processed --checkpoint checkpoints/origin-sft.json --report reports/dialogue_sft_run.json --epochs 2 --context-size 128 --model-dimension 32 --heads 4 --layers 2 --batch-size 8

The tokenizer is fitted only on the training conversations. User/system tokens remain in the model context, but loss targets are created only for assistant answer tokens and the end-of-turn marker. Validation is used by the quality gate; test is evaluated after training and is not used for updates or checkpoint selection.

The quality gate saves the updated candidate only when validation loss improves. If it rejects the update, the checkpoint path still contains the original baseline model, and the report marks checkpoint_kind accordingly. Use --no-quality-gate only when you intentionally want to keep the trained candidate regardless of validation loss.

## 4. Inspect the report

reports/dialogue_sft_run.json contains:
- exact persisted split counts and audit results;
- tokenizer fit split and vocabulary size;
- context-window coverage diagnostics;
- assistant-only target-token counts;
- validation-gate decision and training loss;
- held-out test loss/accuracy;
- model configuration and limitations.

Loss and next-token accuracy are teacher-forced token metrics. They do not establish that answers are factually correct, useful, safe, coherent, or natural Japanese. Review generated responses manually and evaluate on a separate held-out prompt set before making quality claims.

## 5. Small CPU-friendly smoke run

    python -m examples.train_origin_sft --split-dir data/dialogues/processed --checkpoint checkpoints/origin-sft-smoke.json --report reports/origin-sft-smoke.json --vocab-size 270 --context-size 16 --model-dimension 8 --heads 2 --layers 1 --epochs 1 --batch-size 2 --no-quality-gate

A smoke run proves that the code path executes; it does not meaningfully train Japanese conversational ability. For actual quality work, use a larger, carefully reviewed dataset and compare checkpoints on the same untouched evaluation set.
