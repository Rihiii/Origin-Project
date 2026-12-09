# ORIGIN training pipeline

## Preferred end-to-end workflow (Windows PowerShell)

1. Put UTF-8 .txt or .jsonl source documents you have permission to use under data/corpus/.
2. Prepare reproducible train/validation/test JSONL files:

   python -m examples.prepare_origin_corpus data/corpus --output-dir data/processed --seed 42

3. Audit structure, encoding, exact duplicates, and split leakage:

   python -m examples.audit_origin_corpus --split-dir data/processed --report reports/corpus_audit.json

4. Train directly from those exact prepared splits:

   python -m examples.train_origin --data-mode prepared --split-dir data/processed --epochs 5

The trainer reads train.jsonl, validation.jsonl, and test.jsonl directly. It does not reshuffle or split prepared data again. The ByteBPE tokenizer is fitted on train only. Validation loss selects the best checkpoint; the held-out test split is evaluated once after checkpoint selection. The checkpoint is written to checkpoints/origin.json and the run report to reports/training_run.json.

For the legacy raw-text workflow, use --data-mode raw --corpus-dir data/corpus. The default auto mode uses prepared JSONL if any expected split file exists; a partial prepared split set fails closed rather than silently falling back to raw data.

## What the report means

The report records split document counts, training configuration, per-epoch training and validation metrics, best epoch, held-out test loss/accuracy, and checkpoint location. Next-token loss/accuracy are language-model diagnostics only; they do not prove Japanese fluency, factuality, reasoning, instruction following, or safe behavior. Review data rights, privacy, factual quality, and content quality separately. Keep the test set untouched when making future model or hyperparameter decisions.

## Validation

Run all tests:

   python -m unittest discover -s tests -v
