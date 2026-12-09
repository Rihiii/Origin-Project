"""Demonstrate ORIGIN experiment history and checkpoint catalog."""
import tempfile
from pathlib import Path

from src.origin.experiment_registry import (
    list_checkpoints, load_training_runs, record_training_run,
)
from src.origin.tokenizer import CharacterTokenizer
from src.origin.transformer_language_model import TransformerLanguageModel

texts = ["ORIGIN learns from examples.", "Validation checks model progress."]
tokenizer = CharacterTokenizer(texts)
ids = tokenizer.encode(" ".join(texts))
samples = [(ids[i - 3:i], ids[i]) for i in range(3, len(ids))]
model = TransformerLanguageModel(
    tokenizer.vocabulary_size, context_size=3, model_dimension=4,
    num_heads=2, seed=31,
)
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    checkpoint = root / "checkpoints" / "baseline.json"
    checkpoint.parent.mkdir(parents=True)
    model.save_checkpoint(checkpoint, tokenizer)
    record_training_run(
        root / "history" / "runs.jsonl",
        {
            "accepted": True,
            "baseline_validation_loss": model.evaluate_loss(samples),
            "candidate_validation_loss": model.evaluate_loss(samples),
            "improvement": 0.0,
            "checkpoint_saved": True,
        },
        metadata={"name": "baseline", "checkpoint": str(checkpoint)},
        documents=texts,
    )
    print("Audit entries:", len(load_training_runs(root / "history" / "runs.jsonl")))
    print("Checkpoints:", list_checkpoints(root / "checkpoints"))
