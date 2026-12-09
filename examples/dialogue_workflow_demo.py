"""Run the end-to-end dialogue training workflow on a tiny synthetic corpus."""
import json
import tempfile
from pathlib import Path

from src.origin.dialogue_data import save_dialogue_dataset
from src.origin.dialogue_workflow import train_dialogue_file

records = [
    {"messages": [
        {"role": "user", "content": f"これは質問の例です。番号は{index}です。"},
        {"role": "assistant", "content": f"これは回答の例です。番号は{index}です。"},
    ]}
    for index in range(15)
]
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    dataset = root / "dialogues.jsonl"
    checkpoint = root / "origin_dialogue.json"
    save_dialogue_dataset(dataset, records)
    report = train_dialogue_file(
        dataset, checkpoint, seed=42, vocab_size=300,
        context_size=48, model_dimension=8, num_heads=2,
        num_layers=1, epochs=1, batch_size=4,
    )
    print(json.dumps({
        "split_counts": report["split_counts"],
        "tokenizer_fit_split": report["tokenizer_fit_split"],
        "checkpoint_created": checkpoint.exists(),
        "test_metrics": report["training"]["test_metrics"],
    }, ensure_ascii=False, indent=2))
    print("Synthetic CPU smoke test only; not a quality benchmark.")
