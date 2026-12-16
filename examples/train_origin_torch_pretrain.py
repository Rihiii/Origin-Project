"""Pretrain a small ORIGIN PyTorch language model on audited Japanese text."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.torch_backend import train_torch_sft
from src.origin.torch_language_modeling import iter_next_token_samples
from src.origin.tokenizer import EOS_TOKEN


def iter_texts(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON in {path} at line {line_number}") from error
            text = row.get("text") if isinstance(row, dict) else None
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"invalid text record in {path} at line {line_number}")
            yield text.strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train ORIGIN's base Japanese next-token model before chat fine-tuning."
    )
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--checkpoint", default="checkpoints/origin-japanese-pretrain.pt")
    parser.add_argument("--report", default="reports/origin-pretrain-report.json")
    parser.add_argument("--vocab-size", type=int, default=3072)
    parser.add_argument("--context-size", type=int, default=384)
    parser.add_argument("--model-dimension", type=int, default=96)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    from src.origin.prepared_corpus import iter_jsonl_documents
    split_dir = Path(args.split_dir)
    manifest = json.loads((split_dir / "pretraining_manifest.json").read_text(encoding="utf-8"))
    for name in ("train", "validation", "test"):
        if not (split_dir / f"{name}.jsonl").is_file():
            raise FileNotFoundError(f"missing {name} pretraining split")
    tokenizer = ByteBPETokenizer.from_stream(
        iter_jsonl_documents(split_dir / "train.jsonl"),
        vocab_size=args.vocab_size,
        min_frequency=2,
    )
    tokenizer.add_special_tokens([EOS_TOKEN])
    train = iter_next_token_samples(
        tokenizer, iter_jsonl_documents(split_dir / "train.jsonl"),
        args.context_size, stride=args.stride,
    )
    validation = iter_next_token_samples(
        tokenizer, iter_jsonl_documents(split_dir / "validation.jsonl"),
        args.context_size, stride=args.stride,
    )
    test = iter_next_token_samples(
        tokenizer, iter_jsonl_documents(split_dir / "test.jsonl"),
        args.context_size, stride=args.stride,
    )
    result = train_torch_sft(
        train, validation, test, tokenizer, args.checkpoint,
        context_size=args.context_size, model_dimension=args.model_dimension,
        num_heads=args.heads, num_layers=args.layers, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.learning_rate,
        dropout=args.dropout, weight_decay=0.05, seed=args.seed,
        device=args.device, shuffle_buffer_size=8192,
    )
    result["training_objective"] = "all-text autoregressive next-token pretraining"
    result["assistant_only_targets"] = False
    result["sampling_stride_tokens"] = args.stride
    result["corpus_manifest"] = manifest
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    destination = Path(args.report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(rendered + "\\n", encoding="utf-8")
    print(json.dumps({
        "training_objective": result["training_objective"],
        "sample_counts": result["sample_counts"],
        "baseline_validation": result["baseline_validation"],
        "final_validation": result["final_validation"],
        "test": result["test"],
        "accepted": result["accepted"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
