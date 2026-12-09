"""Train ORIGIN assistant-only SFT with the optional PyTorch backend."""
from __future__ import annotations

import argparse
import json

from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.dialogue_data import EOS_TOKEN, create_dialogue_samples
from src.origin.dialogue_workflow import _build_training_texts
from src.origin.prepared_dialogues import load_prepared_dialogue_splits
from src.origin.torch_backend import train_torch_sft


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ORIGIN SFT with PyTorch (CPU or CUDA).")
    parser.add_argument("--split-dir", default="data/dialogues/processed")
    parser.add_argument("--checkpoint", default="checkpoints/origin-torch-sft.pt")
    parser.add_argument("--report", default="reports/torch_sft_run.json")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--context-size", type=int, default=128)
    parser.add_argument("--model-dimension", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--feed-forward-dimension", type=int)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--resume-from")
    parser.add_argument("--no-quality-gate", action="store_true")
    args = parser.parse_args()

    splits, audit = load_prepared_dialogue_splits(args.split_dir)
    train_texts = _build_training_texts(splits["train"])
    tokenizer = ByteBPETokenizer(train_texts, vocab_size=args.vocab_size, min_frequency=2)
    tokenizer.add_special_tokens([EOS_TOKEN])
    train_samples = create_dialogue_samples(tokenizer, splits["train"], args.context_size)
    validation_samples = create_dialogue_samples(tokenizer, splits["validation"], args.context_size)
    test_samples = create_dialogue_samples(tokenizer, splits["test"], args.context_size)
    result = train_torch_sft(
        train_samples, validation_samples, test_samples, tokenizer, args.checkpoint,
        context_size=args.context_size, model_dimension=args.model_dimension,
        num_heads=args.heads, num_layers=args.layers,
        feed_forward_dimension=args.feed_forward_dimension, dropout=args.dropout,
        epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        gradient_clip=args.gradient_clip, seed=args.seed, device=args.device,
        num_workers=args.num_workers,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        precision=args.precision, resume_from=args.resume_from,
        quality_gate=not args.no_quality_gate,
    )
    result["split_audit"] = audit
    result["split_counts"] = {name: len(records) for name, records in splits.items()}
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    from pathlib import Path
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
