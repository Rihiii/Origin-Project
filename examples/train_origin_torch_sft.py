"""Train ORIGIN assistant-only SFT with the optional PyTorch backend."""
from __future__ import annotations

import argparse
import json
import random

from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.dialogue_data import EOS_TOKEN, ROLE_PREFIX, iter_dialogue_dataset, iter_dialogue_samples
from src.origin.prepared_dialogues import audit_prepared_dialogues
from src.origin.torch_backend import train_torch_sft


def _bounded_sample_stream(samples, limit: int | None, seed: int):
    """Reservoir-sample a reproducible bounded subset across the full stream."""
    if limit is None:
        return samples
    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError("sample limits must be positive integers")
    rng = random.Random(seed)
    reservoir = []
    for index, sample in enumerate(samples):
        if index < limit:
            reservoir.append(sample)
        else:
            slot = rng.randrange(index + 1)
            if slot < limit:
                reservoir[slot] = sample
    rng.shuffle(reservoir)
    if not reservoir:
        raise ValueError("sample limit produced an empty dataset")
    return reservoir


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
    parser.add_argument("--shuffle-buffer-size", type=int, default=65536)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--resume-from")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-validation-samples", type=int)
    parser.add_argument("--max-test-samples", type=int)
    parser.add_argument("--no-quality-gate", action="store_true")
    args = parser.parse_args()

    from pathlib import Path
    split_dir = Path(args.split_dir)
    audit = audit_prepared_dialogues(split_dir)
    if not audit["ready_for_training_review"]:
        raise ValueError("prepared dialogue split audit failed: " + ", ".join(audit["errors"]))

    def training_text_stream():
        for dialogue in iter_dialogue_dataset(split_dir / "train.jsonl"):
            for message in dialogue["messages"]:
                yield ROLE_PREFIX[message["role"]] + message["content"] + (
                    "\n" if message["role"] != "assistant" else ""
                )

    tokenizer = ByteBPETokenizer.from_stream(
        training_text_stream(), vocab_size=args.vocab_size, min_frequency=2
    )
    tokenizer.add_special_tokens([EOS_TOKEN])
    train_samples = _bounded_sample_stream(
        iter_dialogue_samples(tokenizer, iter_dialogue_dataset(split_dir / "train.jsonl"), args.context_size),
        args.max_train_samples, args.seed,
    )
    validation_samples = _bounded_sample_stream(
        iter_dialogue_samples(tokenizer, iter_dialogue_dataset(split_dir / "validation.jsonl"), args.context_size),
        args.max_validation_samples, args.seed + 1,
    )
    test_samples = _bounded_sample_stream(
        iter_dialogue_samples(tokenizer, iter_dialogue_dataset(split_dir / "test.jsonl"), args.context_size),
        args.max_test_samples, args.seed + 2,
    )
    result = train_torch_sft(
        train_samples, validation_samples, test_samples, tokenizer, args.checkpoint,
        context_size=args.context_size, model_dimension=args.model_dimension,
        num_heads=args.heads, num_layers=args.layers,
        feed_forward_dimension=args.feed_forward_dimension, dropout=args.dropout,
        epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        gradient_clip=args.gradient_clip, seed=args.seed, device=args.device,
        num_workers=args.num_workers,
        shuffle_buffer_size=args.shuffle_buffer_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        precision=args.precision, resume_from=args.resume_from,
        quality_gate=not args.no_quality_gate,
    )
    result["sample_budgets"] = {"train": args.max_train_samples, "validation": args.max_validation_samples, "test": args.max_test_samples, "sampling": "deterministic_reservoir"}
    result["split_audit"] = audit
    result["split_counts"] = {name: values["dialogues"] for name, values in audit["splits"].items()}
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    from pathlib import Path
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
