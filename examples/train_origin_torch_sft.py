"""Train ORIGIN assistant-only SFT with the optional PyTorch backend."""
from __future__ import annotations

import argparse
import json

from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.dialogue_data import EOS_TOKEN, ROLE_PREFIX, iter_dialogue_dataset, iter_dialogue_samples
from src.origin.prepared_dialogues import audit_prepared_dialogues
from src.origin.torch_backend import train_torch_sft, load_torch_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ORIGIN SFT with PyTorch (CPU or CUDA).")
    parser.add_argument("--split-dir", default="data/dialogues/processed")
    parser.add_argument("--checkpoint", default="checkpoints/origin-torch-sft.pt")
    parser.add_argument("--report", default="reports/torch_sft_run.json")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--context-size", type=int, default=128)
    parser.add_argument("--model-dimension", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=12)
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

    resume_architecture = "cached-v1"
    if args.resume_from:
        # The pretrained checkpoint is the single source of truth for every
        # architecture setting. Never rebuild a subtly different model from CLI
        # defaults: that caused the previous pretrain -> SFT config mismatch.
        import torch
        payload = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        if payload.get("format") != "origin-torch-sft-checkpoint":
            raise ValueError("resume file is not an ORIGIN PyTorch checkpoint")
        saved_config = dict(payload.get("model_config") or {})
        resume_architecture = saved_config.pop("architecture", "encoder-v1")
        if resume_architecture not in {"cached-v1", "encoder-v1"}:
            raise ValueError(f"unsupported resume architecture: {resume_architecture}")
        required = {
            "vocabulary_size", "context_size", "model_dimension",
            "num_heads", "num_layers", "feed_forward_dimension", "dropout",
        }
        missing = sorted(required - set(saved_config))
        if missing:
            raise ValueError("resume checkpoint is missing model settings: " + ", ".join(missing))
        tokenizer = ByteBPETokenizer.from_dict(payload["tokenizer"])
        if tokenizer.vocabulary_size != saved_config["vocabulary_size"]:
            raise ValueError(
                "resume checkpoint tokenizer vocabulary does not match model configuration"
            )
        args.vocab_size = saved_config["vocabulary_size"]
        args.context_size = saved_config["context_size"]
        args.model_dimension = saved_config["model_dimension"]
        args.heads = saved_config["num_heads"]
        args.layers = saved_config["num_layers"]
        args.feed_forward_dimension = saved_config["feed_forward_dimension"]
        args.dropout = saved_config["dropout"]
        print(json.dumps({
            "resume_checkpoint": "validated",
            "architecture": resume_architecture,
            "model_config": saved_config,
            "tokenizer_vocabulary_size": tokenizer.vocabulary_size,
        }, ensure_ascii=False))
    else:
        tokenizer = ByteBPETokenizer.from_stream(
            training_text_stream(), vocab_size=args.vocab_size, min_frequency=2
        )
        tokenizer.add_special_tokens([EOS_TOKEN])
    train_samples = iter_dialogue_samples(
        tokenizer, iter_dialogue_dataset(split_dir / "train.jsonl"), args.context_size
    )
    validation_samples = iter_dialogue_samples(
        tokenizer, iter_dialogue_dataset(split_dir / "validation.jsonl"), args.context_size
    )
    test_samples = iter_dialogue_samples(
        tokenizer, iter_dialogue_dataset(split_dir / "test.jsonl"), args.context_size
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
        use_kv_cache=(resume_architecture == "cached-v1"),
    )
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
