"""Run multi-turn conversational evaluation on an ORIGIN PyTorch checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.origin.conversation_benchmark import benchmark_conversations
from src.origin.dialogue_data import iter_dialogue_dataset
from src.origin.torch_backend import load_torch_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate full multi-turn conversations, not isolated one-shot prompts."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--dialogues", default="data/dialogues/processed/test.jsonl",
        help="Use a held-out test split, not the training data.",
    )
    parser.add_argument("--output", default="reports/conversation_benchmark.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--profile", choices=("api_like", "legacy"), default="api_like",
        help="api_like (default) matches production generation; legacy keeps "
             "the pre-2026-12-31 defaults for comparison with older reports.",
    )
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-dialogues", type=int)
    parser.add_argument("--max-history-turns", type=int, default=100)
    parser.add_argument("--minimum-user-turns", type=int, default=2)
    args = parser.parse_args()

    model, tokenizer = load_torch_checkpoint(args.checkpoint, device=args.device)
    report = benchmark_conversations(
        model,
        tokenizer,
        (dialogue for dialogue in iter_dialogue_dataset(args.dialogues)
         if sum(message["role"] == "user" for message in dialogue["messages"]) >= args.minimum_user_turns),
        profile=args.profile,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
        max_history_turns=args.max_history_turns,
        max_dialogues=args.max_dialogues,
    )
    report["checkpoint_path"] = args.checkpoint
    report["dialogue_path"] = args.dialogues
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Review report: {destination}")


if __name__ == "__main__":
    main()
