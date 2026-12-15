"""Interactive terminal chat for an ORIGIN PyTorch checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.origin.torch_backend import load_torch_checkpoint
from src.origin.torch_conversation import TorchConversationSession
from src.origin.memory import MemoryStore


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chat with an ORIGIN PyTorch SFT checkpoint."
    )
    parser.add_argument("--checkpoint", default="checkpoints/origin-torch-sft.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--history", default="data/origin_torch_chat_history.json")
    parser.add_argument("--memory", default="data/origin_torch_memory.json")
    parser.add_argument("--memory-limit", type=int, default=3)
    parser.add_argument("--max-history-turns", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument(
        "--system-prompt",
        default=(
            "あなたはORIGINです。自然で親しみやすい日本語で会話してください。"
            "会話の流れを踏まえ、相手の話し方や求める詳しさに合わせて答えてください。"
            "雑談では簡潔に、相談では相手の気持ちを尊重し、必要な場合だけ確認してください。"
            "知らないことは断定せず、同じ定型文を繰り返さないでください。"
        ),
    )
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_torch_checkpoint(args.checkpoint, device=device)
    memory_store = MemoryStore(Path(args.memory))
    session = TorchConversationSession(
        model, tokenizer, Path(args.history),
        max_history_turns=args.max_history_turns,
        system_prompt=args.system_prompt,
        memory_store=memory_store,
        memory_limit=args.memory_limit,
    )
    print(
        f"ORIGIN PyTorch chat ({device}) / "
        f"履歴最大{args.max_history_turns}往復 / context {model.context_size}"
    )
    print("/reset で会話を消去、/remember 内容 で記憶を保存、/memories で保存一覧、/exit で終了します。")

    while True:
        try:
            user_text = input("\nあなた: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n終了します。")
            break
        if not user_text:
            continue
        if user_text.lower() in {"/exit", "/quit"}:
            break
        if user_text.lower() == "/reset":
            session.clear()
            print("ORIGIN: 会話履歴をリセットしました。")
            continue
        if user_text.lower() == "/memories":
            saved = memory_store.list_memories()
            if not saved:
                print("ORIGIN: 保存された記憶はまだありません。")
            else:
                for item in saved:
                    print(f"[{item['id']}] {item['content']}")
            continue
        if user_text.startswith("/remember "):
            fact = user_text[len("/remember "):].strip()
            if not fact:
                print("ORIGIN: 保存する内容を入力してください。")
                continue
            try:
                saved = session.add_memory(fact)
            except (ValueError, TypeError, OSError) as error:
                print(f"ORIGIN: 記憶を保存できませんでした。{error}")
            else:
                print(f"ORIGIN: 記憶を保存しました。ID: {saved['id']}")
            continue
        try:
            result = session.reply(
                user_text,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
            )
        except (ValueError, RuntimeError, OSError) as error:
            print(f"ORIGIN: 生成できませんでした。{error}")
            continue
        print(f"ORIGIN: {result['answer']}")
        if result["prompt_was_trimmed"]:
            print(
                f"[会話履歴を調整しました。今回の入力: "
                f"{result['prompt_tokens']}/{result['context_capacity']} tokens]"
            )


if __name__ == "__main__":
    main()
