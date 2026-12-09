"""Interactive terminal chat for an ORIGIN PyTorch checkpoint."""
from __future__ import annotations

import argparse

from src.origin.dialogue_data import format_dialogue_prompt
from src.origin.torch_backend import generate_torch_text, load_torch_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with an ORIGIN PyTorch SFT checkpoint.")
    parser.add_argument("--checkpoint", default="checkpoints/origin-torch-sft.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    import torch
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_torch_checkpoint(args.checkpoint, device=device)
    history = []
    print(f"ORIGIN PyTorch chat ({device}). 終了するには /exit")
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
        history.append({"role": "user", "content": user_text})
        prompt = format_dialogue_prompt(history, include_final_assistant_prefix=True)
        generated = generate_torch_text(
            model, tokenizer, prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        answer = generated[len(prompt):].strip()
        print(f"ORIGIN: {answer}")
        if answer:
            history.append({"role": "assistant", "content": answer})
        # Keep the dialogue prompt bounded; model generation itself also truncates to context.
        while len(history) > 12:
            history.pop(0)


if __name__ == "__main__":
    main()
