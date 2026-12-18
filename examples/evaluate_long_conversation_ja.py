"""Evaluate recall of early facts after a multi-turn Japanese conversation."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from src.origin.dialogue_data import format_dialogue_prompt
from src.origin.torch_backend import iter_generate_torch_text, load_torch_checkpoint


FILLER = [
    ("今日は天気が少し不安定ですね。", "そうですね。外出するなら天気を確認すると安心です。"),
    ("最近、短い文章を読む練習をしています。", "いいですね。毎日少しずつ続けると読みやすくなります。"),
    ("説明は難しい言葉を減らしてほしいです。", "分かりました。できるだけ分かりやすい言葉で説明します。"),
    ("作業を進めるときは、一つずつ確認したいです。", "承知しました。手順を分けて確認しながら進めます。"),
    ("今日はプログラムの整理もしました。", "お疲れさまです。整理すると後から変更しやすくなります。"),
    ("分からない部分は質問しても大丈夫ですか。", "もちろんです。気になる点はいつでも聞いてください。"),
    ("一度に多くのことを変更すると混乱しやすいです。", "その場合は変更を小さく分けて検証しましょう。"),
    ("次の作業に移る前に結果を確認したいです。", "良い進め方です。結果を確認してから次へ進みましょう。"),
]

CASES = [
    {
        "name": "project_name",
        "opening_user": "長い会話の中でも覚えておいてください。私が開発しているAIプロジェクトの名前はORIGINです。",
        "opening_assistant": "分かりました。開発中のAIプロジェクト名はORIGINですね。",
        "final_question": "最初に伝えた、私が開発しているAIプロジェクトの名前は何でしたか。",
        "required_keywords": ["ORIGIN"],
    },
    {
        "name": "gpu_preference",
        "opening_user": "学習環境の希望を伝えます。有料サービスは使わず、Kaggleの無料GPUを優先してください。",
        "opening_assistant": "承知しました。有料サービスは避け、Kaggleの無料GPUを優先します。",
        "final_question": "学習に使う環境について、最初に伝えた希望を答えてください。",
        "required_keywords": ["Kaggle", "無料"],
    },
    {
        "name": "promotion_policy",
        "opening_user": "重要な方針です。学習したモデルは、人間が品質を確認するまでは本番に反映しないでください。",
        "opening_assistant": "分かりました。人間による品質確認が終わるまでは本番に反映しません。",
        "final_question": "学習モデルを本番へ反映する条件として、最初に伝えた方針は何ですか。",
        "required_keywords": ["人間", "確認"],
    },
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()

    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model, tokenizer = load_torch_checkpoint(args.checkpoint, device=device)
    results = []
    for index, case in enumerate(CASES):
        messages = [
            {"role": "system", "content": "あなたは日本語で自然に会話するAIです。会話の前半で伝えられた情報を踏まえて回答してください。"},
            {"role": "user", "content": case["opening_user"]},
            {"role": "assistant", "content": case["opening_assistant"]},
        ]
        filler_pairs = 0
        # Keep the original fact inside the model's real context window while
        # filling most of that window with intervening dialogue turns.
        stop_filling = False
        for _ in range(16):
            for user_text, assistant_text in FILLER:
                trial = messages + [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": assistant_text},
                    {"role": "user", "content": case["final_question"]},
                ]
                trial_prompt = format_dialogue_prompt(
                    trial, include_final_assistant_prefix=True
                )
                if len(tokenizer.encode(trial_prompt)) > int(model.context_size * 0.85):
                    stop_filling = True
                    break
                messages.extend([
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": assistant_text},
                ])
                filler_pairs += 1
            if stop_filling:
                break
        messages.append({"role": "user", "content": case["final_question"]})
        prompt = format_dialogue_prompt(messages, include_final_assistant_prefix=True)
        ids = tokenizer.encode(prompt)
        original_tokens = len(ids)
        if len(ids) >= model.context_size:
            prompt = tokenizer.decode(ids[-(model.context_size - 1):])
        response = "".join(iter_generate_torch_text(
            model, tokenizer, prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=0.2,
            top_k=20,
            seed=args.seed + index,
        ))
        matched = [keyword for keyword in case["required_keywords"] if keyword in response]
        results.append({
            "case": case["name"],
            "filler_pairs": filler_pairs,
            "original_prompt_tokens": original_tokens,
            "context_size": model.context_size,
            "required_keywords": case["required_keywords"],
            "matched_keywords": matched,
            "passed": len(matched) == len(case["required_keywords"]),
            "response": response,
        })

    passed = sum(1 for row in results if row["passed"])
    report = {
        "checkpoint": args.checkpoint,
        "model_layers": model.num_layers,
        "context_size": model.context_size,
        "conversation_turns_before_recall": [row["filler_pairs"] + 1 for row in results],
        "summary": {
            "cases": len(results),
            "passed_cases": passed,
            "recall_score": passed / len(results),
            "complete_recall": passed == len(results),
        },
        "cases": results,
        "note": "This is a deterministic synthetic in-context recall test. It does not prove arbitrary long-term memory or API-side history retention.",
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
