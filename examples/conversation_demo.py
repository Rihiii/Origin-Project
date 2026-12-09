"""CPU-only demonstration of ORIGIN multi-turn chat."""
import tempfile
from pathlib import Path

from src.origin import CharacterTokenizer, ConversationSession, TransformerLanguageModel

training_text = (
    "### 指示:\n会話の流れを踏まえて、ユーザーの最新の発言に返答してください。"
    "\n### 入力:\n### 会話履歴:\n### ユーザー:\nこんにちは"
    "\n### ORIGIN:\nこんにちは。\n### ユーザー:\n何で開発している？"
    "\n### ORIGIN:\nWindowsです。\n### ユーザー:\n覚えている？"
    "\n### 回答:\n### 会話終了###"
)
tokenizer = CharacterTokenizer([training_text])
model = TransformerLanguageModel(
    tokenizer.vocabulary_size, context_size=64,
    model_dimension=8, num_heads=2, seed=36,
)
with tempfile.TemporaryDirectory() as folder:
    session = ConversationSession(
        model, tokenizer, Path(folder) / "conversation.json",
        max_history_turns=4,
    )
    for index, message in enumerate(["こんにちは", "何で開発している？", "覚えている？"]):
        result = session.reply(
            message, max_new_tokens=12, temperature=0.8,
            top_k=5, seed=36 + index, stop_sequences=(),
        )
        print("User:", message)
        print("ORIGIN:", result["answer"])
        print("Context:", result["context_tokens"], "/", result["context_capacity"])
    print("Persisted turns:", len(session.export_history()))
