"""Demonstrate generation with and without retrieved memory."""
import tempfile
from pathlib import Path

from src.origin import (
    CharacterTokenizer, MemoryStore, TransformerLanguageModel,
    compare_memory_augmented_generation,
)

documents = [
    "ORIGINはWindowsで開発する。",
    "ORIGINはPython標準ライブラリを中心に実装する。",
    "ORIGINは自作Transformerで文章生成を目指す。",
]
tokenizer = CharacterTokenizer(documents + ["ORIGIN Windows Python"])
model = TransformerLanguageModel(
    tokenizer.vocabulary_size, context_size=16,
    model_dimension=8, num_heads=2, seed=34,
)
with tempfile.TemporaryDirectory() as folder:
    store = MemoryStore(Path(folder) / "memory.json")
    for document in documents:
        store.add(document, category="project", importance=5)
    comparison = compare_memory_augmented_generation(
        model, tokenizer, store, "ORIGIN Windows",
        max_new_tokens=12, temperature=0.8, top_k=5, seed=11,
        reference_texts=documents,
    )
    print("Retrieved:", [item["content"] for item in comparison["with_memory"]["retrieved_memories"]])
    print("With memory:", comparison["with_memory"]["answer"])
    print("Without memory:", comparison["without_memory"]["answer"])
    print("Reference diagnostics:", comparison["reference_comparison"])
    print("Context usage:", {
        "memory_tokens": comparison["with_memory"]["memory_tokens_used"],
        "query_tokens": comparison["with_memory"]["query_tokens_used"],
        "capacity": comparison["with_memory"]["context_capacity"],
    })
