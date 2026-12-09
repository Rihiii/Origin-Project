"""Demonstrate persistent ORIGIN memory storage and retrieval."""
from pathlib import Path
from tempfile import TemporaryDirectory

from src.origin import MemoryStore

with TemporaryDirectory() as directory:
    store = MemoryStore(Path(directory) / "origin_memory.json", max_entries=100)
    store.add(
        "ORIGINはWindows PCでPython標準ライブラリ中心に開発する",
        category="project",
        tags=["ORIGIN", "Windows", "Python"],
        importance=5,
        metadata={"phase": 33},
    )
    store.add(
        "Transformerの学習済みチェックポイントはJSONで保存する",
        category="technical",
        tags=["Transformer", "checkpoint"],
        importance=4,
    )

    print("Query: Windows Python")
    for memory in store.search("Windows Python"):
        print(f"- [{memory['category']}] {memory['content']} (score={memory['score']})")

    print("Stored memories:", len(store))
