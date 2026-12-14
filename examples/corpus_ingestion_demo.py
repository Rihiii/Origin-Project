"""Small synthetic demonstration of the corpus ingestion pipeline."""
import json
import tempfile
from pathlib import Path

from src.origin.corpus_ingestion import ingest_corpus, verify_corpus_artifacts

with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    sources = root / "sources"
    sources.mkdir()
    documents = {
        "source-a.txt": "ORIGINは文章を読み込み、文字列をトークンへ変換します。\\n\\n同じ元ファイルの段落は一つのsplitにまとめられます。",
        "source-b.txt": "Transformerは次のトークンを予測するように学習します。",
        "source-c.txt": "日本語の学習データは出典単位で分けて評価します。",
    }
    for name, content in documents.items():
        (sources / name).write_text(content, encoding="utf-8")

    report = ingest_corpus([sources], root / "prepared", min_characters=5, seed=41)
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))
    print(json.dumps(report["source_group_counts"], ensure_ascii=False, indent=2))
    integrity = verify_corpus_artifacts(report)
    print(json.dumps(integrity, ensure_ascii=False, indent=2))
    if not integrity["valid"]:
        raise RuntimeError("corpus artifact integrity verification failed")
    if not report["split_coverage"]["ready_for_train_validation_test"]:
        raise RuntimeError("the demo must contain at least three independent source groups")
    print("Tokenizer must be fitted on train.jsonl only.")
