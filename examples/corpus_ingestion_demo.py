"""Small synthetic demonstration of the corpus ingestion pipeline."""
import json
import tempfile
from pathlib import Path

from src.origin.corpus_ingestion import ingest_corpus, verify_corpus_artifacts

with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    source = root / "sample.txt"
    source.write_text(
        "ORIGINは文章を読み込み、文字列をトークンへ変換します。\n\n"
        "Transformerは次のトークンを予測するように学習します。\n\n"
        "日本語の学習データは文書単位で分割して評価します。\n",
        encoding="utf-8",
    )
    report = ingest_corpus([source], root / "prepared", min_characters=5, seed=41)
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))
    integrity = verify_corpus_artifacts(report)
    print(json.dumps(integrity, ensure_ascii=False, indent=2))
    if not integrity["valid"]:
        raise RuntimeError("corpus artifact integrity verification failed")
    print("Tokenizer must be fitted on train.jsonl only.")
