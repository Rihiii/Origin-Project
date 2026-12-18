from __future__ import annotations

import json
from pathlib import Path

import pytest

from examples.prepare_origin_pretraining_dialogues import prepare_pretraining_dialogues


def _write_corpus(root: Path, *, duplicate_across_splits: bool = False) -> None:
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "origin-japanese-pretraining-corpus",
        "version": 1,
        "dataset": "test/japanese-wiki",
        "dataset_revision": "immutable-test-revision",
        "license": "CC-BY-SA-3.0",
    }
    (root / "pretraining_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    rows = {
        "train": [{"source_id": "1", "text": "日本語の学習用文章です。"}],
        "validation": [{"source_id": "2", "text": "検証用の日本語文章です。"}],
        "test": [{"source_id": "1" if duplicate_across_splits else "3",
                  "text": "日本語の学習用文章です。" if duplicate_across_splits
                  else "評価用の日本語文章です。"}],
    }
    for split, records in rows.items():
        (root / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
            encoding="utf-8",
        )


def test_prepare_pretraining_dialogues_preserves_splits_and_targets(tmp_path):
    corpus = tmp_path / "corpus"
    output = tmp_path / "dialogues"
    _write_corpus(corpus)

    report = prepare_pretraining_dialogues(corpus, output)

    assert report["source_dataset"] == "test/japanese-wiki"
    assert report["source_license"] == "CC-BY-SA-3.0"
    assert report["splits"]["train"]["documents"] == 1
    assert report["splits"]["validation"]["documents"] == 1
    assert report["splits"]["test"]["documents"] == 1
    rows = [json.loads(line) for line in
            (output / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[0]["messages"][0]["role"] == "user"
    assert rows[0]["messages"][1]["role"] == "assistant"
    assert rows[0]["messages"][1]["content"] == "日本語の学習用文章です。"


def test_prepare_pretraining_dialogues_rejects_cross_split_duplicates(tmp_path):
    corpus = tmp_path / "corpus"
    _write_corpus(corpus, duplicate_across_splits=True)

    with pytest.raises(ValueError, match="duplicate"):
        prepare_pretraining_dialogues(corpus, tmp_path / "dialogues")
