"""Tests for review-gated Origin Oracle conversation datasets."""
import json
import tempfile
import unittest
from pathlib import Path

from src.origin.oracle_dataset import (
    audit_oracle_splits,
    export_oracle_sft_splits,
    prepare_oracle_splits,
    validate_oracle_conversation,
)


def record(index, status="reviewed", category="conversation"):
    return {
        "id": f"oracle-{index}",
        "category": category,
        "messages": [
            {"role": "system", "content": "あなたは丁寧で正確な日本語アシスタントです。"},
            {"role": "user", "content": f"質問{index}について、理由を含めて説明してください。"},
            {"role": "assistant", "content": f"回答{index}です。根拠と前提を分けて説明します。"},
        ],
        "provenance": {
            "source": "project_authored",
            "license": "project_internal",
            "authoring_method": "human_authored",
            "review_status": status,
        },
    }


class OracleDatasetTests(unittest.TestCase):
    def _source(self, root, rows):
        path = root / "source.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_validates_conversation_and_provenance(self):
        result = validate_oracle_conversation(record(1))
        self.assertEqual(result["messages"][-1]["role"], "assistant")

    def test_rejects_missing_provenance(self):
        item = record(1)
        del item["provenance"]["license"]
        with self.assertRaisesRegex(ValueError, "provenance.license"):
            validate_oracle_conversation(item)

    def test_rejects_invalid_status_and_category(self):
        item = record(1, status="auto_approved")
        with self.assertRaises(ValueError):
            validate_oracle_conversation(item)
        item = record(1)
        item["category"] = "made_up"
        with self.assertRaises(ValueError):
            validate_oracle_conversation(item)

    def test_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self._source(root, [record(1), record(1)])
            with self.assertRaisesRegex(ValueError, "duplicate Oracle conversation id"):
                prepare_oracle_splits(source, root / "splits")

    def test_deterministic_splits_and_sft_export(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self._source(root, [record(i) for i in range(30)])
            first, second = root / "first", root / "second"
            a = prepare_oracle_splits(source, first, seed=77)
            b = prepare_oracle_splits(source, second, seed=77)
            self.assertEqual(a["splits"], b["splits"])
            self.assertTrue(a["ready_for_sft_export"])
            for split in ("train", "validation", "test"):
                self.assertEqual((first / f"{split}.jsonl").read_text(), (second / f"{split}.jsonl").read_text())
            export = export_oracle_sft_splits(first, root / "sft")
            self.assertTrue(export["training_safety"]["assistant_loss_only"])
            self.assertGreater(export["counts"]["train"], 0)

    def test_unreviewed_data_blocks_sft_export(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self._source(root, [record(i, status="draft") for i in range(12)])
            splits = root / "splits"
            report = prepare_oracle_splits(source, splits)
            self.assertFalse(report["ready_for_sft_export"])
            with self.assertRaisesRegex(ValueError, "blocked"):
                export_oracle_sft_splits(splits, root / "sft")

    def test_unspecified_provenance_blocks_export(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = [record(i) for i in range(12)]
            rows[0]["provenance"]["source"] = "unspecified"
            source = self._source(root, rows)
            splits = root / "splits"
            report = prepare_oracle_splits(source, splits)
            self.assertFalse(report["ready_for_sft_export"])

    def test_exact_duplicate_conversations_are_deduplicated(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            duplicate = record(0)
            # A different ID does not make the same conversation unique.
            duplicate["id"] = "renamed-copy"
            source = self._source(root, [record(i) for i in range(12)] + [duplicate])
            report = prepare_oracle_splits(source, root / "splits")
            self.assertEqual(report["duplicates_removed"], 1)
            self.assertEqual(sum(v["conversations"] for v in report["splits"].values()), 12)

    def test_cross_split_exact_leakage_is_detected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            split = root / "splits"
            split.mkdir()
            duplicate = record(99)
            for name in ("train", "validation", "test"):
                row = duplicate if name != "test" else record(100)
                (split / f"{name}.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            report = audit_oracle_splits(split)
            self.assertFalse(report["ready_for_training_review"])
            self.assertTrue(any(item.startswith("cross_split_exact_duplicates") for item in report["errors"]))

    def test_requires_three_unique_conversations(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self._source(root, [record(1), record(2)])
            with self.assertRaisesRegex(ValueError, "at least three"):
                prepare_oracle_splits(source, root / "splits")


if __name__ == "__main__":
    unittest.main()
