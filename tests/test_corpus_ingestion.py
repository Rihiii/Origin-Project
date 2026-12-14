"""Tests for streaming corpus ingestion."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.origin.corpus_ingestion import (
    discover_corpus_files, ingest_corpus, verify_corpus_artifacts,
)


class CorpusIngestionTests(unittest.TestCase):
    def test_ingests_text_and_jsonl_deduplicates_and_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "input"
            root.mkdir()
            (root / "a.txt").write_text(
                "これは十分に長い日本語の文章です。\n\n別の文章として学習に使います。\n",
                encoding="utf-8",
            )
            (root / "b.jsonl").write_text(
                json.dumps({"text": "これは十分に長い日本語の文章です。"}, ensure_ascii=False)
                + "\n" + json.dumps({"text": "三つ目となる別の日本語文章です。"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(len(discover_corpus_files([root])), 2)
            report = ingest_corpus([root], Path(folder) / "out", min_characters=5, seed=7)
            self.assertEqual(report["counts"]["documents_seen"], 4)
            self.assertEqual(report["counts"]["duplicates"], 1)
            total = sum(report["counts"].get(key, 0) for key in ("train", "validation", "test"))
            self.assertEqual(total, 3)
            self.assertTrue(report["split_coverage"]["ready_for_train_validation_test"])
            self.assertEqual(report["split_coverage"]["missing_splits"], [])
            self.assertTrue((Path(folder) / "out" / "corpus_report.json").exists())

    def test_small_corpus_seeds_each_split_before_random_assignment(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.txt"
            source.write_text(
                "一つ目の十分に長い独立した学習文章です。\n\n"
                "二つ目の十分に長い独立した学習文章です。\n\n"
                "三つ目の十分に長い独立した学習文章です。\n",
                encoding="utf-8",
            )
            report = ingest_corpus([source], Path(folder) / "out", min_characters=5, seed=19)
            self.assertEqual(report["split_coverage"]["counts"], {
                "train": 1, "validation": 1, "test": 1,
            })
            self.assertTrue(report["split_coverage"]["ready_for_train_validation_test"])

    def test_reports_missing_splits_when_fewer_than_three_documents_survive(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.txt"
            source.write_text("一つだけの十分に長い学習文章です。", encoding="utf-8")
            report = ingest_corpus([source], Path(folder) / "out", min_characters=5)
            self.assertEqual(report["split_coverage"]["missing_splits"], ["validation", "test"])
            self.assertFalse(report["split_coverage"]["ready_for_train_validation_test"])

    def test_artifact_manifest_hashes_and_verifies_split_files(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.txt"
            source.write_text(
                "最初の検証用コーパス文章です。\n\n"
                "二番目の検証用コーパス文章です。\n\n"
                "三番目の検証用コーパス文章です。\n",
                encoding="utf-8",
            )
            output = Path(folder) / "out"
            report = ingest_corpus([source], output, min_characters=5)
            saved_report = json.loads((output / "corpus_report.json").read_text(encoding="utf-8"))
            verification = verify_corpus_artifacts(saved_report)
            self.assertTrue(verification["valid"])
            self.assertEqual(verification["checked"], ["train", "validation", "test"])
            for split in ("train", "validation", "test"):
                artifact = report["artifacts"][split]
                path = Path(report["outputs"][split])
                raw = path.read_bytes()
                self.assertEqual(artifact["sha256"], hashlib.sha256(raw).hexdigest())
                self.assertEqual(artifact["bytes"], len(raw))
                self.assertEqual(artifact["records"], report["split_coverage"]["counts"][split])

            Path(report["outputs"]["validation"]).write_text(
                "tampered\n", encoding="utf-8"
            )
            tampered = verify_corpus_artifacts(saved_report)
            self.assertFalse(tampered["valid"])
            self.assertTrue(any(
                item["split"] == "validation" and item["field"] == "sha256"
                for item in tampered["mismatches"]
            ))

            Path(report["outputs"]["test"]).unlink()
            missing = verify_corpus_artifacts(saved_report)
            self.assertFalse(missing["valid"])
            self.assertIn(
                {"split": "test", "reason": "missing_file"},
                missing["mismatches"],
            )
    def test_disk_backed_deduplication_cleans_temporary_index(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "large.jsonl"
            records = []
            for index in range(1200):
                records.append({
                    "text": f"大量コーパスの学習文章番号{index:06d}に固有の情報があります。"
                })
                if index % 10 == 0:
                    records.append(records[-1])
            source.write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
                encoding="utf-8",
            )
            output = root / "out"
            report = ingest_corpus([source], output, min_characters=5, seed=53)

            self.assertEqual(report["counts"]["accepted_documents"], 1200)
            self.assertEqual(report["counts"]["duplicates"], 120)
            self.assertTrue(verify_corpus_artifacts(report)["valid"])
            self.assertEqual(list(output.glob(".origin-corpus-dedupe-*")), [])
            self.assertFalse((output / ".corpus_ingestion_in_progress").exists())

    def test_interrupted_split_replacement_blocks_verification_and_rerun_recovers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.txt"
            source.write_text(
                "最初の十分に長いコーパス文章です。\n\n"
                "二番目の十分に長いコーパス文章です。\n\n"
                "三番目の十分に長いコーパス文章です。\n",
                encoding="utf-8",
            )
            output = root / "out"
            first_report = ingest_corpus([source], output, min_characters=5, seed=59)

            with source.open("a", encoding="utf-8") as handle:
                handle.write("\n四番目となる別の学習用コーパス文章です。\n")

            original_replace = Path.replace

            def fail_validation_replace(path, target):
                if path.name == "validation.jsonl.tmp":
                    raise OSError("simulated split replacement failure")
                return original_replace(path, target)

            with patch.object(Path, "replace", new=fail_validation_replace):
                with self.assertRaisesRegex(OSError, "simulated split replacement failure"):
                    ingest_corpus([source], output, min_characters=5, seed=59)

            marker = output / ".corpus_ingestion_in_progress"
            self.assertTrue(marker.exists())
            blocked = verify_corpus_artifacts(first_report)
            self.assertFalse(blocked["valid"])
            self.assertEqual(
                blocked["mismatches"],
                [{"reason": "generation_in_progress"}],
            )
            self.assertEqual(list(output.glob(".origin-corpus-dedupe-*")), [])

            recovered_report = ingest_corpus([source], output, min_characters=5, seed=59)
            self.assertFalse(marker.exists())
            self.assertTrue(verify_corpus_artifacts(recovered_report)["valid"])

    def test_rejects_short_and_long_documents(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.txt"
            source.write_text("短い\n\n" + "長" * 30, encoding="utf-8")
            report = ingest_corpus([source], Path(folder) / "out",
                                   min_characters=5, max_characters=20)
            self.assertEqual(report["counts"]["too_short"], 1)
            self.assertEqual(report["counts"]["too_long"], 1)

    def test_invalid_ratios_and_missing_files(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                ingest_corpus([], folder, train_ratio=0.9, validation_ratio=0.2)
            with self.assertRaises(FileNotFoundError):
                ingest_corpus([Path(folder) / "missing.txt"], folder)

    def test_invalid_utf8_file_is_rejected_before_any_documents_are_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "late-invalid-utf8.txt"
            valid_prefix = (
                "これは先に読めてしまう可能性がある十分に長い段落です。\\n\\n"
                + ("後半にも有効な文章が続きます。\\n" * 6000)
            ).encode("utf-8")
            source.write_bytes(valid_prefix + b"\\xff")
            report = ingest_corpus(
                [source], Path(folder) / "out", min_characters=5,
            )
            self.assertEqual(report["counts"].get("accepted_documents", 0), 0)
            self.assertEqual(report["counts"]["unreadable_files"], 1)
            self.assertEqual(report["split_coverage"]["missing_splits"], [
                "train", "validation", "test",
            ])
            self.assertTrue(verify_corpus_artifacts(report)["valid"])

    def test_relative_output_paths_are_resolved_for_later_verification(self):
        import os

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.txt"
            source.write_text(
                "一つ目の十分に長い検証用コーパス文章です。\\n\\n"
                "二つ目の十分に長い検証用コーパス文章です。\\n\\n"
                "三つ目の十分に長い検証用コーパス文章です。\\n",
                encoding="utf-8",
            )
            previous = Path.cwd()
            try:
                os.chdir(root)
                report = ingest_corpus([source], "relative-output", min_characters=5)
                outputs = report["outputs"]
                self.assertTrue(all(Path(value).is_absolute() for value in outputs.values()))
            finally:
                os.chdir(previous)
            self.assertTrue(verify_corpus_artifacts(report)["valid"])

    def test_jsonl_invalid_rows_are_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.jsonl"
            source.write_text("{bad json}\n42\n" + json.dumps({"text": "これは十分な長さのテスト用文章です。"}) + "\n",
                              encoding="utf-8")
            report = ingest_corpus([source], Path(folder) / "out", min_characters=5)
            self.assertEqual(report["counts"]["invalid_json"], 1)
            self.assertEqual(report["counts"]["invalid_record"], 1)


if __name__ == "__main__":
    unittest.main()
