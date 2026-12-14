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
from src.origin.prepared_corpus import audit_prepared_corpus_splits


class CorpusIngestionTests(unittest.TestCase):
    def test_ingests_text_and_jsonl_deduplicates_and_keeps_source_groups_together(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "input"
            root.mkdir()
            first = "これは十分に長い日本語の文章です。"
            second = "別の文章として学習に使います。"
            third = "三つ目となる別の日本語文章です。"
            fourth = "四つ目の独立した日本語学習文章です。"
            (root / "a.txt").write_text(
                first + "\n\n" + second + "\n",
                encoding="utf-8",
            )
            (root / "b.jsonl").write_text(
                "".join(
                    json.dumps(row, ensure_ascii=False) + "\n"
                    for row in (
                        {"text": first, "source": "duplicate-source"},
                        {"text": third, "group_id": "source-c"},
                        {"text": fourth, "group_id": "source-c"},
                    )
                ),
                encoding="utf-8",
            )
            (root / "c.txt").write_text(
                "五つ目となる別の独立文章です。\n",
                encoding="utf-8",
            )
            self.assertEqual(len(discover_corpus_files([root])), 3)
            output = Path(folder) / "out"
            report = ingest_corpus([root], output, min_characters=5, seed=7)
            self.assertEqual(report["counts"]["documents_seen"], 6)
            self.assertEqual(report["counts"]["duplicates"], 1)
            self.assertEqual(report["counts"]["accepted_documents"], 5)
            total = sum(report["split_coverage"]["counts"].values())
            self.assertEqual(total, 5)
            self.assertEqual(report["source_group_counts"], {
                "train": 1, "validation": 1, "test": 1,
            })
            self.assertTrue(report["split_coverage"]["ready_for_train_validation_test"])
            self.assertTrue(verify_corpus_artifacts(report)["valid"])
            split_rows = {
                name: [
                    json.loads(line)
                    for line in Path(report["outputs"][name]).read_text(
                        encoding="utf-8"
                    ).splitlines()
                    if line
                ]
                for name in ("train", "validation", "test")
            }
            a_rows = [
                row for rows in split_rows.values() for row in rows
                if row["source"] == "a.txt"
            ]
            self.assertEqual({row["source_group"] for row in a_rows}.__len__(), 1)
            self.assertTrue(all(
                row["source"] == "a.txt" for row in split_rows["train"]
            ))
            c_group_rows = [
                row for rows in split_rows.values() for row in rows
                if row["text"] in (third, fourth)
            ]
            self.assertEqual({row["source_group"] for row in c_group_rows}.__len__(), 1)
            self.assertEqual(
                next(name for name, rows in split_rows.items()
                     if any(row in c_group_rows for row in rows)),
                "validation",
            )
            self.assertNotIn("source-c", json.dumps(split_rows, ensure_ascii=False))
            self.assertTrue((output / "corpus_report.json").exists())

    def test_all_paragraphs_from_one_text_file_stay_in_a_single_split(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "single-source.txt"
            source.write_text(
                "一つ目の長い独立した学習文章がここにあります。\n\n"
                "二つ目の長い独立した学習文章がここにあります。\n\n"
                "三つ目の長い独立した学習文章がここにあります。\n",
                encoding="utf-8",
            )
            report = ingest_corpus(
                [source], root / "out", min_characters=5, seed=23,
            )
            non_empty = [
                name for name, count in report["split_coverage"]["counts"].items()
                if count
            ]
            self.assertEqual(non_empty, ["train"])
            self.assertEqual(report["source_group_counts"], {
                "train": 1, "validation": 0, "test": 0,
            })
            self.assertEqual(
                report["split_coverage"]["missing_splits"],
                ["validation", "test"],
            )
            records = [
                json.loads(line)
                for line in Path(report["outputs"]["train"]).read_text(
                    encoding="utf-8"
                ).splitlines()
                if line
            ]
            self.assertEqual(len(records), 3)
            self.assertEqual(len({row["source_group"] for row in records}), 1)

    def test_jsonl_rows_without_source_metadata_are_independent_documents(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "records.jsonl"
            source.write_text(
                "".join(
                    json.dumps({"text": text}, ensure_ascii=False) + "\n"
                    for text in (
                        "一つ目の独立した十分な長さのJSONL文書です。",
                        "二つ目の独立した十分な長さのJSONL文書です。",
                        "三つ目の独立した十分な長さのJSONL文書です。",
                    )
                ),
                encoding="utf-8",
            )
            report = ingest_corpus(
                [source], root / "out", min_characters=5, seed=29,
            )
            self.assertEqual(report["split_coverage"]["counts"], {
                "train": 1, "validation": 1, "test": 1,
            })
            self.assertEqual(report["source_group_counts"], {
                "train": 1, "validation": 1, "test": 1,
            })
            self.assertTrue(report["split_coverage"]["ready_for_train_validation_test"])

    def test_jsonl_source_field_groups_related_rows_without_group_id(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "records.jsonl"
            rows = (
                {"text": "同じ出典からの最初の十分な学習用文章です。", "source": "book-A"},
                {"text": "同じ出典からの二番目の十分な学習用文章です。", "source": "book-A"},
                {"text": "別の出典に属する三番目の学習用文章です。", "source": "book-B"},
                {"text": "さらに別の独立した四番目の学習用文章です。", "source": "book-C"},
            )
            source.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            report = ingest_corpus(
                [source], root / "out", min_characters=5, seed=31,
            )
            self.assertEqual(report["source_group_counts"], {
                "train": 1, "validation": 1, "test": 1,
            })
            split_rows = {
                name: [
                    json.loads(line)
                    for line in Path(report["outputs"][name]).read_text(
                        encoding="utf-8"
                    ).splitlines()
                    if line
                ]
                for name in ("train", "validation", "test")
            }
            related = [
                (split, row)
                for split, records in split_rows.items()
                for row in records
                if row["text"] in (rows[0]["text"], rows[1]["text"])
            ]
            self.assertEqual(len(related), 2)
            self.assertEqual({split for split, _ in related}, {"train"})
            self.assertEqual(
                len({row["source_group"] for _, row in related}),
                1,
            )
            serialized = json.dumps(split_rows, ensure_ascii=False)
            self.assertNotIn("book-A", serialized)
            self.assertNotIn("book-B", serialized)
            self.assertNotIn("book-C", serialized)
            self.assertTrue(verify_corpus_artifacts(report)["valid"])

    def test_small_corpus_seeds_each_split_by_distinct_source_group(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, text in (
                ("a.txt", "一つ目の十分に長い独立した学習文章です。"),
                ("b.txt", "二つ目の十分に長い独立した学習文章です。"),
                ("c.txt", "三つ目の十分に長い独立した学習文章です。"),
            ):
                (root / name).write_text(text, encoding="utf-8")
            report = ingest_corpus(
                [root], root / "out", min_characters=5, seed=19,
            )
            self.assertEqual(report["split_coverage"]["counts"], {
                "train": 1, "validation": 1, "test": 1,
            })
            self.assertEqual(report["source_group_counts"], {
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
    def test_prepared_training_audit_enforces_ingestion_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "sources"
            source.mkdir()
            for index in range(3):
                (source / f"{index}.txt").write_text(
                    f"これは学習用の異なる文書番号{index}です。\n",
                    encoding="utf-8",
                )
            output = root / "prepared"
            ingest_corpus([source], output, min_characters=1, seed=17)

            audit = audit_prepared_corpus_splits(output)
            self.assertTrue(audit["ready_for_training_review"])
            self.assertTrue(audit["artifact_verification"]["valid"])
            self.assertEqual(
                audit["artifact_verification"]["checked"],
                ["train", "validation", "test"],
            )

            with (output / "train.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"text": "変更された別の学習データです。"}) + "\n")
            with self.assertRaisesRegex(ValueError, "artifact verification failed"):
                audit_prepared_corpus_splits(output)

    def test_prepared_training_audit_rejects_ingestion_marker(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "sources"
            source.mkdir()
            for index in range(3):
                (source / f"{index}.txt").write_text(
                    f"中断保護を検査する文書番号{index}です。\n",
                    encoding="utf-8",
                )
            output = root / "prepared"
            ingest_corpus([source], output, min_characters=1, seed=19)
            (output / ".corpus_ingestion_in_progress").write_text(
                "simulated interrupted refresh\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "ingestion is incomplete"):
                audit_prepared_corpus_splits(output)

    def test_prepared_training_audit_rechecks_manifest_after_semantic_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "sources"
            source.mkdir()
            for index in range(3):
                (source / f"{index}.txt").write_text(
                    f"監査中の変更を検出する文書番号{index}です。\n",
                    encoding="utf-8",
                )
            output = root / "prepared"
            ingest_corpus([source], output, min_characters=1, seed=29)

            def mutate_during_audit(directory):
                with (output / "train.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps({"text": "監査中に追加された別データです。"}) + "\n"
                    )
                return {"ready_for_training_review": True, "errors": []}

            with patch(
                "src.origin.prepared_corpus.audit_corpus_splits",
                side_effect=mutate_during_audit,
            ):
                with self.assertRaisesRegex(ValueError, "changed during audit"):
                    audit_prepared_corpus_splits(output)

    def test_prepared_training_audit_rejects_symlinked_split_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "sources"
            source.mkdir()
            for index in range(3):
                (source / f"{index}.txt").write_text(
                    f"シンボリックリンクを検出する文章番号{index}です。\n",
                    encoding="utf-8",
                )
            output = root / "prepared"
            ingest_corpus([source], output, min_characters=1, seed=31)
            outside = root / "outside.jsonl"
            outside.write_text(
                (output / "train.jsonl").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (output / "train.jsonl").unlink()
            (output / "train.jsonl").symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "does not match"):
                audit_prepared_corpus_splits(output)

    def test_prepared_training_audit_rejects_manifest_path_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "sources"
            source.mkdir()
            for index in range(3):
                (source / f"{index}.txt").write_text(
                    f"分割先の検証を行う文章番号{index}です。\n",
                    encoding="utf-8",
                )
            output = root / "prepared"
            ingest_corpus([source], output, min_characters=1, seed=23)
            report_path = output / "corpus_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["outputs"]["train"] = str(root / "outside.jsonl")
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "does not match"):
                audit_prepared_corpus_splits(output)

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
                "これは先に読めてしまう可能性がある十分に長い段落です。\n\n"
                + ("後半にも有効な文章が続きます。\n" * 6000)
            ).encode("utf-8")
            source.write_bytes(valid_prefix + b"\xff")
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
                "一つ目の十分に長い検証用コーパス文章です。\n\n"
                "二つ目の十分に長い検証用コーパス文章です。\n\n"
                "三つ目の十分に長い検証用コーパス文章です。\n",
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
