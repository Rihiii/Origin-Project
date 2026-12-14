"""Tests for persisted dialogue splits and the prepared SFT workflow."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.origin.dialogue_sft import (
    _ReiterableSampleBatches,
    _iter_training_texts,
    train_prepared_dialogues,
)
from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.dialogue_data import EOS_TOKEN, ROLE_PREFIX, iter_dialogue_dataset
from src.origin.dialogue_workflow import _build_training_texts
from src.origin.transformer_language_model import TransformerLanguageModel
from src.origin.prepared_dialogues import (
    audit_prepared_dialogues,
    load_prepared_dialogue_splits,
    prepare_dialogue_splits,
    verify_prepared_dialogue_artifacts,
)


def sample_dialogues(count=12):
    return [
        {"messages": [
            {"role": "user", "content": f"日本語の質問番号{index}について説明してください。"},
            {"role": "assistant", "content": f"これは回答番号{index}です。理由も含めて説明します。"},
        ]}
        for index in range(count)
    ]


class PreparedDialogueTests(unittest.TestCase):
    def test_prepare_persist_and_reload_without_reshuffling(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in sample_dialogues()),
                encoding="utf-8",
            )
            output = root / "splits"
            report = prepare_dialogue_splits(source, output, seed=17)
            self.assertTrue(report["ready_for_training_review"])
            self.assertFalse((output / ".dialogue_split_in_progress").exists())
            first, audit = load_prepared_dialogue_splits(output)
            second, _ = load_prepared_dialogue_splits(output)
            self.assertEqual(first, second)
            self.assertEqual(audit["splits"]["train"]["dialogues"], len(first["train"]))
            self.assertEqual(sum(map(len, first.values())), 12)

    def test_streaming_split_is_reproducible_and_keeps_exact_duplicates_together(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            duplicate = sample_dialogues(1)[0]
            source_records = sample_dialogues(30) + [duplicate, duplicate]
            source = root / "source.jsonl"
            source.write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in source_records),
                encoding="utf-8",
            )
            first_dir, second_dir = root / "first", root / "second"
            first = prepare_dialogue_splits(source, first_dir, seed=123)
            second = prepare_dialogue_splits(source, second_dir, seed=123)
            self.assertEqual(first["splits"], second["splits"])
            self.assertEqual(
                {name: (first_dir / f"{name}.jsonl").read_text(encoding="utf-8")
                 for name in ("train", "validation", "test")},
                {name: (second_dir / f"{name}.jsonl").read_text(encoding="utf-8")
                 for name in ("train", "validation", "test")},
            )
            self.assertTrue(first["ready_for_training_review"])
            self.assertEqual(
                sum(item["dialogues"] for item in first["splits"].values()),
                len(sample_dialogues(30)),
            )
            self.assertEqual(first["source_dialogues"], len(source_records))
            self.assertEqual(first["duplicates_removed"], 2)

    def test_split_manifest_verifies_artifacts_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in sample_dialogues()),
                encoding="utf-8",
            )
            output = root / "splits"
            report = prepare_dialogue_splits(source, output, seed=101)
            manifest_path = output / "dialogue_split_manifest.json"
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(set(manifest["artifacts"]), {"train", "validation", "test"})
            self.assertTrue(report["artifact_verification"]["valid"])

            verification = verify_prepared_dialogue_artifacts(output)
            self.assertTrue(verification["valid"])
            self.assertEqual(verification["checked"], ["train", "validation", "test"])

            validation = output / "validation.jsonl"
            with validation.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(sample_dialogues(13)[12], ensure_ascii=False) + "\n")
            tampered = verify_prepared_dialogue_artifacts(output)
            self.assertFalse(tampered["valid"])
            self.assertTrue(any(
                item.get("split") == "validation" and item.get("field") == "sha256"
                for item in tampered["mismatches"]
            ))
            with self.assertRaisesRegex(ValueError, "artifact verification failed"):
                load_prepared_dialogue_splits(output)

    def test_related_dialogues_with_same_group_id_stay_in_one_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dialogues = sample_dialogues(18)
            for index, dialogue in enumerate(dialogues):
                dialogue["group_id"] = f"source-document-{index // 2}"
            source = root / "grouped.jsonl"
            source.write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in dialogues),
                encoding="utf-8",
            )
            output = root / "splits"
            report = prepare_dialogue_splits(source, output, seed=71)
            self.assertTrue(report["ready_for_training_review"])

            groups_by_split = {}
            for name in ("train", "validation", "test"):
                rows = [
                    json.loads(line)
                    for line in (output / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                groups_by_split[name] = {row["group_id"] for row in rows}
            self.assertFalse(groups_by_split["train"] & groups_by_split["validation"])
            self.assertFalse(groups_by_split["train"] & groups_by_split["test"])
            self.assertFalse(groups_by_split["validation"] & groups_by_split["test"])
            self.assertEqual(report["cross_split_group_leakage"], [])

    def test_duplicate_content_bridges_two_provenance_groups_before_splitting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = sample_dialogues(6)
            first = dict(base[0], group_id="source-A")
            second = dict(base[1], group_id="source-B")
            bridge = dict(base[0], group_id="source-B")
            related_a = dict(base[2], group_id="source-A")
            related_b = dict(base[3], group_id="source-B")
            independent_c = dict(base[4], group_id="source-C")
            independent_d = dict(base[5], group_id="source-D")
            records = [
                first, second, bridge, related_a,
                related_b, independent_c, independent_d,
            ]
            source = root / "bridged.jsonl"
            source.write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
                encoding="utf-8",
            )
            output = root / "splits"
            report = prepare_dialogue_splits(source, output, seed=811)
            self.assertTrue(report["ready_for_training_review"])
            self.assertEqual(report["duplicates_removed"], 1)

            split_for_group = {}
            for split in ("train", "validation", "test"):
                rows = [
                    json.loads(line)
                    for line in (output / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                for row in rows:
                    group_id = row.get("group_id")
                    if group_id in {"source-A", "source-B"}:
                        split_for_group.setdefault(group_id, split)
                        self.assertEqual(split_for_group[group_id], split)
            self.assertIn("source-A", split_for_group)
            self.assertIn("source-B", split_for_group)
            self.assertEqual(split_for_group["source-A"], split_for_group["source-B"])

    def test_interrupted_split_generation_marker_blocks_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in sample_dialogues()),
                encoding="utf-8",
            )
            output = root / "splits"
            prepare_dialogue_splits(source, output, seed=131)
            marker = output / ".dialogue_split_in_progress"
            marker.write_text("incomplete\n", encoding="utf-8")
            audit = audit_prepared_dialogues(output)
            self.assertFalse(audit["ready_for_training_review"])
            self.assertIn("split_generation_incomplete", audit["errors"])
            verification = verify_prepared_dialogue_artifacts(output)
            self.assertFalse(verification["valid"])
            self.assertEqual(
                verification["mismatches"],
                [{"reason": "generation_in_progress"}],
            )
            with self.assertRaisesRegex(ValueError, "generation is incomplete"):
                load_prepared_dialogue_splits(output)

    def test_legacy_prepared_splits_without_manifest_remain_loadable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = sample_dialogues(3)
            for name, record in zip(("train", "validation", "test"), records):
                (root / f"{name}.jsonl").write_text(
                    json.dumps(record, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            self.assertFalse((root / "dialogue_split_manifest.json").exists())
            splits, audit = load_prepared_dialogue_splits(root)
            self.assertEqual([len(splits[name]) for name in ("train", "validation", "test")], [1, 1, 1])
            self.assertIsNone(audit["artifact_verification"]["valid"])
            self.assertTrue(audit["artifact_verification"]["legacy_without_manifest"])

    def test_validate_dialogue_group_id_contract(self):
        valid = dict(sample_dialogues(1)[0], group_id="  source-123  ")
        from src.origin.dialogue_data import validate_dialogues
        self.assertEqual(validate_dialogues([valid])[0]["group_id"], "source-123")
        for invalid in ("", "   ", "x" * 257, "source\nid"):
            with self.subTest(group_id=invalid):
                with self.assertRaises(ValueError):
                    validate_dialogues([dict(sample_dialogues(1)[0], group_id=invalid)])

    def test_audit_rejects_cross_split_provenance_group_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, dialogue in (
                ("train", sample_dialogues(1)[0]),
                ("validation", sample_dialogues(2)[1]),
                ("test", sample_dialogues(3)[2]),
            ):
                dialogue["group_id"] = "shared-source-document" if name != "test" else "other-source"
                (root / f"{name}.jsonl").write_text(
                    json.dumps(dialogue, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            audit = audit_prepared_dialogues(root)
            self.assertFalse(audit["ready_for_training_review"])
            self.assertIn("cross_split_group_leakage", audit["errors"])
            self.assertEqual(
                audit["cross_split_group_leakage"],
                [{"splits": ["train", "validation"], "groups": 1}],
            )

    def test_audit_rejects_cross_split_exact_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            duplicate = sample_dialogues(1)[0]
            for name in ("train", "validation", "test"):
                record = duplicate if name != "test" else sample_dialogues(2)[1]
                (root / f"{name}.jsonl").write_text(
                    json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
                )
            audit = audit_prepared_dialogues(root)
            self.assertFalse(audit["ready_for_training_review"])
            self.assertIn("cross_split_exact_duplicates", audit["errors"])

    def test_missing_split_is_not_treated_as_empty_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "train.jsonl").write_text(
                json.dumps(sample_dialogues(1)[0], ensure_ascii=False) + "\n", encoding="utf-8"
            )
            audit = audit_prepared_dialogues(root)
            self.assertFalse(audit["ready_for_training_review"])
            self.assertIn("missing_validation_file", audit["errors"])
            with self.assertRaises(ValueError):
                load_prepared_dialogue_splits(root)

    def test_dialogue_batch_stream_reopens_and_keeps_memory_bounded(self):
        samples = [([index, index + 1, index + 2], index + 3) for index in range(25)]
        factory_calls = []

        def sample_factory():
            factory_calls.append("opened")
            yield from samples

        batches = _ReiterableSampleBatches(
            sample_factory,
            batch_size=4,
            shuffle_buffer_size=7,
            seed=53,
        )
        first = list(batches)
        second = list(batches)
        replay = list(_ReiterableSampleBatches(
            sample_factory,
            batch_size=4,
            shuffle_buffer_size=7,
            seed=53,
        ))
        self.assertEqual(first, replay)
        self.assertNotEqual(first, second)
        self.assertEqual([len(batch) for batch in first], [4, 4, 4, 4, 4, 4, 1])
        self.assertEqual(sorted(sample[1] for batch in first for sample in batch),
                         sorted(sample[1] for sample in samples))
        self.assertEqual(sorted(sample[1] for batch in second for sample in batch),
                         sorted(sample[1] for sample in samples))
        self.assertLessEqual(max(map(len, first)), 4)
        self.assertLessEqual(max(map(len, second)), 4)
        self.assertEqual(len(factory_calls), 3)

    def test_dialogue_batch_stream_epoch_offset_reproduces_resume_order(self):
        samples = [([index, index + 1, index + 2], index + 3) for index in range(40)]

        def factory():
            yield from samples

        uninterrupted = _ReiterableSampleBatches(
            factory, batch_size=5, shuffle_buffer_size=11, seed=71,
        )
        epochs = [list(uninterrupted) for _ in range(4)]
        resumed = _ReiterableSampleBatches(
            factory, batch_size=5, shuffle_buffer_size=11,
            seed=71, epoch_offset=2,
        )
        self.assertEqual(list(resumed), epochs[2])
        self.assertEqual(list(resumed), epochs[3])
        expected_targets = sorted(sample[1] for sample in samples)
        for epoch in epochs:
            self.assertEqual(
                sorted(sample[1] for batch in epoch for sample in batch),
                expected_targets,
            )
        self.assertNotEqual(epochs[0], epochs[1])
        self.assertNotEqual(epochs[1], epochs[2])

    def test_dialogue_batch_stream_rejects_reused_one_shot_generator(self):
        samples = [([1, 2, 3], 4)]
        one_shot = iter(samples)
        with self.assertRaisesRegex(ValueError, "fresh iterable"):
            _ReiterableSampleBatches(lambda: one_shot, batch_size=2)

    def test_streaming_training_texts_match_legacy_tokenizer_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text(
                "".join(
                    json.dumps(item, ensure_ascii=False) + "\n"
                    for item in sample_dialogues(12)
                ),
                encoding="utf-8",
            )
            split_dir = root / "splits"
            prepare_dialogue_splits(source, split_dir, seed=47)
            prepared, _ = load_prepared_dialogue_splits(split_dir)
            expected = (
                _build_training_texts(prepared["train"]) + list(ROLE_PREFIX.values())
            )
            actual = list(_iter_training_texts(split_dir / "train.jsonl"))
            self.assertEqual(actual, expected)

    def test_prepared_sft_trains_only_assistant_targets_and_writes_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in sample_dialogues(12)),
                encoding="utf-8",
            )
            split_dir = root / "splits"
            prepare_dialogue_splits(source, split_dir, seed=9)
            checkpoint = root / "model.json"
            report_path = root / "run.json"
            report = train_prepared_dialogues(
                split_dir,
                checkpoint,
                report_path=report_path,
                seed=9,
                vocab_size=270,
                context_size=12,
                model_dimension=4,
                num_heads=2,
                num_layers=1,
                epochs=1,
                batch_size=4,
                learning_rate=0.001,
                quality_gate=False,
            )
            self.assertTrue(report["assistant_targets_only"])
            self.assertEqual(report["tokenizer_fit_split"], "train")
            self.assertTrue(report["model_config"]["streaming"])
            self.assertEqual(report["audit_record"]["document_fingerprints"], [])
            prepared_splits, _ = load_prepared_dialogue_splits(split_dir)
            expected_tokenizer = ByteBPETokenizer(
                _build_training_texts(prepared_splits["train"]) + list(ROLE_PREFIX.values()),
                vocab_size=270,
                min_frequency=2,
            )
            expected_tokenizer.add_special_tokens([EOS_TOKEN])
            restored_model, checkpoint_tokenizer = TransformerLanguageModel.load_checkpoint(checkpoint)
            self.assertEqual(checkpoint_tokenizer.to_dict(), expected_tokenizer.to_dict())
            self.assertEqual(restored_model.training_metadata["split_sha256"], report["split_sha256"])
            self.assertEqual(restored_model.training_metadata["tokenizer_fit_split"], "train")
            self.assertFalse(report["resume_data_fingerprint_verified"])
            self.assertGreater(report["training"]["train_target_tokens"], 0)
            self.assertGreater(report["training"]["test_target_tokens"], 0)
            self.assertTrue(checkpoint.is_file())
            self.assertTrue(report_path.is_file())
            self.assertIn("test_metrics", report["training"])
            stored = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(stored["checkpoint_kind"], "candidate")

    def test_sft_does_not_publish_candidate_after_split_changes_during_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text(
                "".join(
                    json.dumps(item, ensure_ascii=False) + "\n"
                    for item in sample_dialogues(12)
                ),
                encoding="utf-8",
            )
            split_dir = root / "splits"
            prepare_dialogue_splits(source, split_dir, seed=61)
            checkpoint = root / "model.json"
            test_file = split_dir / "test.jsonl"
            baseline_bytes = []

            def mutate_test_split(model, batches, **kwargs):
                baseline_bytes.append(checkpoint.read_bytes())
                with test_file.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(
                        json.dumps(sample_dialogues(13)[12], ensure_ascii=False) + "\n"
                    )
                return [1.0]

            with patch.object(
                TransformerLanguageModel,
                "train_streaming",
                autospec=True,
                side_effect=mutate_test_split,
            ):
                with self.assertRaisesRegex(RuntimeError, "split files changed"):
                    train_prepared_dialogues(
                        split_dir,
                        checkpoint,
                        report_path=root / "run.json",
                        seed=61,
                        vocab_size=270,
                        context_size=12,
                        model_dimension=4,
                        num_heads=2,
                        num_layers=1,
                        epochs=1,
                        batch_size=4,
                        learning_rate=0.001,
                        quality_gate=False,
                        audit_log_path=None,
                    )

            self.assertEqual(len(baseline_bytes), 1)
            self.assertEqual(checkpoint.read_bytes(), baseline_bytes[0])

    def test_training_refuses_invalid_model_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in sample_dialogues()),
                encoding="utf-8",
            )
            split_dir = root / "splits"
            prepare_dialogue_splits(source, split_dir)
            with self.assertRaisesRegex(ValueError, "divisible"):
                train_prepared_dialogues(
                    split_dir, root / "model.json",
                    model_dimension=5, num_heads=2,
                )


    def test_sft_resumes_checkpoint_and_appends_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in sample_dialogues(12)),
                encoding="utf-8",
            )
            split_dir = root / "splits"
            prepare_dialogue_splits(source, split_dir, seed=23)
            checkpoint = root / "model.json"
            audit_log = root / "audit.jsonl"
            common = dict(
                report_path=root / "run.json",
                seed=23,
                vocab_size=270,
                context_size=12,
                model_dimension=4,
                num_heads=2,
                num_layers=1,
                epochs=1,
                batch_size=4,
                learning_rate=0.001,
                quality_gate=False,
                audit_log_path=audit_log,
            )
            first = train_prepared_dialogues(split_dir, checkpoint, **common)
            self.assertTrue(checkpoint.is_file())
            first_model, _ = TransformerLanguageModel.load_checkpoint(checkpoint)
            self.assertEqual(first_model.training_metadata["epochs_completed"], 1)
            self.assertIn("adam_state", json.loads(checkpoint.read_text(encoding="utf-8"))["training_state"])
            second = train_prepared_dialogues(
                split_dir, checkpoint, resume_from=checkpoint, **common
            )
            self.assertTrue(second["resume_data_fingerprint_verified"])
            self.assertEqual(second["resume_from"], str(checkpoint))
            self.assertEqual(second["checkpoint_kind"], "candidate")
            rows = [json.loads(line) for line in audit_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertIn("document_fingerprints", rows[1])
            self.assertIn("split_sha256", rows[1]["metadata"])
            self.assertEqual(first["split_sha256"], second["split_sha256"])
            second_model, _ = TransformerLanguageModel.load_checkpoint(checkpoint)
            self.assertEqual(second_model.training_metadata["epochs_completed"], 2)
            with self.assertRaisesRegex(ValueError, "seed does not match"):
                train_prepared_dialogues(
                    split_dir, root / "wrong-seed.json",
                    resume_from=checkpoint,
                    **{**common, "seed": 24},
                )
            with self.assertRaisesRegex(ValueError, "batch_size does not match"):
                train_prepared_dialogues(
                    split_dir, root / "wrong-batch.json",
                    resume_from=checkpoint,
                    **{**common, "batch_size": 8},
                )
            with self.assertRaisesRegex(ValueError, "learning_rate does not match"):
                train_prepared_dialogues(
                    split_dir, root / "wrong-rate.json",
                    resume_from=checkpoint,
                    **{**common, "learning_rate": 0.002},
                )

            original_payload = json.loads(checkpoint.read_text(encoding="utf-8"))
            for missing_field, error_text in (
                ("epochs_completed", "epochs_completed metadata"),
                ("split_sha256", "complete Train / Validation / Test data fingerprints"),
                ("seed", "valid training seed metadata"),
            ):
                broken = json.loads(json.dumps(original_payload))
                broken["training_metadata"].pop(missing_field, None)
                unsigned = dict(broken)
                unsigned.pop("integrity", None)
                broken["integrity"]["digest"] = TransformerLanguageModel._checkpoint_digest(unsigned)
                broken_path = root / f"missing-{missing_field}.json"
                broken_path.write_text(
                    json.dumps(broken, ensure_ascii=False), encoding="utf-8"
                )
                with self.subTest(missing_field=missing_field):
                    with self.assertRaisesRegex(ValueError, error_text):
                        train_prepared_dialogues(
                            split_dir, root / f"resume-{missing_field}.json",
                            resume_from=broken_path, **common,
                        )

    def test_resumed_dialogue_sft_matches_uninterrupted_epoch_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text(
                "".join(
                    json.dumps(item, ensure_ascii=False) + "\n"
                    for item in sample_dialogues(12)
                ),
                encoding="utf-8",
            )
            split_dir = root / "splits"
            prepare_dialogue_splits(source, split_dir, seed=37)
            common = dict(
                report_path=root / "run.json",
                seed=37,
                vocab_size=270,
                context_size=12,
                model_dimension=4,
                num_heads=2,
                num_layers=1,
                batch_size=4,
                learning_rate=0.001,
                quality_gate=False,
                audit_log_path=None,
            )

            resumed_checkpoint = root / "resumed.json"
            train_prepared_dialogues(
                split_dir, resumed_checkpoint, epochs=1, **common
            )
            train_prepared_dialogues(
                split_dir, resumed_checkpoint,
                resume_from=resumed_checkpoint, epochs=1, **common
            )

            uninterrupted_checkpoint = root / "uninterrupted.json"
            train_prepared_dialogues(
                split_dir, uninterrupted_checkpoint, epochs=2, **common
            )

            resumed, _ = TransformerLanguageModel.load_checkpoint(resumed_checkpoint)
            uninterrupted, _ = TransformerLanguageModel.load_checkpoint(
                uninterrupted_checkpoint
            )
            self.assertEqual(
                resumed._trainable_parameter_groups(),
                uninterrupted._trainable_parameter_groups(),
            )
            self.assertEqual(resumed._adam_state, uninterrupted._adam_state)
            self.assertEqual(resumed._rng.getstate(), uninterrupted._rng.getstate())
            self.assertEqual(resumed.training_metadata["epochs_completed"], 2)
            self.assertEqual(uninterrupted.training_metadata["epochs_completed"], 2)


    def test_sft_resume_rejects_split_fingerprint_mismatch(self):
        import hashlib

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in sample_dialogues(12)),
                encoding="utf-8",
            )
            split_dir = root / "splits"
            prepare_dialogue_splits(source, split_dir, seed=31)
            checkpoint = root / "model.json"
            common = dict(
                report_path=root / "run.json",
                seed=31,
                vocab_size=270,
                context_size=12,
                model_dimension=4,
                num_heads=2,
                num_layers=1,
                epochs=1,
                batch_size=4,
                learning_rate=0.001,
                quality_gate=False,
                audit_log_path=None,
            )
            train_prepared_dialogues(split_dir, checkpoint, **common)

            # Change only the held-out test split so that the train-only tokenizer
            # remains identical; resuming must still reject a different dataset.
            test_file = split_dir / "test.jsonl"
            with test_file.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(sample_dialogues(13)[12], ensure_ascii=False) + "\n")
            manifest_path = split_dir / "dialogue_split_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            test_bytes = test_file.read_bytes()
            manifest["artifacts"]["test"] = {
                "sha256": hashlib.sha256(test_bytes).hexdigest(),
                "bytes": len(test_bytes),
                "records": sum(
                    1 for line in test_bytes.decode("utf-8").splitlines() if line.strip()
                ),
            }
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "data fingerprints"):
                train_prepared_dialogues(
                    split_dir, root / "resumed.json",
                    resume_from=checkpoint, **common,
                )

    def test_sft_resume_rejects_tokenizer_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in sample_dialogues(12)),
                encoding="utf-8",
            )
            split_dir = root / "splits"
            prepare_dialogue_splits(source, split_dir, seed=29)
            checkpoint = root / "model.json"
            train_prepared_dialogues(
                split_dir, checkpoint,
                vocab_size=270, context_size=12, model_dimension=4,
                num_heads=2, num_layers=1, epochs=1, batch_size=4,
                quality_gate=False, audit_log_path=None,
            )
            with self.assertRaisesRegex(ValueError, "tokenizer does not match"):
                train_prepared_dialogues(
                    split_dir, root / "other.json",
                    vocab_size=271, context_size=12, model_dimension=4,
                    num_heads=2, num_layers=1, epochs=1, batch_size=4,
                    quality_gate=False,
                    resume_from=checkpoint, audit_log_path=None,
                )


    def test_audit_rejects_duplicates_inside_one_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repeated = sample_dialogues(1)[0]
            (root / "train.jsonl").write_text(
                "".join(json.dumps(repeated, ensure_ascii=False) + "\n" for _ in range(2)),
                encoding="utf-8",
            )
            (root / "validation.jsonl").write_text(
                json.dumps(sample_dialogues(2)[0], ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (root / "test.jsonl").write_text(
                json.dumps(sample_dialogues(3)[0], ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            audit = audit_prepared_dialogues(root)
            self.assertFalse(audit["ready_for_training_review"])
            self.assertIn("within_split_exact_duplicates", audit["errors"])
            self.assertEqual(
                audit["within_split_exact_duplicates"],
                [{"split": "train", "duplicate_dialogues": 1}],
            )


if __name__ == "__main__":
    unittest.main()
