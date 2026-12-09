"""Tests for the review-gated Origin Architect training orchestrator."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.origin.architect_training import train_architect_from_reviewed_tasks


def make_tasks(count=12, review_status="reviewed"):
    records = []
    for index in range(count):
        records.append({
            "id": f"reviewed-task-{index}",
            "language": "python",
            "prompt": f"Implement a unique solve function for task number {index}. Return {index}.",
            "starter_code": "def solve():\n    pass\n",
            "reference_solution": f"def solve():\n    return {index}\n",
            "tests": (
                "class CandidateTests(unittest.TestCase):\n"
                "    def test_value(self):\n"
                f"        self.assertEqual(candidate.solve(), {index})\n"
            ),
            "category": ["fundamentals", "algorithms", "data_structures"][index % 3],
            "difficulty": ["easy", "medium", "hard"][index % 3],
            "task_type": "implementation",
            "provenance": {
                "source": "project_internal",
                "license": "project_internal",
                "authoring_method": "human_authored",
                "review_status": review_status,
            },
        })
    return records


def write_tasks(path, records):
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


class ArchitectTrainingPipelineTests(unittest.TestCase):
    def test_training_is_blocked_for_unreviewed_source_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            write_tasks(source, make_tasks(review_status="draft"))
            with self.assertRaisesRegex(ValueError, "source review/provenance audit"):
                train_architect_from_reviewed_tasks(
                    source, root / "work", root / "model.pt",
                    report_path=root / "report.json",
                )
            self.assertFalse((root / "model.pt").exists())

    def test_training_is_blocked_when_provenance_is_unspecified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = make_tasks()
            records[0]["provenance"]["license"] = "unspecified"
            source = root / "source.jsonl"
            write_tasks(source, records)
            with self.assertRaisesRegex(ValueError, "license_unspecified"):
                train_architect_from_reviewed_tasks(
                    source, root / "work", root / "model.pt",
                )

    def test_end_to_end_pipeline_prepares_trains_and_benchmarks_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            checkpoint = root / "checkpoints" / "architect.pt"
            report_path = root / "reports" / "pipeline.json"
            write_tasks(source, make_tasks())

            def fake_train(train_samples, validation_samples, test_samples,
                           tokenizer, checkpoint_path, **kwargs):
                train_count = sum(1 for _ in train_samples)
                validation_count = sum(1 for _ in validation_samples)
                test_count = sum(1 for _ in test_samples)
                self.assertGreater(train_count, 0)
                self.assertGreater(validation_count, 0)
                self.assertGreater(test_count, 0)
                checkpoint_path = Path(checkpoint_path)
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                checkpoint_path.write_bytes(b"fake-origin-architect-checkpoint")
                return {
                    "device": "cpu",
                    "accepted": True,
                    "model_config": {"context_size": kwargs["context_size"]},
                    "sample_counts": {
                        "train": train_count,
                        "validation": validation_count,
                        "test": test_count,
                    },
                    "test": {"loss": 1.0, "accuracy": 0.5},
                }

            benchmark_result = {
                "format": "origin-architect-benchmark",
                "version": 1,
                "evaluation_split": "validation",
                "summary": {"tasks": 1, "passed": 0, "failed": 1, "pass_rate": 0.0, "complete": True},
                "task_set_sha256": "validation-manifest",
                "checkpoint": {"sha256": "checkpoint-hash"},
                "results": [],
            }
            with patch("src.origin.torch_backend.train_torch_sft", side_effect=fake_train) as train_mock:
                with patch(
                    "src.origin.architect_benchmark.run_architect_torch_checkpoint_benchmark",
                    return_value=benchmark_result,
                ) as benchmark_mock:
                    result = train_architect_from_reviewed_tasks(
                        source,
                        root / "work",
                        checkpoint,
                        report_path=report_path,
                        vocab_size=257,
                        context_size=64,
                        model_dimension=16,
                        num_heads=2,
                        num_layers=1,
                        epochs=1,
                        batch_size=4,
                        benchmark_max_new_tokens=32,
                    )

            self.assertTrue(train_mock.called)
            self.assertIsNone(train_mock.call_args.kwargs["resume_from"])
            self.assertTrue(benchmark_mock.called)
            self.assertEqual(benchmark_mock.call_args.kwargs["evaluation_split"], "validation")
            self.assertTrue(checkpoint.is_file())
            self.assertTrue(report_path.is_file())
            self.assertEqual(result["checkpoint"]["specialist"], "origin-architect")
            self.assertEqual(len(result["checkpoint"]["sha256"]), 64)
            self.assertTrue(result["splits"]["audit"]["ready_for_training_review"])
            self.assertEqual(result["limitations"][2].split(".")[0], "The PyTorch trainer computes teacher-forced test loss once after training")
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["format"], "origin-architect-training-pipeline")
            self.assertEqual(saved["training_configuration"]["context_size"], 64)
            self.assertIsNone(saved["training_configuration"]["resume_from"])

    @unittest.skipUnless(__import__("importlib").util.find_spec("torch"), "PyTorch is optional")
    def test_real_torch_training_writes_loadable_architect_checkpoint(self):
        from src.origin.torch_backend import load_torch_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            checkpoint = root / "architect.pt"
            write_tasks(source, make_tasks(count=6))
            benchmark_result = {
                "format": "origin-architect-benchmark",
                "version": 1,
                "evaluation_split": "validation",
                "summary": {"tasks": 1, "passed": 0, "failed": 1, "pass_rate": 0.0, "complete": True},
                "task_set_sha256": "validation-manifest",
                "checkpoint": {"sha256": "checkpoint-hash"},
                "results": [],
            }
            with patch(
                "src.origin.architect_benchmark.run_architect_torch_checkpoint_benchmark",
                return_value=benchmark_result,
            ):
                result = train_architect_from_reviewed_tasks(
                    source,
                    root / "work",
                    checkpoint,
                    report_path=root / "report.json",
                    vocab_size=257,
                    context_size=16,
                    model_dimension=8,
                    num_heads=2,
                    num_layers=1,
                    epochs=1,
                    batch_size=32,
                    device="cpu",
                    shuffle_buffer_size=32,
                    benchmark_max_new_tokens=8,
                )
            self.assertTrue(checkpoint.is_file())
            model, tokenizer = load_torch_checkpoint(checkpoint, device="cpu")
            self.assertEqual(model.context_size, 16)
            self.assertGreater(tokenizer.vocabulary_size, 257)
            self.assertEqual(result["checkpoint"]["sha256"], result["checkpoint"]["sha256"])

    def test_invalid_source_path_fails_before_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                train_architect_from_reviewed_tasks(
                    root / "missing.jsonl", root / "work", root / "model.pt",
                )


if __name__ == "__main__":
    unittest.main()
