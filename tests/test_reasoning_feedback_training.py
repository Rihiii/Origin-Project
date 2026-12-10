"""Quality-gated training for reviewed reasoning feedback datasets."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.origin.reasoning_feedback_training import train_reviewed_reasoning_feedback
from src.origin.byte_bpe_tokenizer import ByteBPETokenizer, EOS_TOKEN


def make_records(count=12):
    return [
        {
            "id": f"fb-{index}",
            "prompt": f"Explain reasoning task number {index}.",
            "category": "logic",
            "difficulty": "medium",
            "expected_answer": f"Verified reference answer {index}.",
            "source_task_id": f"task-{index}",
            "source_task_set_sha256": "b" * 64,
            "reviewed_by": "human-reviewer",
            "review_evidence": "Checked against an independently verified solution.",
            "model_answer": "This untrusted model answer must not be used.",
        }
        for index in range(count)
    ]


class ReasoningFeedbackTrainingTests(unittest.TestCase):
    def test_publishes_only_accepted_candidate(self):
        def fake_train(*args, **kwargs):
            Path(args[4]).write_bytes(b"candidate-checkpoint")
            return {"accepted": True, "baseline_validation": {"loss": 3.0},
                    "final_validation": {"loss": 2.0}, "test": {"loss": 2.5}}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "origin.pt"
            with patch("src.origin.torch_backend.train_torch_sft", side_effect=fake_train):
                report = train_reviewed_reasoning_feedback(
                    make_records(), root / "work", output,
                    report_path=root / "report.json", vocab_size=300,
                    context_size=16, model_dimension=16, num_heads=2, num_layers=1,
                )
            self.assertTrue(output.is_file())
            self.assertTrue(report["checkpoint"]["published"])
            self.assertEqual(report["training_backend"], "pytorch")
            self.assertTrue((root / "report.json").is_file())

    def test_discards_rejected_candidate_and_preserves_resume_source(self):
        def fake_train(*args, **kwargs):
            Path(args[4]).write_bytes(b"rejected-candidate")
            return {"accepted": False, "baseline_validation": {"loss": 1.0},
                    "final_validation": {"loss": 1.2}, "test": {"loss": 1.3}}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            resume = root / "baseline.pt"
            resume.write_bytes(b"baseline-checkpoint")
            output = root / "candidate.pt"
            tokenizer = ByteBPETokenizer(["baseline tokenizer"], vocab_size=257)
            tokenizer.add_special_tokens([EOS_TOKEN])
            with patch("src.origin.torch_backend.load_torch_checkpoint", return_value=(None, tokenizer)):
                with patch("src.origin.torch_backend.train_torch_sft", side_effect=fake_train):
                    report = train_reviewed_reasoning_feedback(
                        make_records(), root / "work", output, resume_from=resume,
                        vocab_size=300, context_size=16, model_dimension=16,
                        num_heads=2, num_layers=1,
                    )
            self.assertFalse(output.exists())
            self.assertEqual(resume.read_bytes(), b"baseline-checkpoint")
            self.assertFalse(report["checkpoint"]["published"])

    def test_refuses_to_overwrite_existing_output_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "existing.pt"
            output.write_bytes(b"keep-me")
            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                train_reviewed_reasoning_feedback(
                    make_records(), root / "work", output,
                )
            self.assertEqual(output.read_bytes(), b"keep-me")

    def test_rejects_validation_test_prompt_leakage_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("src.origin.torch_backend.train_torch_sft") as trainer:
                with self.assertRaisesRegex(ValueError, "held-out prompt leakage"):
                    train_reviewed_reasoning_feedback(
                        make_records(), root / "work", root / "candidate.pt",
                        protected_prompts=["Explain reasoning task number 2."],
                    )
                trainer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
