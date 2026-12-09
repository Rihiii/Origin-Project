"""Tests for optional ORIGIN PyTorch backend."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.dialogue_data import EOS_TOKEN, create_dialogue_samples
from src.origin.torch_backend import train_torch_sft, load_torch_checkpoint


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch dependency is not installed")
class TorchBackendTests(unittest.TestCase):
    def setUp(self):
        self.dialogues = [
            {"messages": [
                {"role": "user", "content": "こんにちは"},
                {"role": "assistant", "content": "こんにちは！"},
            ]},
            {"messages": [
                {"role": "user", "content": "元気ですか"},
                {"role": "assistant", "content": "元気です。"},
            ]},
            {"messages": [
                {"role": "user", "content": "ありがとう"},
                {"role": "assistant", "content": "どういたしまして。"},
            ]},
        ]
        self.tokenizer = ByteBPETokenizer(
            ["### ユーザー:\nこんにちは", "### ORIGIN:\nこんにちは！"],
            vocab_size=270,
        )
        self.tokenizer.add_special_tokens([EOS_TOKEN])
        self.samples = create_dialogue_samples(self.tokenizer, self.dialogues, 8)

    def test_cpu_training_saves_loadable_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "origin.pt"
            result = train_torch_sft(
                self.samples, self.samples, self.samples, self.tokenizer, checkpoint,
                context_size=8, model_dimension=8, num_heads=2, num_layers=1,
                epochs=1, batch_size=4, learning_rate=0.001, device="cpu",
            )
            self.assertTrue(checkpoint.is_file())
            self.assertEqual(result["backend"], "pytorch")
            self.assertEqual(result["precision"], "fp32")
            model, tokenizer = load_torch_checkpoint(checkpoint)
            self.assertEqual(tokenizer.to_dict(), self.tokenizer.to_dict())
            self.assertEqual(model.vocabulary_size, self.tokenizer.vocabulary_size)
            from src.origin.torch_backend import generate_torch_text
            generated = generate_torch_text(model, tokenizer, "### ユーザー:\nこんにちは\n### ORIGIN:\n", max_new_tokens=4, temperature=0)
            self.assertTrue(generated.startswith("### ユーザー:\nこんにちは\n### ORIGIN:\n"))
            resumed = train_torch_sft(
                self.samples, self.samples, self.samples, self.tokenizer, checkpoint,
                context_size=8, model_dimension=8, num_heads=2, num_layers=1,
                epochs=1, batch_size=4, learning_rate=0.001, device="cpu",
                resume_from=checkpoint,
            )
            self.assertEqual(resumed["resume_from"], str(checkpoint))

    def test_quality_gate_keeps_baseline_when_no_improvement(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "baseline.pt"
            result = train_torch_sft(
                self.samples, self.samples, self.samples, self.tokenizer, checkpoint,
                context_size=8, model_dimension=8, num_heads=2, num_layers=1,
                epochs=1, batch_size=4, learning_rate=1e-30, weight_decay=0.0,
                device="cpu", quality_gate=True,
            )
            self.assertFalse(result["accepted"])
            self.assertAlmostEqual(
                result["baseline_validation"]["loss"],
                result["final_validation"]["loss"], places=7,
            )

    def test_gradient_accumulation_runs_on_cpu(self):
        with tempfile.TemporaryDirectory() as directory:
            result = train_torch_sft(
                self.samples, self.samples, self.samples, self.tokenizer,
                Path(directory) / "accumulated.pt",
                context_size=8, model_dimension=8, num_heads=2, num_layers=1,
                epochs=1, batch_size=2, gradient_accumulation_steps=2,
                precision="auto", device="cpu",
            )
            self.assertEqual(result["gradient_accumulation_steps"], 2)
            self.assertEqual(result["effective_batch_size"], 4)
            self.assertEqual(result["precision"], "fp32")

    def test_rejects_invalid_precision_and_accumulation(self):
        with tempfile.TemporaryDirectory() as directory:
            kwargs = dict(
                train_samples=self.samples, validation_samples=self.samples,
                test_samples=self.samples, tokenizer=self.tokenizer,
                checkpoint_path=Path(directory) / "bad.pt", context_size=8,
                model_dimension=8, num_heads=2, num_layers=1, epochs=1,
                device="cpu",
            )
            with self.assertRaises(ValueError):
                train_torch_sft(**kwargs, precision="fp8")
            with self.assertRaises(ValueError):
                train_torch_sft(**kwargs, gradient_accumulation_steps=0)
            with self.assertRaises(ValueError):
                train_torch_sft(**kwargs, precision="fp16")

    def test_gradient_accumulation_matches_full_batch_with_partial_tail(self):
        import torch

        samples = [
            ([1, 2, 3, 4, 5, 6, 7, 8], 9),
            ([2, 3, 4, 5, 6, 7, 8, 9], 10),
            ([3, 4, 5, 6, 7, 8, 9, 10], 11),
            ([4, 5, 6, 7, 8, 9, 10, 11], 12),
            ([5, 6, 7, 8, 9, 10, 11, 12], 13),
        ]
        with tempfile.TemporaryDirectory() as directory:
            accumulated_path = Path(directory) / "accumulated.pt"
            full_batch_path = Path(directory) / "full-batch.pt"
            common = dict(
                train_samples=samples,
                validation_samples=samples,
                test_samples=samples,
                tokenizer=self.tokenizer,
                context_size=8,
                model_dimension=8,
                num_heads=2,
                num_layers=1,
                epochs=1,
                learning_rate=0.001,
                weight_decay=0.0,
                gradient_clip=100.0,
                seed=123,
                device="cpu",
                quality_gate=False,
            )
            train_torch_sft(
                **common, checkpoint_path=accumulated_path,
                batch_size=2, gradient_accumulation_steps=2,
            )
            train_torch_sft(
                **common, checkpoint_path=full_batch_path,
                batch_size=4, gradient_accumulation_steps=1,
            )
            accumulated = torch.load(accumulated_path, map_location="cpu", weights_only=False)
            full_batch = torch.load(full_batch_path, map_location="cpu", weights_only=False)
            for name, expected in full_batch["model_state"].items():
                self.assertTrue(
                    torch.allclose(accumulated["model_state"][name], expected, atol=1e-6, rtol=1e-5),
                    msg=f"gradient accumulation mismatch in {name}",
                )

    def test_rejects_wrong_sample_context_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                train_torch_sft(
                    [([1, 2], 3)], self.samples, self.samples, self.tokenizer,
                    Path(directory) / "bad.pt", context_size=8,
                    model_dimension=8, num_heads=2, num_layers=1, epochs=1,
                )


if __name__ == "__main__":
    unittest.main()
