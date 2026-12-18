"""Tests for optional ORIGIN PyTorch backend."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.dialogue_data import EOS_TOKEN, create_dialogue_samples
from src.origin.torch_backend import (train_torch_sft, load_torch_checkpoint,
    generate_torch_text, iter_generate_torch_text, benchmark_torch_kv_cache,
    _make_samples_mmap_dataset, _make_buffered_shuffle_sampler)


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

    def test_memory_mapped_sample_dataset_preserves_samples_and_validates(self):
        import torch
        samples = [
            ([1, 2, 3, 4], 5),
            ([6, 7, 8, 9], 10),
            ([11, 12, 13, 14], 15),
        ]
        dataset = _make_samples_mmap_dataset(
            samples, context_size=4, vocabulary_size=20, torch=torch, chunk_size=2,
        )
        self.assertEqual(len(dataset), 3)
        self.assertEqual(dataset[0][0].tolist(), [1, 2, 3, 4])
        self.assertEqual(int(dataset[0][1]), 5)
        self.assertEqual(dataset[2][0].tolist(), [11, 12, 13, 14])
        with self.assertRaises(ValueError):
            _make_samples_mmap_dataset(
                [([1, 2], 3)], context_size=4, vocabulary_size=20, torch=torch,
            )
        streamed = _make_samples_mmap_dataset(
            (sample for sample in samples), context_size=4, vocabulary_size=20,
            torch=torch, chunk_size=2,
        )
        self.assertEqual(len(streamed), 3)
        self.assertEqual(streamed[1][0].tolist(), [6, 7, 8, 9])

    def test_packed_sft_emphasizes_bold_label_continuations(self):
        import tempfile
        import torch
        from examples.train_origin_torch_sft_packed import build_packed_samples
        from src.origin.dialogue_data import save_dialogue_dataset

        assistant_text = "1. **扇風機**: 静かに使えます。"
        tokenizer = ByteBPETokenizer([assistant_text], vocab_size=280)
        tokenizer.add_special_tokens([EOS_TOKEN])
        dialogues = [{
            "messages": [
                {"role": "user", "content": "おすすめは？"},
                {"role": "assistant", "content": assistant_text},
            ]
        }]
        with tempfile.TemporaryDirectory() as directory:
            dataset_path = Path(directory) / "train.jsonl"
            save_dialogue_dataset(dataset_path, dialogues)
            _x, _y, mask, weights, stats = build_packed_samples(
                dataset_path, tokenizer, context_size=32, target_block=8,
                response_start_tokens=0, response_start_weight=1.5,
                bold_continuation_weight=4.0,
            )

        self.assertGreater(stats["bold_continuation_weighted_tokens"], 0)
        self.assertTrue(torch.any(weights[mask] == 4.0))
        self.assertTrue(torch.all(weights[~mask] == 0.0))

    def test_buffered_shuffle_sampler_is_complete_and_reproducible(self):
        import torch
        dataset = list(range(1000))
        first = list(_make_buffered_shuffle_sampler(dataset, torch, buffer_size=37, seed=123))
        second = list(_make_buffered_shuffle_sampler(dataset, torch, buffer_size=37, seed=123))
        self.assertEqual(first, second)
        self.assertEqual(sorted(first), dataset)
        self.assertNotEqual(first, dataset)
        with self.assertRaises(ValueError):
            _make_buffered_shuffle_sampler(dataset, torch, buffer_size=0)

    def test_cpu_training_saves_loadable_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "origin.pt"
            latest_checkpoint = Path(directory) / "origin-latest.pt"
            result = train_torch_sft(
                self.samples, self.samples, self.samples, self.tokenizer, checkpoint,
                context_size=8, model_dimension=8, num_heads=2, num_layers=1,
                epochs=1, batch_size=4, learning_rate=0.001, device="cpu",
                latest_checkpoint_path=latest_checkpoint,
            )
            self.assertTrue(checkpoint.is_file())
            self.assertTrue(latest_checkpoint.is_file())
            self.assertEqual(result["backend"], "pytorch")
            self.assertEqual(result["precision"], "fp32")
            model, tokenizer = load_torch_checkpoint(checkpoint)
            self.assertEqual(tokenizer.to_dict(), self.tokenizer.to_dict())
            self.assertEqual(model.vocabulary_size, self.tokenizer.vocabulary_size)
            from src.origin.torch_backend import generate_torch_text
            generated = generate_torch_text(model, tokenizer, "### ユーザー:\nこんにちは\n### ORIGIN:\n", max_new_tokens=4, temperature=0)
            self.assertTrue(generated.startswith("### ユーザー:\nこんにちは\n### ORIGIN:\n"))
            prompt = "### ユーザー:\nこんにちは\n### ORIGIN:\n"
            incremental = "".join(iter_generate_torch_text(
                model, tokenizer, prompt, max_new_tokens=4, temperature=0
            ))
            self.assertEqual(incremental, generated[len(prompt):])
            self.assertEqual(
                generate_torch_text(model, tokenizer, prompt, max_new_tokens=4, temperature=0),
                prompt + incremental,
            )
            resumed = train_torch_sft(
                self.samples, self.samples, self.samples, self.tokenizer, checkpoint,
                context_size=8, model_dimension=8, num_heads=2, num_layers=1,
                epochs=1, batch_size=4, learning_rate=0.001, device="cpu",
                resume_from=checkpoint,
            )
            self.assertEqual(resumed["resume_from"], str(checkpoint))

    def test_generation_limits_runaway_asterisks_but_allows_bold_marker(self):
        import torch

        tokenizer = ByteBPETokenizer(["*"], vocab_size=257)
        tokenizer.add_special_tokens([EOS_TOKEN])
        star_id = ord("*") + 1
        eos_id = tokenizer.eos_token_id

        class StarLoopModel(torch.nn.Module):
            vocabulary_size = tokenizer.vocabulary_size
            context_size = 4

            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))

            def forward(self, token_ids):
                logits = torch.full(
                    (token_ids.shape[0], self.vocabulary_size),
                    -100.0,
                    device=token_ids.device,
                )
                logits[:, star_id] = 10.0
                logits[:, eos_id] = 9.0
                return logits

        output = "".join(iter_generate_torch_text(
            StarLoopModel(), tokenizer, "x",
            max_new_tokens=12, temperature=0, top_k=None,
        ))
        self.assertEqual(output, "***")

    def test_fallback_decoder_emits_only_new_suffix(self):
        import torch

        class PlainTokenizer:
            vocabulary_size = 3
            eos_token_id = 2

            def encode(self, text):
                return [0]

            def decode(self, token_ids):
                return "".join("x" for token_id in token_ids if token_id == 1)

        class TinyModel(torch.nn.Module):
            vocabulary_size = 3
            context_size = 2

            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))

            def forward(self, token_ids):
                logits = torch.zeros((1, 3), device=token_ids.device)
                logits[0, 1] = 10.0
                return logits

        pieces = list(iter_generate_torch_text(
            TinyModel(), PlainTokenizer(), "prompt",
            max_new_tokens=3, temperature=0, top_k=None,
        ))
        self.assertEqual(pieces, ["x", "x", "x"])
        self.assertEqual("".join(pieces), "xxx")


    def test_torch_generation_benchmark_reports_latency_and_throughput(self):
        import torch
        from src.origin.torch_backend import benchmark_torch_generation

        class PlainTokenizer:
            vocabulary_size = 3
            eos_token_id = 2

            def encode(self, text):
                return [0]

            def decode(self, token_ids):
                return "".join("x" for token_id in token_ids if token_id == 1)

        class TinyModel(torch.nn.Module):
            vocabulary_size = 3
            context_size = 2

            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))

            def forward(self, token_ids):
                logits = torch.zeros((1, 3), device=token_ids.device)
                logits[0, 1] = 10.0
                return logits

        report = benchmark_torch_generation(
            TinyModel(), PlainTokenizer(), "prompt",
            max_new_tokens=2, temperature=0, top_k=None,
            warmup=0, repeats=2,
        )
        self.assertEqual(report["format"], "origin-torch-generation-benchmark")
        self.assertEqual(report["measured_runs"], 2)
        self.assertEqual(report["generated_characters_per_run"], [2, 2])
        self.assertGreater(report["characters_per_second"], 0)
        self.assertGreaterEqual(report["mean_seconds"], 0)
        self.assertIsNotNone(report["mean_time_to_first_chunk_seconds"])

    def test_torch_generation_benchmark_validates_repeat_counts(self):
        import torch
        from src.origin.torch_backend import benchmark_torch_generation

        class PlainTokenizer:
            vocabulary_size = 2
            eos_token_id = 1

            def encode(self, text):
                return [0]

            def decode(self, token_ids):
                return ""

        class TinyModel(torch.nn.Module):
            vocabulary_size = 2
            context_size = 1

            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))

            def forward(self, token_ids):
                return torch.zeros((1, 2), device=token_ids.device)

        with self.assertRaises(ValueError):
            benchmark_torch_generation(
                TinyModel(), PlainTokenizer(), "x", warmup=-1
            )


    def test_utf8_transition_mask_is_cached_per_pending_state(self):
        import torch
        from unittest.mock import patch
        import codecs
        from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
        from src.origin.torch_backend import iter_generate_torch_text

        tokenizer = ByteBPETokenizer(["あ"], vocab_size=270)

        class TinyModel(torch.nn.Module):
            vocabulary_size = tokenizer.vocabulary_size
            context_size = 2
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))
            def forward(self, token_ids):
                return torch.zeros((1, self.vocabulary_size), device=token_ids.device)

        with patch("codecs.getincrementaldecoder", wraps=codecs.getincrementaldecoder) as factory:
            list(iter_generate_torch_text(
                TinyModel(), tokenizer, "x", max_new_tokens=4,
                temperature=0, top_k=None,
            ))
            self.assertLessEqual(factory.call_count, 2 * tokenizer.vocabulary_size + 1)


    def test_cached_transformer_matches_full_forward_and_reuses_kv(self):
        import torch
        from src.origin.torch_backend import _build_cached_model_class

        torch.manual_seed(17)
        model_class = _build_cached_model_class()
        model = model_class(
            vocabulary_size=31, context_size=8,
            model_dimension=16, num_heads=4, num_layers=2,
        ).eval()
        tokens = torch.tensor([[1, 4, 7, 9, 3]], dtype=torch.long)
        with torch.inference_mode():
            full_logits = model.forward_with_cache(tokens)[0]
            cache = None
            step_logits = []
            for index in range(tokens.shape[1]):
                logits, cache = model.forward_with_cache(
                    tokens[:, index:index + 1], cache
                )
                step_logits.append(logits)
            incremental_logits = torch.cat(step_logits, dim=1)
        self.assertEqual(len(cache), 2)
        self.assertEqual(cache[0][0].shape[2], tokens.shape[1])
        self.assertTrue(torch.allclose(full_logits, incremental_logits, atol=1e-6, rtol=1e-5))
        with self.assertRaises(ValueError):
            model.forward_with_cache(torch.ones((1, 4), dtype=torch.long), cache)


    def test_kv_cache_and_full_recompute_match_and_benchmark_same_weights(self):
        from src.origin.torch_backend import _build_cached_model_class
        import torch
        torch.manual_seed(23)
        model = _build_cached_model_class()(
            vocabulary_size=self.tokenizer.vocabulary_size, context_size=12,
            model_dimension=16, num_heads=4, num_layers=2,
        ).eval()
        prompt = "### ORIGIN:\\n"
        cached = "".join(iter_generate_torch_text(
            model, self.tokenizer, prompt, max_new_tokens=5, temperature=0,
            top_k=None, seed=9, use_kv_cache=True))
        recomputed = "".join(iter_generate_torch_text(
            model, self.tokenizer, prompt, max_new_tokens=5, temperature=0,
            top_k=None, seed=9, use_kv_cache=False))
        self.assertEqual(cached, recomputed)
        report = benchmark_torch_kv_cache(
            model, self.tokenizer, prompt, max_new_tokens=5, temperature=0,
            top_k=None, warmup=0, repeats=1, seed=9)
        self.assertTrue(report["same_model_weights"])
        self.assertTrue(report["outputs_match"])
        self.assertTrue(report["kv_cache"]["kv_cache_enabled"])
        self.assertFalse(report["full_context_recompute"]["kv_cache_enabled"])
        self.assertIsNotNone(report["speedup_ratio"])

    def test_packed_generation_matches_training_positions_and_rebases(self):
        import torch

        class PlainTokenizer:
            vocabulary_size = 3
            eos_token_id = 2

            def encode(self, text):
                return [0, 0, 0]

            def decode(self, token_ids):
                return "".join("x" for token_id in token_ids if token_id == 1)

        class TraceModel(torch.nn.Module):
            vocabulary_size = 3
            context_size = 12
            generation_context_tokens = 8
            generation_target_block = 4

            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))
                self.input_lengths = []

            def forward_with_cache(self, token_ids, past_key_values=None):
                self.input_lengths.append(int(token_ids.shape[1]))
                logits = torch.zeros(
                    (token_ids.shape[0], token_ids.shape[1], self.vocabulary_size),
                    device=token_ids.device,
                )
                logits[:, :, 1] = 10.0
                return logits, (torch.tensor([1], device=token_ids.device),)

            def forward(self, token_ids):
                return self.forward_with_cache(token_ids)[0][:, -1, :]

        tokenizer = PlainTokenizer()
        cached_model = TraceModel()
        cached_output = "".join(iter_generate_torch_text(
            cached_model, tokenizer, "prompt", max_new_tokens=6,
            temperature=0, top_k=None, use_kv_cache=True,
        ))
        self.assertEqual(cached_output, "xxxxxx")
        self.assertEqual(cached_model.input_lengths, [8, 1, 1, 1, 8, 1])

        recompute_model = TraceModel()
        recomputed_output = "".join(iter_generate_torch_text(
            recompute_model, tokenizer, "prompt", max_new_tokens=6,
            temperature=0, top_k=None, use_kv_cache=False,
        ))
        self.assertEqual(recomputed_output, "xxxxxx")
        self.assertEqual(recompute_model.input_lengths, [8, 9, 10, 11, 8, 9])

    def test_legacy_packed_checkpoint_infers_64_token_target_block(self):
        import torch
        from src.origin.torch_backend import _build_cached_model_class

        model_config = {
            "vocabulary_size": self.tokenizer.vocabulary_size,
            "context_size": 384,
            "model_dimension": 8,
            "num_heads": 2,
            "num_layers": 1,
            "feed_forward_dimension": 32,
            "dropout": 0.0,
            "architecture": "cached-v1",
        }
        model = _build_cached_model_class()(
            **{key: value for key, value in model_config.items() if key != "architecture"}
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "legacy-packed.pt"
            torch.save({
                "format": "origin-torch-sft-checkpoint",
                "version": 1,
                "training_stage": "assistant_only_sft_packed",
                "model_config": model_config,
                "tokenizer": self.tokenizer.to_dict(),
                "model_state": model.state_dict(),
            }, checkpoint)
            loaded_model, _ = load_torch_checkpoint(checkpoint)
        self.assertEqual(loaded_model.generation_context_tokens, 320)
        self.assertEqual(loaded_model.generation_target_block, 64)

    def test_explicit_kv_cache_requires_supported_model(self):
        import torch
        class TinyTokenizer:
            vocabulary_size = 2
            eos_token_id = 1
            def encode(self, text): return [0]
            def decode(self, token_ids): return ""
        class TinyModel(torch.nn.Module):
            vocabulary_size = 2
            context_size = 2
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))
            def forward(self, token_ids):
                return torch.zeros((1, 2), device=token_ids.device)
        with self.assertRaises(ValueError):
            list(iter_generate_torch_text(TinyModel(), TinyTokenizer(), "x",
                                          max_new_tokens=1, use_kv_cache=True))

    def test_cached_transformer_rejects_invalid_cache_depth(self):
        import torch
        from src.origin.torch_backend import _build_cached_model_class

        model = _build_cached_model_class()(
            vocabulary_size=8, context_size=4,
            model_dimension=8, num_heads=2, num_layers=2,
        )
        with self.assertRaises(ValueError):
            model.forward_with_cache(torch.tensor([[1]]), [(None, None)])


    def test_cached_training_checkpoint_loads_and_generates_incrementally(self):
        import torch
        from src.origin.torch_backend import load_torch_checkpoint

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "cached.pt"
            result = train_torch_sft(
                self.samples, self.samples, self.samples, self.tokenizer, checkpoint,
                context_size=8, model_dimension=8, num_heads=2, num_layers=1,
                epochs=1, batch_size=4, learning_rate=0.001, device="cpu",
                quality_gate=False,
            )
            self.assertEqual(result["model_architecture"], "cached-v1")
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertEqual(payload["model_config"]["architecture"], "cached-v1")
            model, tokenizer = load_torch_checkpoint(checkpoint)
            self.assertTrue(callable(getattr(model, "forward_with_cache", None)))
            prompt = "### ユーザー:\\nこんにちは\\n### ORIGIN:\\n"
            generated = generate_torch_text(
                model, tokenizer, prompt, max_new_tokens=5, temperature=0,
            )
            self.assertTrue(generated.startswith(prompt))

    def test_encoder_checkpoint_architecture_remains_selectable(self):
        import torch
        from src.origin.torch_backend import load_torch_checkpoint

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "encoder.pt"
            train_torch_sft(
                self.samples, self.samples, self.samples, self.tokenizer, checkpoint,
                context_size=8, model_dimension=8, num_heads=2, num_layers=1,
                epochs=1, batch_size=4, device="cpu", use_kv_cache=False,
                quality_gate=False,
            )
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertEqual(payload["model_config"]["architecture"], "encoder-v1")
            model, _ = load_torch_checkpoint(checkpoint)
            self.assertFalse(callable(getattr(model, "forward_with_cache", None)))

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

    def test_partial_tail_gradient_accumulation_processes_every_sample(self):
        import math

        samples = [
            ([1, 2, 3, 4, 5, 6, 7, 8], 9),
            ([2, 3, 4, 5, 6, 7, 8, 9], 10),
            ([3, 4, 5, 6, 7, 8, 9, 10], 11),
            ([4, 5, 6, 7, 8, 9, 10, 11], 12),
            ([5, 6, 7, 8, 9, 10, 11, 12], 13),
        ]
        with tempfile.TemporaryDirectory() as directory:
            result = train_torch_sft(
                samples, samples, samples, self.tokenizer,
                Path(directory) / "partial-tail.pt",
                context_size=8, model_dimension=8, num_heads=2, num_layers=1,
                epochs=1, batch_size=2, gradient_accumulation_steps=2,
                learning_rate=0.001, seed=123, device="cpu",
                quality_gate=False,
            )
            self.assertEqual(result["sample_counts"]["train"], 5)
            self.assertEqual(result["final_validation"]["samples"], 5)
            self.assertEqual(result["test"]["samples"], 5)
            self.assertTrue(math.isfinite(result["final_validation"]["loss"]))
            self.assertTrue(math.isfinite(result["test"]["loss"]))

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
