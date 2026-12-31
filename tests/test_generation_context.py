"""Regression tests for packed-generation context alignment (2026-12-31).

Production generation for packed checkpoints uses a 320-token context
window inside a 384-token model context. Prompt building must fit whole
exchanges to that budget, main must generate at the packed positions, and
the conversation benchmark must default to production-equivalent settings.
"""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from src.origin.conversation_benchmark import EVALUATION_PROFILES, benchmark_conversations
from src.origin.torch_backend import generation_context_tokens
from src.origin.torch_conversation import TorchConversationSession


class CharTokenizer:
    vocabulary_size = 512

    def encode(self, text):
        return [ord(character) % 256 for character in text]


class PackedModel:
    vocabulary_size = 512
    context_size = 384
    generation_context_tokens = 320
    generation_target_block = 64


class PlainModel:
    vocabulary_size = 512
    context_size = 384


def echo_answer(_model, _tokenizer, prompt, **_kwargs):
    return prompt + "分かりました。"


class GenerationContextBudgetTests(unittest.TestCase):
    def test_budget_is_packed_window_not_full_context(self):
        self.assertEqual(generation_context_tokens(PackedModel()), 320)
        self.assertEqual(generation_context_tokens(PlainModel()), 384)

    def test_invalid_packed_window_is_rejected(self):
        model = PackedModel()
        model.generation_context_tokens = 385
        with self.assertRaises(ValueError):
            generation_context_tokens(model)

    def test_history_is_fitted_to_320_by_whole_exchanges(self):
        session = TorchConversationSession(
            PackedModel(), CharTokenizer(),
            system_prompt=None, generator=echo_answer,
        )
        for index in range(6):
            session.turns.extend([
                {"role": "user", "content": f"質問{index}" + "あ" * 40,
                 "created_at": "t"},
                {"role": "assistant", "content": f"回答{index}" + "い" * 40,
                 "created_at": "t"},
            ])
        built = session.build_prompt("最新の質問です。")
        self.assertLessEqual(built["prompt_tokens"], 320)
        self.assertEqual(built["context_capacity"], 320)
        self.assertEqual(built["generation_context_tokens"], 320)
        self.assertEqual(built["model_context_size"], 384)
        self.assertIn("最新の質問です。", built["prompt"])
        self.assertGreater(built["dropped_history_turns"], 0)
        # No exchange is cut in the middle: every kept question keeps its
        # full text and its matching answer.
        for index in range(6):
            if f"質問{index}" in built["prompt"]:
                self.assertIn(f"質問{index}" + "あ" * 40, built["prompt"])
                self.assertIn(f"回答{index}" + "い" * 40, built["prompt"])

    def test_no_system_prompt_matches_production(self):
        session = TorchConversationSession(
            PackedModel(), CharTokenizer(),
            system_prompt=None, generator=echo_answer,
        )
        built = session.build_prompt("こんにちは")
        self.assertNotIn("### システム:", built["prompt"])
        self.assertFalse(built["system_prompt_included"])


class EvaluationProfileTests(unittest.TestCase):
    dialogues = [{
        "group_id": "profile-1",
        "messages": [
            {"role": "user", "content": "今日は疲れた。"},
            {"role": "assistant", "content": "おつかれさま。"},
            {"role": "user", "content": "少し休むよ。"},
            {"role": "assistant", "content": "ゆっくり休んでね。"},
        ],
    }]

    def test_default_profile_matches_production_generation(self):
        observed = []

        def recording(_model, _tokenizer, prompt, **kwargs):
            observed.append((prompt, kwargs))
            return prompt + "分かりました。"

        report = benchmark_conversations(
            PackedModel(), CharTokenizer(), self.dialogues,
            generator=recording,
        )
        profile = report["evaluation_profile"]
        self.assertEqual(profile["name"], "api_like")
        self.assertEqual(profile["temperature"], 0.2)
        self.assertEqual(profile["top_k"], 20)
        self.assertEqual(profile["max_new_tokens"], 64)
        self.assertEqual(profile["system_prompt"], "none")
        self.assertEqual(profile["seeds"], [42, 43, 44])
        self.assertEqual(report["summary"]["conversation_runs"], 3)
        self.assertEqual(
            [item["seed"] for item in report["conversations"]], [42, 43, 44]
        )
        for prompt, kwargs in observed:
            self.assertNotIn("### システム:", prompt)
            self.assertEqual(kwargs["temperature"], 0.2)
            self.assertEqual(kwargs["top_k"], 20)
            self.assertEqual(kwargs["max_new_tokens"], 64)
        # Second turn of each run still carries the first exchange.
        self.assertIn("今日は疲れた。", observed[1][0])

    def test_legacy_profile_keeps_old_defaults(self):
        self.assertEqual(EVALUATION_PROFILES["legacy"]["temperature"], 0.7)
        self.assertEqual(EVALUATION_PROFILES["legacy"]["top_k"], 40)
        self.assertEqual(EVALUATION_PROFILES["legacy"]["max_new_tokens"], 96)
        report = benchmark_conversations(
            PackedModel(), CharTokenizer(), self.dialogues,
            profile="legacy", generator=echo_answer,
        )
        self.assertEqual(report["evaluation_profile"]["name"], "legacy")
        self.assertEqual(report["summary"]["conversation_runs"], 1)
        self.assertEqual(report["summary"]["generated_turns"], 2)

    def test_unknown_profile_is_rejected(self):
        with self.assertRaises(ValueError):
            benchmark_conversations(
                PackedModel(), CharTokenizer(), self.dialogues,
                profile="nope", generator=echo_answer,
            )


@unittest.skipUnless(
    importlib.util.find_spec("torch"), "optional PyTorch dependency is not installed"
)
class PackedGenerationPositionTests(unittest.TestCase):
    def test_generation_starts_at_packed_context_end_and_rebases(self):
        import torch

        from src.origin.torch_backend import iter_generate_torch_text

        class PlainTokenizer:
            vocabulary_size = 3
            eos_token_id = 2

            def encode(self, text):
                return [1, 1, 1]

            def decode(self, token_ids):
                return "x" * len(token_ids)

        class PackedTinyModel(torch.nn.Module):
            vocabulary_size = 3
            context_size = 16
            generation_context_tokens = 10
            generation_target_block = 4

            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))
                self.seen_lengths = []

            def forward_with_cache(self, token_ids, past_key_values=None):
                self.seen_lengths.append(token_ids.shape[1])
                logits = torch.zeros(
                    (1, token_ids.shape[1], 3), device=token_ids.device
                )
                logits[0, -1, 1] = 10.0
                return logits, ("cache",)

            def forward(self, token_ids):
                logits, _ = self.forward_with_cache(token_ids)
                return logits[:, -1, :]

        model = PackedTinyModel()
        pieces = list(iter_generate_torch_text(
            model, PlainTokenizer(), "prompt",
            max_new_tokens=6, temperature=0, top_k=None,
        ))
        self.assertEqual("".join(pieces), "xxxxxx")
        # First forward is exactly the 10-token packed context (not 16),
        # then single cached tokens, then a rebase to 10 at the block edge.
        self.assertEqual(model.seen_lengths, [10, 1, 1, 1, 10, 1])

    def test_load_checkpoint_restores_packed_generation_config(self):
        import torch

        from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
        from src.origin.dialogue_data import EOS_TOKEN
        from src.origin.torch_backend import (
            _build_cached_model_class, load_torch_checkpoint,
        )

        tokenizer = ByteBPETokenizer(["こんにちは"], vocab_size=270)
        tokenizer.add_special_tokens([EOS_TOKEN])
        config = {
            "architecture": "cached-v1",
            "vocabulary_size": tokenizer.vocabulary_size,
            "context_size": 384,
            "model_dimension": 8,
            "num_heads": 2,
            "num_layers": 1,
            "feed_forward_dimension": 16,
            "dropout": 0.0,
        }
        model_class = _build_cached_model_class()
        model = model_class(**{k: v for k, v in config.items()
                               if k != "architecture"})
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "packed.pt"
            torch.save({
                "format": "origin-torch-sft-checkpoint",
                "model_config": config,
                "tokenizer": tokenizer.to_dict(),
                "model_state": model.state_dict(),
                "training_stage": "assistant_only_sft_packed",
                "target_block": 64,
            }, checkpoint)
            loaded, _ = load_torch_checkpoint(checkpoint)
        self.assertEqual(loaded.generation_context_tokens, 320)
        self.assertEqual(loaded.generation_target_block, 64)
        self.assertEqual(generation_context_tokens(loaded), 320)


if __name__ == "__main__":
    unittest.main()
