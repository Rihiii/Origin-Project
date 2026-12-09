"""Tests for conversation-level splits and dialogue training orchestration."""
import unittest

from src.origin.dialogue_pipeline import split_dialogues, train_dialogues
from src.origin.tokenizer import CharacterTokenizer
from src.origin.transformer_language_model import TransformerLanguageModel


def make_dialogues(count=10):
    return [{"messages": [
        {"role": "user", "content": f"質問{index}"},
        {"role": "assistant", "content": f"回答{index}です。"},
    ]} for index in range(count)]


class DialoguePipelineTests(unittest.TestCase):
    def test_split_is_reproducible_and_keeps_conversations_whole(self):
        dialogues = make_dialogues()
        first = split_dialogues(dialogues, seed=17)
        second = split_dialogues(dialogues, seed=17)
        self.assertEqual(first, second)
        self.assertEqual(
            sum(len(first[key]) for key in ("train", "validation", "test")),
            len(dialogues),
        )
        ids = [
            message["content"]
            for key in ("train", "validation", "test")
            for dialogue in first[key]
            for message in dialogue["messages"]
            if message["role"] == "user"
        ]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(first[key] for key in ("train", "validation", "test")))

    def test_exact_duplicate_dialogues_stay_in_one_split(self):
        duplicate = make_dialogues(1)[0]
        records = make_dialogues(8) + [duplicate, duplicate]
        splits = split_dialogues(records, seed=23)
        locations = [
            name for name, items in splits.items()
            if duplicate in items
        ]
        self.assertEqual(len(locations), 1)
        self.assertEqual(sum(item == duplicate for item in splits[locations[0]]), 3)
        self.assertEqual(sum(len(items) for items in splits.values()), len(records))

    def test_requires_three_dialogues_and_valid_ratios(self):
        with self.assertRaises(ValueError):
            split_dialogues(make_dialogues(2))
        with self.assertRaises(ValueError):
            split_dialogues(make_dialogues(), train_ratio=0.8, validation_ratio=0.2)

    def test_rejects_fewer_than_three_unique_dialogues(self):
        duplicate = make_dialogues(1)[0]
        with self.assertRaisesRegex(ValueError, "three unique dialogues"):
            split_dialogues([duplicate, duplicate, duplicate])

    def test_training_uses_assistant_targets_and_reports_test(self):
        splits = split_dialogues(make_dialogues(12), seed=3)
        train_text = [
            message["content"]
            for dialogue in splits["train"]
            for message in dialogue["messages"]
        ]
        tokenizer = CharacterTokenizer(train_text + [
            "### ユーザー:\n### ORIGIN:\n"
        ])
        model = TransformerLanguageModel(
            tokenizer.vocabulary_size, context_size=12,
            model_dimension=4, num_heads=2, seed=5,
        )
        result = train_dialogues(
            model, tokenizer, splits["train"], splits["validation"],
            splits["test"], epochs=1, batch_size=4,
        )
        self.assertTrue(result["assistant_targets_only"])
        self.assertGreater(result["train_target_tokens"], 0)
        self.assertGreater(result["test_target_tokens"], 0)
        self.assertIn("loss", result["test_metrics"])
        self.assertEqual(model.vocabulary_size, tokenizer.vocabulary_size)

    def test_empty_test_split_rejected(self):
        splits = split_dialogues(make_dialogues(9))
        with self.assertRaises(ValueError):
            train_dialogues(
                TransformerLanguageModel(8, context_size=8, model_dimension=4, num_heads=2),
                CharacterTokenizer(["abc"]),
                splits["train"], splits["validation"], [],
            )


if __name__ == "__main__":
    unittest.main()
