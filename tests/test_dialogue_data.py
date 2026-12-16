"""Tests for validated dialogue datasets and assistant-only training targets."""
import tempfile
import unittest
from pathlib import Path

from src.origin.dialogue_data import (
    END_TURN_TEXT, create_dialogue_samples, iter_dialogue_samples, format_dialogue_prompt,
    iter_dialogue_dataset, load_dialogue_dataset, save_dialogue_dataset, validate_dialogues,
)
from src.origin.tokenizer import CharacterTokenizer


class DialogueDataTests(unittest.TestCase):
    def setUp(self):
        self.dialogues = [{"messages": [
            {"role": "system", "content": "丁寧に答える"},
            {"role": "user", "content": "こんにちは"},
            {"role": "assistant", "content": "こんにちは！"},
            {"role": "user", "content": "元気？"},
            {"role": "assistant", "content": "元気です。"},
        ]}]
        self.tokenizer = CharacterTokenizer(
            ["".join(message["content"] for message in self.dialogues[0]["messages"])
             + END_TURN_TEXT + "### システム:\n### ユーザー:\n### ORIGIN:\n"]
        )


    def test_scenario_tags_are_preserved_for_capability_evaluation(self):
        dialogue = {
            "group_id": "tagged-dialogue",
            "scenario_tags": ["topic_switch", "context_follow_up"],
            "messages": [
                {"role": "user", "content": "最初の話です。"},
                {"role": "assistant", "content": "そうなんだ。"},
            ],
        }
        normalized = validate_dialogues([dialogue])[0]
        self.assertEqual(
            normalized["scenario_tags"],
            ["topic_switch", "context_follow_up"],
        )

    def test_invalid_scenario_tags_are_rejected(self):
        base = {
            "messages": [
                {"role": "user", "content": "質問です。"},
                {"role": "assistant", "content": "回答です。"},
            ],
        }
        empty_tags = validate_dialogues([{**base, "scenario_tags": []}])[0]
        self.assertEqual(empty_tags["scenario_tags"], [])
        for tags in (["TopicSwitch"], ["topic switch"], ["topic_switch", "topic_switch"], [1]):
            with self.subTest(tags=tags):
                with self.assertRaises(ValueError):
                    validate_dialogues([{**base, "scenario_tags": tags}])

    def test_validates_and_normalizes_dialogue(self):
        result = validate_dialogues(self.dialogues)
        self.assertEqual(result[0]["messages"][1]["content"], "こんにちは")

    def test_rejects_bad_role_order_and_empty_content(self):
        with self.assertRaises(ValueError):
            validate_dialogues([{"messages": [
                {"role": "assistant", "content": "先に回答"},
            ]}])
        with self.assertRaises(ValueError):
            validate_dialogues([{"messages": [
                {"role": "user", "content": "質問"},
            ]}])
        with self.assertRaises(ValueError):
            validate_dialogues([{"messages": [
                {"role": "user", "content": " "},
                {"role": "assistant", "content": "回答"},
            ]}])

    def test_prompt_contains_roles_in_order(self):
        prompt = format_dialogue_prompt(self.dialogues[0]["messages"])
        self.assertLess(prompt.index("システム"), prompt.index("ユーザー"))
        self.assertLess(prompt.index("ユーザー"), prompt.index("ORIGIN"))

    def test_samples_only_target_assistant_and_include_end_marker(self):
        samples = create_dialogue_samples(self.tokenizer, self.dialogues, 12)
        self.assertTrue(samples)
        targets = [target for _, target in samples]
        self.assertEqual(
            "".join(self.tokenizer.decode([token]) for token in targets),
            "こんにちは！" + END_TURN_TEXT + "元気です。" + END_TURN_TEXT,
        )
        self.assertTrue(all(len(context) == 12 for context, _ in samples))

    def test_streaming_sample_iterator_matches_list_builder(self):
        expected = create_dialogue_samples(self.tokenizer, self.dialogues, 12)
        actual = list(iter_dialogue_samples(self.tokenizer, iter(self.dialogues), 12))
        self.assertEqual(actual, expected)
    def test_jsonl_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dialogues.jsonl"
            self.assertEqual(save_dialogue_dataset(path, self.dialogues), 1)
            self.assertEqual(load_dialogue_dataset(path), validate_dialogues(self.dialogues))

    def test_jsonl_iterator_yields_validated_records_incrementally(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dialogues.jsonl"
            records = self.dialogues + [{
                "messages": [
                    {"role": "user", "content": "追加の質問"},
                    {"role": "assistant", "content": "追加の回答"},
                ]
            }]
            save_dialogue_dataset(path, records)
            iterator = iter_dialogue_dataset(path)
            self.assertEqual(next(iterator), validate_dialogues([records[0]])[0])
            self.assertEqual(len(list(iterator)), 1)

    def test_invalid_dataset_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text('{"messages": [}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dialogue_dataset(path)


if __name__ == "__main__":
    unittest.main()
