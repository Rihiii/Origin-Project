"""Tests for blind human answer templates used in conversation parity reviews."""
import copy
import unittest

from examples.create_human_conversation_baseline import build_human_baseline_template
from src.origin.conversation_benchmark import (
    REVIEW_FIELDS,
    compare_reviewed_human_baseline,
)


class HumanConversationBaselineTests(unittest.TestCase):
    def setUp(self):
        self.dialogues = [
            {
                "group_id": "eval-001",
                "scenario_tags": ["topic_switch"],
                "messages": [
                    {"role": "user", "content": "最初の質問です。"},
                    {"role": "assistant", "content": "参考回答は含めないでください。"},
                    {"role": "user", "content": "二つ目の質問です。"},
                    {"role": "assistant", "content": "二つ目の参考回答です。"},
                ],
            },
        ]

    def test_template_contains_prompts_without_reference_answers(self):
        template = build_human_baseline_template(self.dialogues)
        self.assertEqual(template["format"], "origin-multi-turn-conversation-benchmark")
        self.assertEqual(template["version"], 2)
        self.assertEqual(len(template["conversations"]), 1)
        turns = template["conversations"][0]["turns"]
        self.assertEqual([turn["user"] for turn in turns], [
            "最初の質問です。", "二つ目の質問です。",
        ])
        self.assertTrue(all(turn["generated"] == "" for turn in turns))
        serialized = str(template)
        self.assertNotIn("参考回答は含めないでください", serialized)
        self.assertNotIn("二つ目の参考回答です", serialized)
        self.assertEqual(set(turns[0]["review"]), set(REVIEW_FIELDS) | {"notes"})


    def test_human_baseline_comparison_rejects_blank_answers(self):
        from src.origin.conversation_benchmark import (
            REVIEW_FIELDS, compare_reviewed_human_baseline,
        )
        origin = benchmark_conversations(
            FakeModel(), FakeTokenizer(), self.dialogues[:1],
            generator=fake_generator,
        )
        human = benchmark_conversations(
            FakeModel(), FakeTokenizer(), self.dialogues[:1],
            generator=fake_generator,
        )
        human["answer_source"] = "human"
        for report in (origin, human):
            for turn in report["conversations"][0]["turns"]:
                turn["review"] = {**{field: 4 for field in REVIEW_FIELDS}, "notes": ""}
        human["conversations"][0]["turns"][0]["generated"] = "   "
        with self.assertRaisesRegex(ValueError, "human answer is empty"):
            compare_reviewed_human_baseline(origin, human)

    def test_duplicate_or_missing_group_ids_are_rejected(self):
        duplicate = [self.dialogues[0], self.dialogues[0]]
        with self.assertRaisesRegex(ValueError, "duplicate group_id"):
            build_human_baseline_template(duplicate)
        missing = [{"messages": self.dialogues[0]["messages"]}]
        with self.assertRaisesRegex(ValueError, "stable group_id"):
            build_human_baseline_template(missing)

    def test_completed_human_template_compares_to_origin_on_identical_prompts(self):
        human = build_human_baseline_template(self.dialogues)
        origin = copy.deepcopy(human)
        origin["answer_source"] = "origin"
        for conversation in human["conversations"]:
            for turn in conversation["turns"]:
                turn["generated"] = "人間が独立に作成した回答です。"
                turn["review"] = {**{field: 4 for field in REVIEW_FIELDS}, "notes": ""}
        for conversation in origin["conversations"]:
            for turn in conversation["turns"]:
                turn["generated"] = "ORIGINの回答です。"
                turn["review"] = {**{field: 3 for field in REVIEW_FIELDS}, "notes": ""}
        result = compare_reviewed_human_baseline(origin, human)
        self.assertEqual(result["matched_dialogues"], 1)
        self.assertEqual(result["matched_turns"], 2)
        self.assertEqual(result["origin_score_0_to_100"], 60.0)
        self.assertEqual(result["human_baseline_score_0_to_100"], 80.0)
        self.assertEqual(result["human_parity_percent"], 75.0)


if __name__ == "__main__":
    unittest.main()
