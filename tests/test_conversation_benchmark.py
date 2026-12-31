"""Tests for multi-turn conversational evaluation and review reports."""
import json
import unittest

from src.origin.conversation_benchmark import benchmark_conversations


class FakeTokenizer:
    vocabulary_size = 512

    def encode(self, text):
        return [ord(character) % 256 for character in text]


class FakeModel:
    vocabulary_size = 512
    context_size = 600


def fake_generator(_model, _tokenizer, prompt, **kwargs):
    return prompt + "話の続きが分かったよ。次はどう進めようか？"


class ConversationBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.dialogues = [
            {
                "group_id": "benchmark-1",
                "messages": [
                    {"role": "user", "content": "今日は少し疲れた。"},
                    {"role": "assistant", "content": "おつかれさま。少し休めそう？"},
                    {"role": "user", "content": "うん、少し休むよ。"},
                    {"role": "assistant", "content": "ゆっくり休んでね。"},
                ],
            },
            {
                "group_id": "benchmark-2",
                "scenario_tags": ["context_follow_up", "clarification"],
                "messages": [
                    {"role": "user", "content": "Pythonを勉強している。"},
                    {"role": "assistant", "content": "いいね。どんなところを学んでいる？"},
                    {"role": "user", "content": "関数が難しい。"},
                    {"role": "assistant", "content": "小さな関数から試してみよう。"},
                ],
            },
        ]

    def test_benchmark_runs_all_turns_within_each_dialogue(self):
        report = benchmark_conversations(
            FakeModel(), FakeTokenizer(), self.dialogues,
            profile="legacy", generator=fake_generator, max_new_tokens=8,
        )
        self.assertEqual(report["summary"]["dialogues_completed"], 2)
        self.assertEqual(report["summary"]["generated_turns"], 4)
        self.assertEqual(report["summary"]["failed_turns"], 0)
        self.assertEqual(report["summary"]["max_history_turns"], 100)
        self.assertIn("history_turns_retrieved", report["conversations"][0]["turns"][1])
        self.assertIn("intent_fulfilled", report["conversations"][0]["turns"][0]["review"])
        self.assertIn("human_review_guide", report)

    def test_second_turn_prompt_contains_first_generated_exchange(self):
        prompts = []

        def recording_generator(_model, _tokenizer, prompt, **kwargs):
            prompts.append(prompt)
            return prompt + "最初の話を覚えているよ。"

        report = benchmark_conversations(
            FakeModel(), FakeTokenizer(), self.dialogues[:1],
            profile="legacy", generator=recording_generator,
        )
        self.assertEqual(report["summary"]["generated_turns"], 2)
        self.assertIn("今日は少し疲れた。", prompts[1])
        self.assertIn("最初の話を覚えているよ。", prompts[1])


    def test_human_review_score_is_not_fabricated_before_all_axes_are_rated(self):
        report = benchmark_conversations(
            FakeModel(), FakeTokenizer(), self.dialogues,
            profile="legacy", generator=fake_generator,
        )
        review = report["human_review_summary"]
        self.assertIsNone(review["overall_score_0_to_100"])
        self.assertEqual(
            review["overall_score_status"],
            "not_scored_incomplete_human_review",
        )
        self.assertEqual(review["total_turns"], 4)
        self.assertEqual(
            len(report["conversations"][0]["turns"][0]["review"]),
            13,
        )

    def test_complete_human_reviews_produce_transparent_0_to_100_score(self):
        report = benchmark_conversations(
            FakeModel(), FakeTokenizer(), self.dialogues,
            profile="legacy", generator=fake_generator,
        )
        from src.origin.conversation_benchmark import (
            REVIEW_FIELDS, _summarize_human_reviews,
        )
        for conversation in report["conversations"]:
            for turn in conversation["turns"]:
                turn["review"] = {**{field: 4 for field in REVIEW_FIELDS}, "notes": ""}
        review = _summarize_human_reviews(report["conversations"])
        self.assertEqual(review["overall_score_0_to_100"], 80.0)
        self.assertEqual(review["overall_score_status"], "complete_human_review")

    def test_scenario_summary_tracks_coverage_without_scoring_quality(self):
        report = benchmark_conversations(
            FakeModel(), FakeTokenizer(), self.dialogues,
            profile="legacy", generator=fake_generator,
        )
        summary = report["scenario_summary"]
        self.assertEqual(summary["context_follow_up"]["dialogues"], 1)
        self.assertEqual(summary["clarification"]["generated_turns"], 2)
        self.assertNotIn("score_0_to_100", summary["context_follow_up"])


    def test_review_refresh_validates_ratings_and_recalculates_score(self):
        import tempfile
        from pathlib import Path
        from examples.review_origin_conversation import update_review_file
        from src.origin.conversation_benchmark import REVIEW_FIELDS

        report = benchmark_conversations(
            FakeModel(), FakeTokenizer(), self.dialogues,
            profile="legacy", generator=fake_generator,
        )
        for conversation in report["conversations"]:
            for turn in conversation["turns"]:
                turn["review"] = {**{field: 5 for field in REVIEW_FIELDS}, "notes": "確認済み"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "review.json"
            path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
            updated = update_review_file(path)
            self.assertEqual(
                updated["human_review_summary"]["overall_score_0_to_100"],
                100.0,
            )
            stored = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(stored["human_review_summary"]["overall_score_status"], "complete_human_review")

    def test_review_refresh_rejects_out_of_range_ratings(self):
        from src.origin.conversation_benchmark import (
            REVIEW_FIELDS, update_human_review_summary,
        )
        report = benchmark_conversations(
            FakeModel(), FakeTokenizer(), self.dialogues[:1],
            profile="legacy", generator=fake_generator,
        )
        review = {**{field: 3 for field in REVIEW_FIELDS}, "notes": ""}
        review["safety_judgment"] = 6
        report["conversations"][0]["turns"][0]["review"] = review
        with self.assertRaisesRegex(ValueError, "from 1 to 5"):
            update_human_review_summary(report)


    def test_human_baseline_comparison_requires_matching_reviewed_prompts(self):
        from src.origin.conversation_benchmark import (
            REVIEW_FIELDS, compare_reviewed_human_baseline,
        )

        origin = benchmark_conversations(
            FakeModel(), FakeTokenizer(), self.dialogues,
            profile="legacy", generator=lambda _m, _t, prompt, **_k: prompt + "ORIGINの回答です。",
        )
        human = benchmark_conversations(
            FakeModel(), FakeTokenizer(), self.dialogues,
            profile="legacy", generator=lambda _m, _t, prompt, **_k: prompt + "人間の回答です。",
        )
        human["answer_source"] = "human"
        for report, score in ((origin, 3), (human, 4)):
            for conversation in report["conversations"]:
                for turn in conversation["turns"]:
                    turn["review"] = {
                        **{field: score for field in REVIEW_FIELDS},
                        "notes": "",
                    }
        comparison = compare_reviewed_human_baseline(origin, human)
        self.assertEqual(comparison["origin_score_0_to_100"], 60.0)
        self.assertEqual(comparison["human_baseline_score_0_to_100"], 80.0)
        self.assertEqual(comparison["human_parity_percent"], 75.0)
        self.assertEqual(comparison["matched_turns"], 4)

    def test_human_baseline_comparison_rejects_different_prompts(self):
        from src.origin.conversation_benchmark import (
            REVIEW_FIELDS, compare_reviewed_human_baseline,
        )
        origin = benchmark_conversations(
            FakeModel(), FakeTokenizer(), self.dialogues[:1],
            profile="legacy", generator=fake_generator,
        )
        human = benchmark_conversations(
            FakeModel(), FakeTokenizer(), [
                {
                    "group_id": "benchmark-1",
                    "messages": [
                        {"role": "user", "content": "別の質問です。"},
                        {"role": "assistant", "content": "回答です。"},
                        {"role": "user", "content": "二つ目の質問です。"},
                        {"role": "assistant", "content": "二つ目の回答です。"},
                    ],
                }
            ],
            profile="legacy", generator=fake_generator,
        )
        human["answer_source"] = "human"
        for report in (origin, human):
            for conversation in report["conversations"]:
                for turn in conversation["turns"]:
                    turn["review"] = {**{field: 4 for field in REVIEW_FIELDS}, "notes": ""}
        with self.assertRaisesRegex(ValueError, "prompt mismatch"):
            compare_reviewed_human_baseline(origin, human)


    def test_human_baseline_comparison_rejects_blank_answers(self):
        from src.origin.conversation_benchmark import (
            REVIEW_FIELDS, compare_reviewed_human_baseline,
        )
        origin = benchmark_conversations(
            FakeModel(), FakeTokenizer(), self.dialogues[:1],
            profile="legacy", generator=fake_generator,
        )
        human = benchmark_conversations(
            FakeModel(), FakeTokenizer(), self.dialogues[:1],
            profile="legacy", generator=fake_generator,
        )
        human["answer_source"] = "human"
        for report in (origin, human):
            for turn in report["conversations"][0]["turns"]:
                turn["review"] = {**{field: 4 for field in REVIEW_FIELDS}, "notes": ""}
        human["conversations"][0]["turns"][0]["generated"] = "   "
        with self.assertRaisesRegex(ValueError, "human answer is empty"):
            compare_reviewed_human_baseline(origin, human)


    def test_scenario_scores_remain_unscored_until_every_turn_is_reviewed(self):
        from src.origin.conversation_benchmark import (
            REVIEW_FIELDS, update_human_review_summary,
        )
        report = benchmark_conversations(
            FakeModel(), FakeTokenizer(), self.dialogues,
            profile="legacy", generator=fake_generator,
        )
        initial = report["scenario_review_summary"]["context_follow_up"]
        self.assertEqual(initial["total_turns"], 2)
        self.assertEqual(initial["reviewed_turns"], 0)
        self.assertIsNone(initial["overall_score_0_to_100"])

        tagged = report["conversations"][1]
        tagged["turns"][0]["review"] = {
            **{field: 4 for field in REVIEW_FIELDS},
            "notes": "",
        }
        partial = update_human_review_summary(report)
        partial_score = partial["scenario_review_summary"]["context_follow_up"]
        self.assertEqual(partial_score["reviewed_turns"], 1)
        self.assertFalse(partial_score["review_complete"])
        self.assertIsNone(partial_score["overall_score_0_to_100"])

        tagged["turns"][1]["review"] = {
            **{field: 5 for field in REVIEW_FIELDS},
            "notes": "",
        }
        complete = update_human_review_summary(report)
        final_score = complete["scenario_review_summary"]["context_follow_up"]
        self.assertEqual(final_score["reviewed_turns"], 2)
        self.assertTrue(final_score["review_complete"])
        self.assertEqual(final_score["overall_score_0_to_100"], 90.0)
        self.assertEqual(final_score["per_axis"]["natural_japanese"]["ratings"], 2)

    def test_invalid_options_are_rejected(self):
        with self.assertRaises(ValueError):
            benchmark_conversations(
                FakeModel(), FakeTokenizer(), self.dialogues,
                max_new_tokens=0, profile="legacy", generator=fake_generator,
            )
        with self.assertRaises(ValueError):
            benchmark_conversations(
                FakeModel(), FakeTokenizer(), self.dialogues,
                max_dialogues=0, profile="legacy", generator=fake_generator,
            )


if __name__ == "__main__":
    unittest.main()
