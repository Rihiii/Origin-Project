"""Regression tests for shared conversational history selection."""
import unittest

from src.origin.conversation_signals import (
    build_response_style_guidance, history_retrieval_limit, select_relevant_history,
)


def make_turns(*pairs):
    turns = []
    for index, (user, assistant) in enumerate(pairs):
        turns.extend([
            {"role": "user", "content": user, "created_at": f"user-{index}"},
            {"role": "assistant", "content": assistant, "created_at": f"assistant-{index}"},
        ])
    return turns


class SharedConversationHistoryTests(unittest.TestCase):
    def test_old_relevant_japanese_topic_is_retrieved_with_recent_context(self):
        turns = make_turns(
            ("Pythonのジェネレーターを勉強しています。", "yieldを使うと値を順番に返せます。"),
            ("今日は天気がよかったです。", "散歩日和でしたね。"),
            ("夕食はそばでした。", "温かいそばもおいしいですね。"),
            ("週末は映画を見ました。", "楽しい時間になりましたね。"),
        )
        result = select_relevant_history(
            turns,
            "前に話したPythonのジェネレーターについて、もう少し教えて。",
        )
        self.assertEqual(result["selected_pair_indices"], [0, 2, 3])
        self.assertEqual(result["history_turns_retrieved"], 1)
        self.assertIn("Pythonのジェネレーターを勉強しています。",
                      [turn["content"] for turn in result["history"]])
        self.assertNotIn("今日は天気がよかったです。",
                         [turn["content"] for turn in result["history"]])

    def test_latest_corrected_amount_supersedes_earlier_amount(self):
        turns = make_turns(
            ("旅行計画の予算は20万円です。", "当初の予算は20万円ですね。"),
            ("昨日は読書をしました。", "どんな本を読みましたか。"),
            ("旅行計画の予算は15万円で決定しました。", "15万円を上限に考えます。"),
            ("今日は少し忙しいです。", "無理せず休憩してください。"),
        )
        result = select_relevant_history(
            turns,
            "条件を訂正します。旅行計画の予算は8万円に変更してください。",
        )
        self.assertNotIn(0, result["selected_pair_indices"])
        self.assertIn(2, result["selected_pair_indices"])
        self.assertEqual(result["latest_slot_history_matches"]["amount"], 2)

    def test_explicit_topic_switch_never_adds_an_older_relevant_pair(self):
        turns = make_turns(
            ("Pythonの非同期処理について勉強しています。", "asyncとawaitを使います。"),
            ("今日は天気がよかったです。", "散歩日和でしたね。"),
            ("夕食はそばでした。", "温かいそばもおいしいですね。"),
            ("週末は映画を見ました。", "楽しい時間になりましたね。"),
        )
        result = select_relevant_history(
            turns,
            "話は変わるけど、Pythonの型ヒントについて教えて。",
        )
        self.assertEqual(result["selected_pair_indices"], [2, 3])
        self.assertTrue(result["context_retrieval_suppressed"])
        self.assertEqual(result["history_turns_retrieved"], 0)

    def test_selected_history_uses_complete_pairs_only(self):
        turns = make_turns(
            ("古い話題です。", "古い話題への回答です。"),
            ("新しい話題です。", "新しい話題への回答です。"),
        )
        result = select_relevant_history(turns, "新しい話題について続けて。")
        self.assertEqual(len(result["history"]) % 2, 0)
        self.assertEqual(
            [item["role"] for item in result["history"]],
            ["user", "assistant"] * (len(result["history"]) // 2),
        )


    def test_fullwidth_amount_is_retrieved_from_old_history(self):
        turns = make_turns(
            ("イベントの予算は２０万円です。", "当初の予算は２０万円ですね。"),
            ("昨日は読書をしました。", "どんな本を読みましたか。"),
            ("今日は少し忙しいです。", "無理せず休憩してください。"),
            ("明日は早起きします。", "今夜は早めに休みましょう。"),
        )
        result = select_relevant_history(
            turns,
            "前に決めたイベントの予算はいくらだった？",
        )
        self.assertIn("amount", result["query_slots_detected"])
        self.assertIn(0, result["selected_pair_indices"])
        self.assertGreater(result["pair_scores"][0], 0.05)

    def test_quantity_slot_recovers_fullwidth_participant_count(self):
        turns = make_turns(
            ("セミナーの参加者は２５人です。", "参加者は２５人ですね。"),
            ("昨日は読書をしました。", "どんな本を読みましたか。"),
            ("今日は少し忙しいです。", "無理せず休憩してください。"),
            ("明日は早起きします。", "今夜は早めに休みましょう。"),
        )
        result = select_relevant_history(
            turns,
            "前に話したセミナーの参加者は何人だった？",
        )
        self.assertIn("quantity", result["query_slots_detected"])
        self.assertIn(0, result["selected_pair_indices"])

    def test_version_slot_recovers_older_version_number(self):
        turns = make_turns(
            ("アプリの最新版はv2.4です。", "現在の最新版はv2.4です。"),
            ("昨日は読書をしました。", "どんな本を読みましたか。"),
            ("今日は少し忙しいです。", "無理せず休憩してください。"),
            ("明日は早起きします。", "今夜は早めに休みましょう。"),
        )
        result = select_relevant_history(
            turns,
            "前に話したアプリのバージョンはどれ？",
        )
        self.assertIn("version", result["query_slots_detected"])
        self.assertIn(0, result["selected_pair_indices"])

    def test_response_style_guidance_follows_explicit_depth_and_tone_cues(self):
        self.assertIn("詳しい説明", build_response_style_guidance("詳しく解説して"))
        self.assertIn("簡潔な回答", build_response_style_guidance("要点だけ短く教えて"))
        self.assertIn("気持ちや状況", build_response_style_guidance("今日は不安で困っています"))
        self.assertEqual(build_response_style_guidance("こんにちは"), "")

    def test_retrieval_candidate_limit_scales_with_context_capacity(self):
        self.assertEqual(history_retrieval_limit(64), 3)
        self.assertEqual(history_retrieval_limit(256), 4)
        self.assertEqual(history_retrieval_limit(512), 8)
        self.assertEqual(history_retrieval_limit(1024), 12)
        self.assertEqual(history_retrieval_limit(4096), 12)
        for invalid in (0, -1, True, 256.0):
            with self.subTest(context_size=invalid):
                with self.assertRaises(ValueError):
                    history_retrieval_limit(invalid)

    def test_selector_can_retrieve_more_than_three_relevant_old_exchanges(self):
        relevant = [
            (f"Pythonデータベース設計の話題その{index}です。", "Pythonデータベース設計を続けます。")
            for index in range(6)
        ]
        turns = make_turns(
            *relevant,
            ("今日は散歩をしました。", "気分転換になりましたね。"),
            ("夕食はうどんでした。", "温かいうどんもいいですね。"),
        )
        result = select_relevant_history(
            turns,
            "前に話したPythonデータベース設計の方針をまとめて。",
            max_retrieved_pairs=8,
        )
        self.assertEqual(result["history_turns_retrieved"], 6)
        self.assertTrue(set(range(6)).issubset(result["selected_pair_indices"]))

    def test_selector_rejects_incomplete_history_and_invalid_limits(self):
        with self.assertRaises(ValueError):
            select_relevant_history(
                [{"role": "user", "content": "質問", "created_at": "now"}],
                "続きは？",
            )
        turns = make_turns(("質問です。", "回答です。"))
        with self.assertRaises(ValueError):
            select_relevant_history(turns, "続きは？", recent_pairs=-1)
        with self.assertRaises(ValueError):
            select_relevant_history(turns, "続きは？", max_retrieved_pairs=-1)


if __name__ == "__main__":
    unittest.main()
