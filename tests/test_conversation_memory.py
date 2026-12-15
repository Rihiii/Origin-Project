"""Tests for attributable topic memories used across long conversations."""
import unittest

from src.origin.conversation_memory import (
    render_topic_memory, select_topic_memories, update_topic_memories,
    validate_topic_memories,
)


class TopicMemoryTests(unittest.TestCase):
    def test_related_exchanges_extend_the_same_topic_and_keep_sources(self):
        memories = update_topic_memories(
            [], "ORIGINの会話履歴を改善しています。", "会話履歴の扱いを見直します。",
            updated_at="t1",
        )
        memories = update_topic_memories(
            memories, "ORIGINの会話履歴に要約を追加したい。", "話題別に抜粋を保存できます。",
            updated_at="t2",
        )
        self.assertEqual(len(memories), 1)
        self.assertEqual(memories[0]["updated_at"], "t2")
        self.assertEqual(len(memories[0]["notes"]), 4)
        self.assertEqual(memories[0]["notes"][-2]["role"], "user")
        self.assertEqual(memories[0]["notes"][-1]["role"], "assistant")

    def test_explicit_topic_switch_starts_an_independent_topic(self):
        memories = update_topic_memories(
            [], "Pythonの非同期処理を勉強しています。", "asyncとawaitを使います。",
            updated_at="t1",
        )
        memories = update_topic_memories(
            memories, "話は変わるけど、旅行の計画を立てたい。", "旅行先を考えましょう。",
            updated_at="t2",
        )
        self.assertEqual(len(memories), 2)
        self.assertIn("Python", memories[0]["title"])
        self.assertIn("話は変わる", memories[1]["title"])

    def test_contextual_follow_up_updates_the_latest_topic(self):
        memories = update_topic_memories(
            [], "数学の二次関数を勉強しています。", "グラフの形を見ましょう。",
            updated_at="t1",
        )
        memories = update_topic_memories(
            memories, "話は変わるけど、英語の勉強もしたい。", "英語も進めましょう。",
            updated_at="t2",
        )
        memories = update_topic_memories(
            memories, "その続きも教えて。", "次は練習問題を解きましょう。",
            updated_at="t3",
        )
        self.assertEqual(len(memories), 2)
        self.assertEqual(memories[-1]["updated_at"], "t3")
        self.assertTrue(any(
            "その続きも教えて" in note["content"]
            for note in memories[-1]["notes"]
        ))

    def test_old_topic_is_retrieved_after_other_topics_and_topic_switch_suppresses_it(self):
        memories = update_topic_memories(
            [], "Pythonのデータベース接続を設計しています。", "接続管理を整理しましょう。",
            updated_at="t1",
        )
        memories = update_topic_memories(
            memories, "話は変わるけど、旅行の持ち物を考えたい。", "必要な物を整理します。",
            updated_at="t2",
        )
        selected = select_topic_memories(memories, "Pythonのデータベース接続の設計を続けたい。")
        self.assertEqual(len(selected), 1)
        self.assertIn("Python", selected[0]["title"])
        self.assertEqual(select_topic_memories(
            memories, "ところで、夕食の献立を考えよう。"
        ), [])

    def test_short_acknowledgement_stays_with_the_current_topic(self):
        memories = update_topic_memories(
            [], "ORIGINの会話記憶を改善したい。", "記憶機能を整理します。",
            updated_at="t1",
        )
        memories = update_topic_memories(
            memories, "ありがとう！", "どういたしまして。",
            updated_at="t2",
        )
        self.assertEqual(len(memories), 1)
        self.assertEqual(memories[0]["updated_at"], "t2")
        self.assertTrue(any("ありがとう" in note["content"] for note in memories[0]["notes"]))

    def test_topic_memory_snippets_are_rendered_with_attribution(self):
        memories = update_topic_memories(
            [], "ORIGINの記憶機能を改善したい。", "変更点を整理します。",
            updated_at="t1",
        )
        rendered = render_topic_memory(memories[0])
        self.assertIn("ユーザー:", rendered)
        self.assertIn("ORIGIN:", rendered)

    def test_topic_count_and_note_count_are_bounded(self):
        memories = []
        for index in range(20):
            memories = update_topic_memories(
                memories,
                f"話は変わるけど、独立した話題番号{index}について相談したい。",
                f"話題番号{index}を確認します。",
                updated_at=f"t{index}",
            )
        self.assertLessEqual(len(memories), 12)
        self.assertTrue(all(len(item["notes"]) <= 4 for item in memories))

    def test_legacy_history_can_use_missing_topic_memory_field(self):
        self.assertEqual(validate_topic_memories(None), [])

    def test_invalid_persisted_topic_memory_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_topic_memories([{"topic_id": "topic-1"}])


if __name__ == "__main__":
    unittest.main()
