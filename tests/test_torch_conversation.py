"""Tests for context-safe, persistent PyTorch conversation sessions."""
import json
import tempfile
import unittest
from pathlib import Path

from src.origin.torch_conversation import TorchConversationSession
from src.origin.memory import MemoryStore


class FakeTokenizer:
    vocabulary_size = 512

    def encode(self, text):
        return [ord(character) % 256 for character in text]


class FakeModel:
    vocabulary_size = 512
    context_size = 500


def echo_answer(_model, _tokenizer, prompt, **_kwargs):
    return prompt + "なるほど。もう少し詳しく聞かせてください。"


class TorchConversationSessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.history_path = Path(self.temp.name) / "history.json"
        self.model = FakeModel()
        self.tokenizer = FakeTokenizer()

    def test_reply_uses_system_prompt_and_prior_exchange(self):
        session = TorchConversationSession(
            self.model, self.tokenizer, self.history_path, generator=echo_answer
        )
        first = session.reply("今日は少し疲れた。")
        self.assertIn("あなたはORIGIN", first["prompt"])
        self.assertEqual(first["answer"], "なるほど。もう少し詳しく聞かせてください。")
        second = session.reply("そうなんだ。")
        self.assertIn("今日は少し疲れた。", second["prompt"])
        self.assertIn("なるほど。もう少し詳しく聞かせてください。", second["prompt"])
        self.assertEqual(second["history_turns"], 2)

    def test_prompt_trims_whole_exchanges_and_preserves_latest_message(self):
        model = FakeModel()
        model.context_size = 260
        session = TorchConversationSession(
            model, self.tokenizer, max_history_turns=8,
            system_prompt="ORIGINです。", generator=echo_answer
        )
        for index in range(3):
            session.turns.extend([
                {"role": "user", "content": f"古い質問{index}" * 10, "created_at": "t"},
                {"role": "assistant", "content": f"古い回答{index}" * 10, "created_at": "t"},
            ])
        built = session.build_prompt("これは最新の質問です。")
        self.assertIn("これは最新の質問です。", built["prompt"])
        self.assertNotIn("古い質問0", built["prompt"])
        self.assertEqual(len(session.turns), 6)
        self.assertGreater(built["dropped_history_turns"], 0)
        self.assertLessEqual(built["prompt_tokens"], model.context_size)

    def test_history_persists_and_reloads_complete_pairs(self):
        session = TorchConversationSession(
            self.model, self.tokenizer, self.history_path, generator=echo_answer
        )
        session.reply("最初の質問")
        restored = TorchConversationSession(
            self.model, self.tokenizer, self.history_path, generator=echo_answer
        )
        self.assertEqual(restored.export_history(), session.export_history())
        payload = json.loads(self.history_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(len(payload["turns"]), 2)

    def test_topic_memories_persist_and_retrieve_old_topics(self):
        model = FakeModel()
        model.context_size = 2000
        session = TorchConversationSession(
            model, self.tokenizer, self.history_path, generator=echo_answer
        )
        session.reply("Pythonのデータベース接続を設計しています。")
        session.reply("話は変わるけど、旅行の荷物を考えたい。")
        self.assertEqual(len(session.topic_memories), 2)

        restored = TorchConversationSession(
            model, self.tokenizer, self.history_path, generator=echo_answer
        )
        self.assertEqual(restored.topic_memories, session.topic_memories)
        built = restored.build_prompt("Pythonのデータベース接続の設計を続けたい。")
        self.assertIn("Pythonのデータベース接続", built["prompt"])
        self.assertEqual(built["topic_memories_used"], 1)

    def test_topic_memories_are_removed_when_session_is_cleared(self):
        session = TorchConversationSession(
            self.model, self.tokenizer, self.history_path, generator=echo_answer
        )
        session.reply("ORIGINの会話記憶を改善したい。")
        self.assertTrue(session.topic_memories)
        session.clear()
        self.assertEqual(session.topic_memories, [])
        restored = TorchConversationSession(
            self.model, self.tokenizer, self.history_path, generator=echo_answer
        )
        self.assertEqual(restored.topic_memories, [])

    def test_generation_failure_does_not_append_partial_turn(self):
        def fail(*_args, **_kwargs):
            raise RuntimeError("generation failed")

        session = TorchConversationSession(
            self.model, self.tokenizer, self.history_path, generator=fail
        )
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            session.reply("質問")
        self.assertEqual(session.export_history(), [])
        self.assertFalse(self.history_path.exists())

    def test_empty_generation_does_not_append_partial_turn(self):
        session = TorchConversationSession(
            self.model, self.tokenizer, generator=lambda *_args, **_kwargs: ""
        )
        with self.assertRaisesRegex(RuntimeError, "non-empty answer"):
            session.reply("質問")
        self.assertEqual(session.export_history(), [])

    def test_oversized_latest_message_is_rejected_without_truncation(self):
        model = FakeModel()
        model.context_size = 32
        session = TorchConversationSession(
            model, self.tokenizer, system_prompt="ORIGIN", generator=echo_answer
        )
        with self.assertRaisesRegex(ValueError, "latest user message exceeds"):
            session.build_prompt("最新の質問" * 20)
        self.assertEqual(session.export_history(), [])

    def test_history_is_trimmed_to_whole_pairs_on_save(self):
        session = TorchConversationSession(
            self.model, self.tokenizer, self.history_path,
            max_history_turns=2, generator=echo_answer
        )
        for index in range(3):
            session.reply(f"質問{index}")
        roles = [turn["role"] for turn in session.export_history()]
        self.assertEqual(roles, ["user", "assistant", "user", "assistant"])
        self.assertEqual(session.export_history()[0]["content"], "質問1")

    def test_corrupt_or_incomplete_history_is_rejected(self):
        self.history_path.write_text(
            json.dumps({
                "schema_version": 1,
                "turns": [{"role": "user", "content": "未回答", "created_at": "t"}],
            }),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "complete user/assistant pairs"):
            TorchConversationSession(self.model, self.tokenizer, self.history_path)


    def test_explicit_memory_is_retrieved_when_relevant(self):
        store = MemoryStore(Path(self.temp.name) / "memory.json")
        store.add(
            "ユーザーは日本語での回答を希望している",
            category="preferences", tags=["日本語", "回答"],
        )
        session = TorchConversationSession(
            self.model, self.tokenizer, memory_store=store,
            generator=echo_answer,
        )
        result = session.reply("回答は何語にする？")
        self.assertTrue(result["retrieved_memories"])
        self.assertIn("日本語での回答", result["prompt"])

    def test_memory_is_only_saved_after_explicit_request(self):
        store = MemoryStore(Path(self.temp.name) / "memory.json")
        session = TorchConversationSession(
            self.model, self.tokenizer, memory_store=store,
            generator=echo_answer,
        )
        session.reply("私は朝型です。")
        self.assertEqual(len(store), 0)
        saved = session.add_memory(
            "ユーザーは朝型の生活を好む",
            category="preferences", importance=4,
        )
        self.assertEqual(len(store), 1)
        self.assertTrue(saved["id"])
        self.assertIn("朝型", store.list_memories()[0]["content"])

    def test_memory_can_be_omitted_when_context_is_tight(self):
        store = MemoryStore(Path(self.temp.name) / "memory.json")
        store.add("長い保存済み記憶" * 30, category="general")
        model = FakeModel()
        model.context_size = 100
        session = TorchConversationSession(
            model, self.tokenizer, system_prompt="ORIGIN",
            memory_store=store, generator=echo_answer,
        )
        built = session.build_prompt("質問です。")
        self.assertIn("質問です。", built["prompt"])
        self.assertLessEqual(built["prompt_tokens"], model.context_size)


    def test_100_turn_session_keeps_complete_history_and_reloads(self):
        session = TorchConversationSession(
            self.model, self.tokenizer, self.history_path,
            max_history_turns=100, generator=echo_answer,
        )
        for index in range(100):
            result = session.reply(
                f"質問{index}", max_new_tokens=8, temperature=0, top_k=1,
            )
            self.assertIn("質問" + str(index), result["prompt"])
            self.assertLessEqual(result["prompt_tokens"], result["context_capacity"])
        self.assertEqual(session.turns[0]["content"], "質問0")
        self.assertEqual(session.turns[-2]["content"], "質問99")
        self.assertEqual(len(session.turns), 200)
        self.assertEqual(
            [item["role"] for item in session.turns],
            ["user", "assistant"] * 100,
        )
        restored = TorchConversationSession(
            self.model, self.tokenizer, self.history_path,
            max_history_turns=100, generator=echo_answer,
        )
        self.assertEqual(restored.turns, session.turns)
        final_prompt = restored.build_prompt("100往復後の確認")
        self.assertIn("100往復後の確認", final_prompt["prompt"])
        self.assertLessEqual(final_prompt["prompt_tokens"], self.model.context_size)


    def test_retrieves_relevant_exchange_from_old_history(self):
        model = FakeModel()
        model.context_size = 1000
        session = TorchConversationSession(
            model, self.tokenizer, system_prompt="ORIGIN",
            generator=echo_answer, max_history_turns=100,
        )
        exchanges = [
            ("東京旅行の予算は15万円です。", "東京旅行の予算は15万円ですね。"),
            ("今日は天気がいいです。", "散歩に向いていそうですね。"),
            ("Pythonの関数を勉強しています。", "小さな関数から試しましょう。"),
            ("好きな映画は何ですか。", "ジャンルによっておすすめが変わります。"),
            ("夕食はカレーでした。", "カレーはおいしいですね。"),
        ]
        for index, (user, assistant) in enumerate(exchanges):
            session.turns.extend([
                {"role": "user", "content": user, "created_at": f"u{index}"},
                {"role": "assistant", "content": assistant, "created_at": f"a{index}"},
            ])
        built = session.build_prompt("前に話した東京旅行の予算はいくらだった？")
        self.assertIn("東京旅行の予算は15万円です", built["prompt"])
        self.assertIn("夕食はカレーでした", built["prompt"])
        self.assertGreaterEqual(built["history_turns_retrieved"], 1)
        self.assertEqual(built["history_turns_available"], 5)
        self.assertLessEqual(built["prompt_tokens"], model.context_size)

    def test_unrelated_old_history_is_not_injected_when_no_keyword_overlap(self):
        model = FakeModel()
        model.context_size = 1000
        session = TorchConversationSession(
            model, self.tokenizer, system_prompt="ORIGIN",
            generator=echo_answer, max_history_turns=100,
        )
        for index in range(8):
            session.turns.extend([
                {"role": "user", "content": f"過去の話題番号{index}と概要を説明する。", "created_at": f"u{index}"},
                {"role": "assistant", "content": f"過去の話題番号{index}の概要です。", "created_at": f"a{index}"},
            ])
        built = session.build_prompt("動物園のペンギンの生態を知りたい。")
        self.assertIn("過去の話題番号7", built["prompt"])
        self.assertNotIn("過去の話題番号0", built["prompt"])
        self.assertEqual(built["history_turns_retrieved"], 0)



    def test_explicit_topic_change_suppresses_old_retrieval(self):
        model = FakeModel()
        model.context_size = 1400
        session = TorchConversationSession(
            model, self.tokenizer, system_prompt="ORIGIN",
            generator=echo_answer, max_history_turns=100,
        )
        exchanges = [
            ("Pythonの非同期処理について勉強しています。", "asyncとawaitを使います。"),
            ("今日はいい天気でした。", "散歩日和ですね。"),
            ("夕食はうどんでした。", "温かいうどんもいいですね。"),
            ("週末は映画を見ました。", "楽しめてよかったですね。"),
        ]
        for index, (user, assistant) in enumerate(exchanges):
            session.turns.extend([
                {"role": "user", "content": user, "created_at": f"u{index}"},
                {"role": "assistant", "content": assistant, "created_at": f"a{index}"},
            ])

        built = session.build_prompt(
            "話は変わるけど、Pythonの別の話題として型ヒントを教えて。"
        )
        self.assertTrue(built["topic_change_detected"])
        self.assertTrue(built["context_retrieval_suppressed"])
        self.assertEqual(built["history_turns_retrieved"], 0)
        self.assertNotIn("Pythonの非同期処理について", built["prompt"])
        self.assertIn("話題を切り替えています", built["prompt"])

    def test_latest_corrected_amount_supersedes_older_amount_context(self):
        model = FakeModel()
        model.context_size = 1500
        session = TorchConversationSession(
            model, self.tokenizer, system_prompt="ORIGIN",
            generator=echo_answer, max_history_turns=100,
        )
        exchanges = [
            ("旅行計画の予算は20万円です。", "当初の予算は20万円ですね。"),
            ("昨日は読書をしました。", "どんな本を読みましたか。"),
            ("旅行計画の予算は15万円で決定しました。", "15万円を上限に考えます。"),
            ("今日は少し忙しいです。", "無理せず休憩してください。"),
            ("明日は早起きします。", "今夜は早めに休みましょう。"),
        ]
        for index, (user, assistant) in enumerate(exchanges):
            session.turns.extend([
                {"role": "user", "content": user, "created_at": f"u{index}"},
                {"role": "assistant", "content": assistant, "created_at": f"a{index}"},
            ])

        built = session.build_prompt(
            "条件を訂正します。旅行計画の予算は8万円に変更してください。"
        )
        self.assertTrue(built["correction_detected"])
        self.assertTrue(built["constraint_update_detected"])
        self.assertEqual(built["latest_slot_history_matches"].get("amount"), 2)
        self.assertIn("旅行計画の予算は15万円で決定しました", built["prompt"])
        self.assertNotIn("旅行計画の予算は20万円です", built["prompt"])
        self.assertIn("最新の訂正内容を古い発言より優先", built["prompt"])

    def test_drops_oversized_recent_history_but_keeps_current_question(self):
        model = FakeModel()
        model.context_size = 96
        session = TorchConversationSession(
            model, self.tokenizer, system_prompt="ORIGIN",
            generator=echo_answer,
        )
        session.turns = [
            {"role": "user", "content": "古い発言" * 20, "created_at": "u"},
            {"role": "assistant", "content": "長い回答" * 20, "created_at": "a"},
        ]
        built = session.build_prompt("これは絶対に残す最新の質問です。")
        self.assertIn("これは絶対に残す最新の質問です。", built["prompt"])
        self.assertEqual(built["history_turns_in_prompt"], 0)
        self.assertGreater(built["dropped_history_turns"], 0)
        self.assertLessEqual(built["prompt_tokens"], model.context_size)


    def test_elliptical_follow_up_retrieves_the_older_referenced_exchange(self):
        model = FakeModel()
        model.context_size = 1200
        session = TorchConversationSession(
            model, self.tokenizer, system_prompt="ORIGIN",
            generator=echo_answer, max_history_turns=100,
        )
        exchanges = [
            ("展示会の開催日は11月12日です。", "展示会は11月12日開催ですね。"),
            ("昨日は雨でした。", "傘が必要な天気だったね。"),
            ("Pythonの辞書を勉強しています。", "キーと値の組み合わせでデータを管理するよ。"),
            ("夕食はパスタでした。", "いいね、何のソースだった？"),
            ("週末は映画を見ました。", "どんなジャンルを見たの？"),
            ("展示会の会場は駅前ですか？", "はい、展示会場は駅前のホールです。"),
            ("展示会にはチケットが必要ですか？", "事前予約のチケットがあると安心だよ。"),
        ]
        for index, (user, assistant) in enumerate(exchanges):
            session.turns.extend([
                {"role": "user", "content": user, "created_at": f"u{index}"},
                {"role": "assistant", "content": assistant, "created_at": f"a{index}"},
            ])

        built = session.build_prompt("それは何日だった？")
        self.assertTrue(built["contextual_reference_detected"])
        self.assertGreater(built["contextual_terms_used"], 0)
        self.assertIn("展示会の開催日は11月12日です", built["prompt"])
        self.assertIn("展示会にはチケットが必要ですか？", built["prompt"])


    def test_temporal_follow_up_retrieves_old_date_after_unrelated_turns(self):
        model = FakeModel()
        model.context_size = 1400
        session = TorchConversationSession(
            model, self.tokenizer, system_prompt="ORIGIN",
            generator=echo_answer, max_history_turns=100,
        )
        exchanges = [
            ("展示会の開催日は11月12日です。", "展示会は11月12日開催ですね。"),
            ("昨日は雨でした。", "傘が必要な天気だったね。"),
            ("Pythonの辞書を勉強しています。", "キーと値の組み合わせでデータを管理するよ。"),
            ("夕食はパスタでした。", "いいね、何のソースだった？"),
            ("週末は映画を見ました。", "どんなジャンルを見たの？"),
            ("今日は散歩しました。", "気分転換になったかな。"),
            ("最近は本を読んでいます。", "どんな本を読んでいるの？"),
        ]
        for index, (user, assistant) in enumerate(exchanges):
            session.turns.extend([
                {"role": "user", "content": user, "created_at": f"u{index}"},
                {"role": "assistant", "content": assistant, "created_at": f"a{index}"},
            ])

        built = session.build_prompt("それは何日だった？")
        self.assertIn("date", built["query_slots_detected"])
        self.assertGreaterEqual(built["intent_slot_history_matches"], 1)
        self.assertIn("展示会の開催日は11月12日です", built["prompt"])

    def test_amount_follow_up_retrieves_older_budget_detail(self):
        model = FakeModel()
        model.context_size = 1400
        session = TorchConversationSession(
            model, self.tokenizer, system_prompt="ORIGIN",
            generator=echo_answer, max_history_turns=100,
        )
        exchanges = [
            ("旅行の予算は15万円です。", "旅行予算は15万円ですね。"),
            ("今日は天気がいいです。", "散歩に向いていそうですね。"),
            ("Pythonの関数を練習しています。", "短い関数から試しましょう。"),
            ("昼食はそばでした。", "そばもいいですね。"),
            ("好きな映画は何ですか。", "ジャンルによっておすすめが変わります。"),
            ("最近は運動しています。", "無理のないペースがいいですね。"),
            ("週末の予定は未定です。", "ゆっくり決めてもよさそうです。"),
        ]
        for index, (user, assistant) in enumerate(exchanges):
            session.turns.extend([
                {"role": "user", "content": user, "created_at": f"u{index}"},
                {"role": "assistant", "content": assistant, "created_at": f"a{index}"},
            ])

        built = session.build_prompt("それはいくらだった？")
        self.assertIn("amount", built["query_slots_detected"])
        self.assertIn("旅行の予算は15万円です。", built["prompt"])

    def test_new_topic_does_not_expand_retrieval_from_unrelated_recent_context(self):
        model = FakeModel()
        model.context_size = 1200
        session = TorchConversationSession(
            model, self.tokenizer, system_prompt="ORIGIN",
            generator=echo_answer, max_history_turns=100,
        )
        exchanges = [
            ("展示会の開催日は11月12日です。", "展示会は11月12日開催ですね。"),
            ("昨日は雨でした。", "傘が必要な天気だったね。"),
            ("今日はカレーを食べました。", "カレーはおいしいよね。"),
        ]
        for index, (user, assistant) in enumerate(exchanges):
            session.turns.extend([
                {"role": "user", "content": user, "created_at": f"u{index}"},
                {"role": "assistant", "content": assistant, "created_at": f"a{index}"},
            ])

        built = session.build_prompt("ところで、ペンギンは何を食べる？")
        self.assertFalse(built["contextual_reference_detected"])
        self.assertNotIn("展示会の開催日は11月12日です", built["prompt"])

    def test_invalid_options_are_rejected(self):
        with self.assertRaises(ValueError):
            TorchConversationSession(
                self.model, self.tokenizer, max_history_turns=0
            )
        with self.assertRaises(ValueError):
            TorchConversationSession(
                self.model, self.tokenizer, system_prompt=" "
            )


if __name__ == "__main__":
    unittest.main()
