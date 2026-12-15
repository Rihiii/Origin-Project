"""Tests for persistent multi-turn ORIGIN conversations."""
import tempfile
import unittest
from pathlib import Path

from src.origin.reasoning_policy import classify_response_mode

from src.origin import (
    CharacterTokenizer, ConversationSession, MemoryStore, KnowledgeStore,
    TransformerLanguageModel,
)


class ReasoningPolicyTests(unittest.TestCase):
    def test_reasoning_intent_has_priority_over_reference_cues(self):
        self.assertEqual(
            classify_response_mode("Pythonの関数について、なぜこの設計が適切か考察して"),
            "reasoning",
        )

    def test_explicit_definition_request_uses_reference_mode(self):
        self.assertEqual(
            classify_response_mode("Pythonの関数とは何ですか？"),
            "reference",
        )

    def test_casual_chat_does_not_trigger_retrieval(self):
        self.assertEqual(classify_response_mode("こんにちは！"), "conversation")

    def test_empty_or_invalid_message_is_rejected(self):
        with self.assertRaises(ValueError):
            classify_response_mode(" ")
        with self.assertRaises(ValueError):
            classify_response_mode(None)


class ConversationSessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.history_path = Path(self.temp.name) / "chat" / "history.json"
        corpus = [
            "### 指示:\n会話の流れを踏まえて、ユーザーの最新の発言に返答してください。"
            "\n### 入力:\n### 参考記憶:\nORIGINはWindowsで開発する"
            "\n### 会話履歴:\n### ユーザー:\nこんにちは"
            "\n### ORIGIN:\nこんにちは。"
            "\n### ユーザー:\n開発環境は？"
            "\n### 回答:\n### 会話終了###"
        ]
        self.tokenizer = CharacterTokenizer(corpus)
        self.model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=256,
            model_dimension=4, num_heads=2, seed=36,
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_default_system_prompt_supports_general_conversation(self):
        session = ConversationSession(self.model, self.tokenizer)
        prompt, trimmed, _ = session._build_prompt("今日は何をしよう？", [])
        self.assertIn("あなたはORIGINです", prompt)
        self.assertIn("挨拶、雑談、質問、相談", prompt)
        self.assertIn("今日は何をしよう？", prompt)
        self.assertFalse(trimmed)


    def test_topic_memory_is_included_for_a_matching_old_topic(self):
        model = self.model
        model.context_size = 1200
        session = ConversationSession(
            model, self.tokenizer, system_prompt="ORIGIN"
        )
        from src.origin.conversation_memory import update_topic_memories
        session.topic_memories = update_topic_memories(
            [], "ORIGINの会話履歴を改善しています。", "履歴を整理します。",
            updated_at="t1",
        )
        prompt, _, _ = session._build_prompt(
            "ORIGINの会話履歴について続きを相談したい。", []
        )
        self.assertIn("話題別の過去会話メモ", prompt)
        self.assertIn("ORIGINの会話履歴を改善しています", prompt)
        self.assertEqual(session._last_prompt_metadata["topic_memories_used"], 1)

    def test_correction_guidance_prioritizes_new_conditions(self):
        session = ConversationSession(
            self.model, self.tokenizer, system_prompt="ORIGIN"
        )
        prompt, _, _ = session._build_prompt(
            "予算は10万円ではなく8万円に訂正します。", []
        )
        self.assertIn("最新の訂正内容を古い発言より優先", prompt)

    def test_topic_change_guidance_avoids_unrelated_old_topics(self):
        session = ConversationSession(
            self.model, self.tokenizer, system_prompt="ORIGIN"
        )
        prompt, _, _ = session._build_prompt(
            "話は変わるけど、別件について相談したい。", []
        )
        self.assertIn("明示的に話題を切り替えています", prompt)

    def test_custom_system_prompt_is_used_and_validated(self):
        session = ConversationSession(
            self.model, self.tokenizer, system_prompt="You are a concise helpful assistant."
        )
        prompt, _, _ = session._build_prompt("Hello", [])
        self.assertIn("You are a concise helpful assistant.", prompt)
        with self.assertRaises(ValueError):
            ConversationSession(self.model, self.tokenizer, system_prompt=" ")



    def test_native_session_retrieves_old_japanese_keyword_topic(self):
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=2048,
            model_dimension=4, num_heads=2, seed=136,
        )
        session = ConversationSession(model, self.tokenizer, system_prompt="ORIGIN")
        exchanges = [
            ("Pythonのジェネレーターを勉強しています。", "yieldを使うと値を順番に返せます。"),
            ("今日は天気がよかったです。", "散歩日和でしたね。"),
            ("夕食はそばでした。", "温かいそばもおいしいですね。"),
            ("週末は映画を見ました。", "楽しい時間になりましたね。"),
        ]
        for index, (user, assistant) in enumerate(exchanges):
            session.turns.extend([
                {"role": "user", "content": user, "created_at": f"u{index}"},
                {"role": "assistant", "content": assistant, "created_at": f"a{index}"},
            ])
        prompt, _, _ = session._build_prompt(
            "前回のジェネレーターの話をもう少し教えて。", []
        )
        self.assertIn("Pythonのジェネレーターを勉強しています", prompt)
        self.assertGreaterEqual(
            session._last_prompt_metadata["history_turns_retrieved"], 1
        )

    def test_native_session_retrieves_an_older_relevant_exchange(self):
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=2048,
            model_dimension=4, num_heads=2, seed=133,
        )
        session = ConversationSession(
            model, self.tokenizer, system_prompt="ORIGIN",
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
        prompt, _, _ = session._build_prompt(
            "前に話した東京旅行の予算はいくらだった？", []
        )
        self.assertIn("東京旅行の予算は15万円です", prompt)
        self.assertNotIn("今日は天気がいいです", prompt)
        self.assertGreaterEqual(
            session._last_prompt_metadata["history_turns_retrieved"], 1
        )

    def test_native_session_suppresses_old_retrieval_after_topic_switch(self):
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=2048,
            model_dimension=4, num_heads=2, seed=134,
        )
        session = ConversationSession(model, self.tokenizer, system_prompt="ORIGIN")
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
        prompt, _, _ = session._build_prompt(
            "話は変わるけど、Pythonの型ヒントについて教えて。", []
        )
        self.assertNotIn("Pythonの非同期処理について", prompt)
        self.assertTrue(session._last_prompt_metadata["context_retrieval_suppressed"])

    def test_native_session_avoids_superseded_older_budget_exchange(self):
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=2048,
            model_dimension=4, num_heads=2, seed=135,
        )
        session = ConversationSession(model, self.tokenizer, system_prompt="ORIGIN")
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
        prompt, _, _ = session._build_prompt(
            "条件を訂正します。旅行計画の予算は8万円に変更してください。", []
        )
        self.assertIn("旅行計画の予算は15万円で決定しました", prompt)
        self.assertNotIn("旅行計画の予算は20万円です", prompt)
        self.assertEqual(
            session._last_prompt_metadata["latest_slot_history_matches"]["amount"],
            2,
        )

    def test_reply_adds_both_roles_and_persists(self):
        session = ConversationSession(self.model, self.tokenizer, self.history_path)
        result = session.reply(
            "こんにちは", max_new_tokens=3, temperature=0, seed=1,
            stop_sequences=(),
        )
        self.assertTrue(result["answer"])
        self.assertEqual([x["role"] for x in session.turns], ["user", "assistant"])
        restored = ConversationSession(self.model, self.tokenizer, self.history_path)
        self.assertEqual(restored.export_history(), session.export_history())

    def test_next_prompt_contains_previous_turn(self):
        session = ConversationSession(self.model, self.tokenizer, max_history_turns=2)
        session.turns = [
            {"role": "user", "content": "最初の質問", "created_at": "t1"},
            {"role": "assistant", "content": "最初の回答", "created_at": "t2"},
        ]
        result = session.reply(
            "続きの質問", max_new_tokens=1, temperature=0, seed=2,
            stop_sequences=(),
        )
        self.assertIn("最初の質問", result["prompt"])
        self.assertIn("最初の回答", result["prompt"])
        self.assertIn("続きの質問", result["prompt"])

    def test_history_is_bounded_and_prompt_reports_truncation(self):
        session = ConversationSession(self.model, self.tokenizer, max_history_turns=1)
        session.turns = [
            {"role": "user", "content": "古い質問" * 50, "created_at": "t1"},
            {"role": "assistant", "content": "古い回答" * 50, "created_at": "t2"},
        ]
        result = session.reply(
            "新しい質問", max_new_tokens=1, temperature=0, seed=3,
            stop_sequences=(),
        )
        self.assertNotIn("古い質問", result["prompt"])
        self.assertTrue(result["prompt_was_truncated"])

    def test_prompt_budget_drops_optional_context_but_preserves_latest_question(self):
        session = ConversationSession(
            self.model, self.tokenizer, max_history_turns=2, system_prompt="ORIGINです。",
        )
        baseline, _, _ = session._build_prompt("開発環境は？", [])
        baseline_tokens = len(self.tokenizer.encode(baseline))
        session.turns = [
            {"role": "user", "content": "過去の質問" * 100, "created_at": "t1"},
            {"role": "assistant", "content": "過去の回答" * 100, "created_at": "t2"},
        ]
        memories = [{"content": "長い保存済み記憶" * 150}]
        knowledge = [{
            "id": "reference-1",
            "title": "長い参考資料",
            "content": "参考資料の本文" * 150,
        }]
        prompt, trimmed, selected_knowledge = session._build_prompt(
            "開発環境は？", memories, knowledge,
            context_budget=min(self.model.context_size, baseline_tokens + 8),
        )
        self.assertIn("開発環境は？", prompt)
        self.assertLessEqual(
            len(self.tokenizer.encode(prompt)), baseline_tokens + 8
        )
        self.assertTrue(trimmed)
        self.assertTrue(session._last_prompt_metadata["history_trimmed"])
        self.assertTrue(session._last_prompt_metadata["knowledge_trimmed"])
        self.assertTrue(session._last_prompt_metadata["memory_trimmed"])
        self.assertEqual(selected_knowledge, [])
        self.assertEqual(session._last_selected_memories, [])

    def test_prompt_budget_rejects_question_that_cannot_fit(self):
        session = ConversationSession(
            self.model, self.tokenizer, system_prompt="短い指示",
        )
        with self.assertRaisesRegex(ValueError, "latest user message exceeds"):
            session._build_prompt(
                "質問" * 100, [], context_budget=8,
            )

    def test_invalid_utf8_history_is_reported_as_value_error(self):
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_path.write_bytes(b"\xff")
        with self.assertRaisesRegex(ValueError, "could not read conversation history"):
            ConversationSession(self.model, self.tokenizer, self.history_path)

    def test_persisted_history_is_bounded_to_newest_complete_exchanges(self):
        session = ConversationSession(
            self.model, self.tokenizer, self.history_path, max_history_turns=2
        )
        session.record_exchange("質問1", "回答1")
        session.record_exchange("質問2", "回答2")
        session.record_exchange("質問3", "回答3")
        self.assertEqual(
            [turn["content"] for turn in session.export_history()],
            ["質問2", "回答2", "質問3", "回答3"],
        )
        restored = ConversationSession(
            self.model, self.tokenizer, self.history_path, max_history_turns=2
        )
        self.assertEqual(restored.export_history(), session.export_history())

    def test_failed_generation_does_not_leave_an_unpaired_user_turn(self):
        session = ConversationSession(self.model, self.tokenizer, self.history_path)

        def fail_generation(*args, **kwargs):
            raise RuntimeError("simulated generation failure")

        session.model.generate = fail_generation
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            session.reply("保存されない質問", max_new_tokens=1)
        self.assertEqual(session.turns, [])
        self.assertFalse(self.history_path.exists())

    def test_failed_history_save_rolls_back_in_memory_exchange(self):
        from unittest.mock import patch

        session = ConversationSession(self.model, self.tokenizer)
        session.record_exchange("既存質問", "既存回答")
        before = session.export_history()
        with patch.object(session, "_save", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                session.record_exchange("新しい質問", "新しい回答")
        self.assertEqual(session.export_history(), before)

    def test_loaded_history_rejects_incomplete_or_misordered_exchange(self):
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_path.write_text(
            '{"schema_version":1,"turns":['
            '{"role":"assistant","content":"先行回答","created_at":"t1"}]}',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(
            ValueError, "complete user/assistant pairs|expected user"
        ):
            ConversationSession(self.model, self.tokenizer, self.history_path)

    def test_loaded_history_rejects_a_trailing_user_turn(self):
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_path.write_text(
            '{"schema_version":1,"turns":['
            '{"role":"user","content":"未回答の質問","created_at":"t1"}]}',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "complete user/assistant pairs"):
            ConversationSession(self.model, self.tokenizer, self.history_path)

    def test_optional_memory_retrieval_is_included(self):
        store = MemoryStore(Path(self.temp.name) / "memory.json")
        store.add("ORIGINはWindowsで開発する", category="project", tags=["Windows"])
        session = ConversationSession(self.model, self.tokenizer)
        result = session.reply(
            "WindowsのORIGIN", memory_store=store, max_new_tokens=1,
            temperature=0, seed=4, stop_sequences=(),
        )
        self.assertTrue(result["retrieved_memories"])
        self.assertIn("ORIGINはWindowsで開発する", result["prompt"])

    def test_knowledge_retrieval_is_injected_as_reference_context(self):
        knowledge_path = Path(self.temp.name) / "knowledge.jsonl"
        knowledge_path.write_text(
            '{"id":"python-def","title":"Python関数","category":"programming-language",'
            '"language":"python","tags":["Python","関数"],'
            '"content":"Pythonではdefで関数を定義します。",'
            '"source":"ORIGIN test","license":"CC0-1.0","version":1}\n',
            encoding="utf-8",
        )
        knowledge = KnowledgeStore(knowledge_path)
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=1024,
            model_dimension=4, num_heads=2, seed=91,
        )
        session = ConversationSession(model, self.tokenizer)
        result = session.reply(
            "Pythonの関数について", knowledge_store=knowledge,
            max_new_tokens=1, temperature=0, seed=9, stop_sequences=(),
        )
        self.assertTrue(result["retrieved_knowledge"])
        self.assertIn("参考知識", result["prompt"])
        self.assertIn("Pythonではdefで関数を定義します", result["prompt"])


    def test_reasoning_first_auto_mode_skips_lexical_knowledge(self):
        knowledge_path = Path(self.temp.name) / "reasoning-knowledge.jsonl"
        knowledge_path.write_text(
            '{"id":"logic","title":"論理的思考","category":"reasoning",'
            '"language":"ja","tags":["論理","推論"],'
            '"content":"仮説を比較し反例で検証します。",'
            '"source":"ORIGIN test","license":"CC0-1.0","version":1}\n',
            encoding="utf-8",
        )
        knowledge = KnowledgeStore(knowledge_path)
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=1024,
            model_dimension=4, num_heads=2, seed=92,
        )
        session = ConversationSession(model, self.tokenizer)
        result = session.reply(
            "論理的に考察して、複数の仮説を比較し反証してください",
            knowledge_store=knowledge, max_new_tokens=1, temperature=0,
            seed=10, stop_sequences=(),
        )
        self.assertEqual(result["response_mode"], "reasoning")
        self.assertFalse(result["knowledge_retrieval_used"])
        self.assertEqual(result["retrieved_knowledge"], [])
        self.assertIn("まず問題を自分で整理して考えてください", result["prompt"])

    def test_auto_mode_retrieves_for_explicit_reference_question(self):
        knowledge_path = Path(self.temp.name) / "reference-knowledge.jsonl"
        knowledge_path.write_text(
            '{"id":"python-def","title":"Python関数","category":"programming-language",'
            '"language":"python","tags":["Python","関数"],'
            '"content":"Pythonではdefで関数を定義します。",'
            '"source":"ORIGIN test","license":"CC0-1.0","version":1}\n',
            encoding="utf-8",
        )
        knowledge = KnowledgeStore(knowledge_path)
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=1024,
            model_dimension=4, num_heads=2, seed=93,
        )
        session = ConversationSession(model, self.tokenizer)
        result = session.reply(
            "Pythonの関数とは何ですか？", knowledge_store=knowledge,
            max_new_tokens=1, temperature=0, seed=11, stop_sequences=(),
        )
        self.assertEqual(result["response_mode"], "reference")
        self.assertTrue(result["knowledge_retrieval_used"])
        self.assertIn("Pythonではdefで関数を定義します", result["prompt"])

    def test_knowledge_mode_can_be_forced_or_disabled(self):
        knowledge_path = Path(self.temp.name) / "override-knowledge.jsonl"
        knowledge_path.write_text(
            '{"id":"logic","title":"論理","category":"reasoning",'
            '"language":"ja","tags":["論理"],"content":"論理の参考資料です。",'
            '"source":"ORIGIN test","license":"CC0-1.0","version":1}\n',
            encoding="utf-8",
        )
        knowledge = KnowledgeStore(knowledge_path)
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=1024,
            model_dimension=4, num_heads=2, seed=94,
        )
        session = ConversationSession(model, self.tokenizer)
        forced = session.reply(
            "論理的に考察してください", knowledge_store=knowledge,
            knowledge_mode="always", max_new_tokens=1, temperature=0,
            seed=12, stop_sequences=(),
        )
        self.assertTrue(forced["knowledge_retrieval_used"])
        disabled = session.reply(
            "Pythonの関数とは何ですか？", knowledge_store=knowledge,
            knowledge_mode="never", max_new_tokens=1, temperature=0,
            seed=13, stop_sequences=(),
        )
        self.assertFalse(disabled["knowledge_retrieval_used"])
        with self.assertRaises(ValueError):
            session.reply("質問", knowledge_mode="sometimes", max_new_tokens=0)

    def test_byte_bpe_conversation_keeps_generated_text_valid_utf8(self):
        from src.origin.byte_bpe_tokenizer import ByteBPETokenizer

        tokenizer = ByteBPETokenizer(
            ["会話の流れを踏まえて返答してください。こんにちは。ORIGINです。"],
            vocab_size=275,
        )
        model = TransformerLanguageModel(
            tokenizer.vocabulary_size, context_size=96,
            model_dimension=4, num_heads=2, seed=41,
        )
        session = ConversationSession(model, tokenizer)
        result = session.reply(
            "こんにちは", max_new_tokens=24, temperature=0.9,
            seed=13, stop_sequences=(),
        )
        self.assertNotIn(chr(0xFFFD), result["answer"])
        self.assertEqual(
            tokenizer.decode(tokenizer.encode(result["answer"])),
            result["answer"],
        )
        self.assertIn("こんにちは", result["prompt"])
        self.assertTrue(result["minimal_prompt_used"])
        self.assertLessEqual(result["context_tokens"], result["context_capacity"])
        self.assertTrue(result["prompt_was_truncated"] or result["context_tokens"] < 96)

    def test_byte_bpe_reply_emits_incremental_utf8_callbacks(self):
        from src.origin.byte_bpe_tokenizer import ByteBPETokenizer

        tokenizer = ByteBPETokenizer(
            ["会話の流れを踏まえて返答してください。こんにちは。ORIGINです。"],
            vocab_size=275,
        )
        model = TransformerLanguageModel(
            tokenizer.vocabulary_size, context_size=96,
            model_dimension=4, num_heads=2, seed=407,
        )
        session = ConversationSession(model, tokenizer)
        chunks = []
        result = session.reply(
            "こんにちは", max_new_tokens=24, temperature=0.8,
            seed=408, stop_sequences=(), on_token=chunks.append,
        )
        self.assertTrue(chunks)
        self.assertEqual("".join(chunks).strip(), result["answer"])
        self.assertNotIn(chr(0xFFFD), "".join(chunks))

    def test_byte_bpe_stop_sequence_ends_generation_and_is_not_streamed(self):
        from src.origin.byte_bpe_tokenizer import ByteBPETokenizer

        tokenizer = ByteBPETokenizer(
            ["This test includes OKSTOPTAIL and the stop marker."],
            vocab_size=280,
        )
        pieces = tokenizer.generation_byte_pieces
        token_ids = [pieces.index(bytes([byte])) for byte in b"OKSTOPTAIL"]
        model = TransformerLanguageModel(
            tokenizer.vocabulary_size, context_size=96,
            model_dimension=4, num_heads=2, seed=419,
        )
        calls = {"count": 0}

        def next_probability(_context):
            index = calls["count"]
            calls["count"] += 1
            probabilities = [0.0] * tokenizer.vocabulary_size
            probabilities[token_ids[min(index, len(token_ids) - 1)]] = 1.0
            return probabilities

        model.predict_proba = next_probability
        session = ConversationSession(model, tokenizer)
        chunks = []
        result = session.reply(
            "こんにちは", max_new_tokens=20, temperature=0, seed=420,
            stop_sequences=("STOP",), on_token=chunks.append,
        )
        self.assertEqual(result["answer"], "OK")
        self.assertEqual(result["stopped_by"], "STOP")
        self.assertEqual("".join(chunks), "OK")
        self.assertEqual(calls["count"], 6)

    def test_clear_persists_empty_history(self):
        session = ConversationSession(self.model, self.tokenizer, self.history_path)
        session.turns = [{"role": "user", "content": "質問", "created_at": "t"}]
        session.clear()
        restored = ConversationSession(self.model, self.tokenizer, self.history_path)
        self.assertEqual(restored.turns, [])

    def test_generation_controls_reject_unrepresentable_integer_values(self):
        session = ConversationSession(self.model, self.tokenizer)
        invalid_options = (
            {"temperature": 10 ** 500},
            {"repetition_penalty": 10 ** 500},
            {"repetition_window": True},
            {"seed": True},
        )
        for options in invalid_options:
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    session.reply("有効な質問", max_new_tokens=1, **options)


    def test_default_history_retains_one_hundred_complete_exchanges(self):
        session = ConversationSession(self.model, self.tokenizer)
        self.assertEqual(session.max_history_turns, 100)
        session.turns = [
            {
                "role": role,
                "content": f"{'質問' if role == 'user' else '回答'}{index}",
                "created_at": f"t{index}-{role}",
            }
            for index in range(100)
            for role in ("user", "assistant")
        ]
        session.record_exchange("質問100", "回答100")
        self.assertEqual(len(session.export_history()), 200)
        self.assertEqual(session.export_history()[0]["content"], "質問1")
        self.assertEqual(session.export_history()[-2]["content"], "質問100")
        self.assertEqual(session.export_history()[-1]["content"], "回答100")

    def test_invalid_message_and_options_are_rejected(self):
        session = ConversationSession(self.model, self.tokenizer)
        with self.assertRaises(ValueError):
            session.reply(" ")
        with self.assertRaises(ValueError):
            session.reply("質問", max_new_tokens=-1)
        with self.assertRaises(ValueError):
            ConversationSession(self.model, self.tokenizer, max_history_turns=0)


if __name__ == "__main__":
    unittest.main()
