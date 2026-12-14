"""Tests for dialogue context-window coverage diagnostics."""
import unittest

from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.context_analysis import (
    analyze_dialogue_context_coverage,
    analyze_dialogue_context_coverage_streaming,
)
from src.origin.dialogue_data import END_TURN_TEXT, ROLE_PREFIX


class ContextAnalysisTests(unittest.TestCase):
    def setUp(self):
        corpus = [
            ROLE_PREFIX["user"] + "短い質問です。長い質問です。" * 8,
            ROLE_PREFIX["assistant"] + "回答です。" * 5 + END_TURN_TEXT,
        ]
        self.tokenizer = ByteBPETokenizer(corpus, vocab_size=300)
        self.tokenizer.add_special_tokens([END_TURN_TEXT])
        self.dialogues = [
            {"messages": [
                {"role": "user", "content": "短い質問です。"},
                {"role": "assistant", "content": "回答です。"},
            ]},
            {"messages": [
                {"role": "user", "content": "長い質問です。" * 8},
                {"role": "assistant", "content": "長い回答です。"},
            ]},
        ]

    def test_large_context_keeps_latest_prompts_visible(self):
        report = analyze_dialogue_context_coverage(
            self.tokenizer, self.dialogues, context_size=1000
        )
        coverage = report["latest_user_prompt_coverage"]
        self.assertEqual(coverage["fully_visible_rate"], 1.0)
        self.assertEqual(coverage["truncated_turns"], 0)

    def test_small_context_reports_prompt_truncation(self):
        report = analyze_dialogue_context_coverage(
            self.tokenizer, self.dialogues, context_size=4
        )
        coverage = report["latest_user_prompt_coverage"]
        self.assertLess(coverage["token_weighted_rate"], 1.0)
        self.assertEqual(coverage["truncated_turns"], 2)
        self.assertGreater(report["latest_user_prompt_tokens"]["p95"], 4)

    def test_streaming_report_matches_list_report_exactly(self):
        for context_size in (4, 1000):
            expected = analyze_dialogue_context_coverage(
                self.tokenizer, self.dialogues, context_size
            )
            actual = analyze_dialogue_context_coverage_streaming(
                self.tokenizer, iter(self.dialogues), context_size
            )
            self.assertEqual(actual, expected)

    def test_streaming_report_uses_disk_percentiles_for_many_turns(self):
        dialogues = [
            {"messages": [
                {"role": "user", "content": "prompt " * (index + 1)},
                {"role": "assistant", "content": "answer"},
            ]}
            for index in range(250)
        ]
        expected = analyze_dialogue_context_coverage(
            self.tokenizer, dialogues, context_size=64
        )
        actual = analyze_dialogue_context_coverage_streaming(
            self.tokenizer, iter(dialogues), context_size=64
        )
        self.assertEqual(actual, expected)

    def test_rejects_invalid_context_size(self):
        with self.assertRaises(ValueError):
            analyze_dialogue_context_coverage(self.tokenizer, self.dialogues, 0)


if __name__ == "__main__":
    unittest.main()
