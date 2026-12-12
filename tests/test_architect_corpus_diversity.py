"""Tests for the Architect corpus structural diversity diagnostic."""
import json
import tempfile
import unittest
from pathlib import Path

from examples.analyze_architect_corpus_diversity import analyze_corpus


class ArchitectCorpusDiversityTests(unittest.TestCase):
    def test_detects_reused_core_answers_after_known_openers(self):
        rows = [
            {
                "metadata": {"id": "a", "topic_id": "topic-a"},
                "messages": [
                    {"role": "user", "content": "質問A"},
                    {"role": "assistant", "content": "結論から説明します。共通の回答です。"},
                ],
            },
            {
                "metadata": {"id": "b", "topic_id": "topic-a"},
                "messages": [
                    {"role": "user", "content": "質問B"},
                    {"role": "assistant", "content": "まず基本を押さえます。共通の回答です。"},
                ],
            },
            {
                "metadata": {"id": "c", "topic_id": "topic-b"},
                "messages": [
                    {"role": "user", "content": "質問C"},
                    {"role": "assistant", "content": "別の回答です。"},
                ],
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            report = analyze_corpus(path)

        self.assertEqual(report["dialogues"], 3)
        self.assertEqual(report["topics"], 2)
        self.assertEqual(report["unique_prompts"], 3)
        self.assertEqual(report["unique_full_responses"], 3)
        self.assertEqual(report["unique_core_responses_after_known_openers"], 2)
        self.assertAlmostEqual(report["core_response_reuse_ratio"], 1 / 3, places=6)
        self.assertEqual(report["repeated_core_response_groups"], 1)
        self.assertFalse(report["automatic_quality_approval"])
        self.assertFalse(report["production_deployment_allowed"])
        self.assertTrue(report["human_review_required"])

    def test_does_not_strip_unknown_openers(self):
        row = {
            "metadata": {"id": "a", "topic_id": "topic-a"},
            "messages": [
                {"role": "user", "content": "質問"},
                {"role": "assistant", "content": "独自の導入。回答本文。"},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            report = analyze_corpus(path)
        self.assertEqual(report["unique_core_responses_after_known_openers"], 1)
        self.assertEqual(report["recognized_template_openers"]["(no recognized opener)"], 1)


if __name__ == "__main__":
    unittest.main()
