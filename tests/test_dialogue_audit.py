"""Tests for ORIGIN dialogue dataset auditing."""
import tempfile
import unittest
from pathlib import Path

from src.origin.dialogue_audit import audit_dialogues, audit_dialogue_file
from src.origin.dialogue_data import save_dialogue_dataset


class DialogueAuditTests(unittest.TestCase):
    def setUp(self):
        self.dialogue = {"messages": [
            {"role": "user", "content": "日本の首都はどこですか？"},
            {"role": "assistant", "content": "東京です。"},
        ]}

    def test_counts_roles_and_detects_exact_duplicates(self):
        report = audit_dialogues([self.dialogue, self.dialogue])
        self.assertEqual(report["summary"]["dialogues"], 2)
        self.assertEqual(report["summary"]["role_message_counts"]["user"], 2)
        self.assertEqual(report["summary"]["role_message_counts"]["assistant"], 2)
        self.assertEqual(report["duplicates"], [
            {"dialogue_index": 1, "duplicate_of": 0}
        ])

    def test_warns_about_short_assistant_messages(self):
        dialogue = {"messages": [
            {"role": "user", "content": "質問です"},
            {"role": "assistant", "content": "はい"},
        ]}
        report = audit_dialogues([dialogue])
        self.assertIn("assistant_answer_too_short",
                      [warning["code"] for warning in report["warnings"]])

    def test_writes_audit_report(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "dialogues.jsonl"
            output = Path(folder) / "audit" / "report.json"
            save_dialogue_dataset(source, [self.dialogue])
            report = audit_dialogue_file(source, output)
            self.assertTrue(output.exists())
            self.assertEqual(report["summary"]["dialogues"], 1)

    def test_rejects_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            audit_dialogues([self.dialogue], min_assistant_characters=0)


if __name__ == "__main__":
    unittest.main()
