"""Integrity tests for the generated Architect foundation dialogue corpus."""
import json
import unittest
from pathlib import Path

from src.origin.dialogue_data import validate_dialogues

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_PATH = ROOT / "knowledge" / "base_ja.jsonl"
DATASET_PATH = ROOT / "data" / "dialogues" / "architect_foundation_ja.jsonl"
MANIFEST_PATH = ROOT / "data" / "dialogues" / "architect_foundation_manifest.json"


class ArchitectFoundationCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.knowledge = [
            json.loads(line) for line in KNOWLEDGE_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.rows = [
            json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    def test_corpus_has_more_than_one_thousand_dialogues(self):
        self.assertGreaterEqual(len(self.rows), 1000)
        self.assertEqual(len(self.rows), self.manifest["dialogues"])

    def test_every_topic_has_twelve_unique_examples(self):
        topic_counts = {}
        ids = set()
        questions = set()
        for row in self.rows:
            metadata = row["metadata"]
            self.assertNotIn(metadata["id"], ids)
            ids.add(metadata["id"])
            self.assertEqual(metadata["review_status"], "synthetic_draft_requires_human_review")
            self.assertEqual(metadata["license"], "CC0-1.0")
            user = row["messages"][1]["content"]
            self.assertNotIn(user, questions)
            questions.add(user)
            topic_counts[metadata["topic_id"]] = topic_counts.get(metadata["topic_id"], 0) + 1
        self.assertEqual(len(topic_counts), self.manifest["topics"])
        self.assertEqual(set(topic_counts.values()), {12})

    def test_dialogues_are_valid_and_source_topics_exist(self):
        topic_ids = {item["id"] for item in self.knowledge}
        for row in self.rows:
            self.assertIn(row["metadata"]["topic_id"], topic_ids)
            normalized = validate_dialogues([row])[0]
            self.assertEqual([m["role"] for m in normalized["messages"]], ["system", "user", "assistant"])

    def test_dataset_is_explicitly_not_approved_for_weight_training(self):
        self.assertFalse(self.manifest["approved_for_weight_training"])
        self.assertEqual(
            self.manifest["review_status"],
            "synthetic_draft_requires_human_review",
        )


if __name__ == "__main__":
    unittest.main()
