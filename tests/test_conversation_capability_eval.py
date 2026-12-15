"""Checks that capability evaluation dialogues remain outside training data."""
import hashlib
import json
import unittest
from pathlib import Path

from src.origin.dialogue_data import iter_dialogue_dataset


ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "data" / "dialogues" / "natural_conversation_ja.jsonl"
HELD_OUT = ROOT / "data" / "dialogues" / "conversation_capability_eval_ja.jsonl"


class ConversationCapabilityEvaluationTests(unittest.TestCase):
    def test_held_out_set_has_unique_tagged_multi_turn_dialogues(self):
        records = list(iter_dialogue_dataset(HELD_OUT))
        self.assertEqual(len(records), 12)
        self.assertEqual(len({item["group_id"] for item in records}), 12)
        self.assertTrue(all(len(item["messages"]) >= 6 for item in records))
        self.assertTrue(all(len(item["messages"]) % 2 == 0 for item in records))
        self.assertTrue(all(item.get("scenario_tags") for item in records))
        tags = {tag for item in records for tag in item["scenario_tags"]}
        self.assertTrue({
            "topic_switch", "correction_handling", "reference_resolution",
            "clarification", "constraint_tracking", "uncertainty",
            "safety_judgment",
        }.issubset(tags))

    def test_held_out_set_does_not_overlap_training_records(self):
        training = list(iter_dialogue_dataset(TRAINING))
        held_out = list(iter_dialogue_dataset(HELD_OUT))
        training_ids = {item["group_id"] for item in training}
        held_out_ids = {item["group_id"] for item in held_out}
        self.assertFalse(training_ids & held_out_ids)
        fingerprint = lambda item: hashlib.sha256(
            json.dumps(
                item["messages"], ensure_ascii=False, sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        training_fingerprints = {fingerprint(item) for item in training}
        held_out_fingerprints = {fingerprint(item) for item in held_out}
        self.assertFalse(training_fingerprints & held_out_fingerprints)


if __name__ == "__main__":
    unittest.main()
