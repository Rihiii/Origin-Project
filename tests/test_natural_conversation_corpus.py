"""Quality gates for the initial natural Japanese conversation corpus."""
import hashlib
import json
import unittest
from pathlib import Path

from src.origin.dialogue_data import iter_dialogue_dataset


ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "dialogues" / "natural_conversation_ja.jsonl"


class NaturalConversationCorpusTests(unittest.TestCase):
    def test_corpus_has_unique_multiturn_dialogues(self):
        records = list(iter_dialogue_dataset(CORPUS))
        self.assertGreaterEqual(len(records), 100)
        digests = {
            hashlib.sha256(json.dumps(item["messages"], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            for item in records
        }
        self.assertEqual(len(digests), len(records))
        self.assertEqual(len({item['group_id'] for item in records}), len(records))
        self.assertGreater(len({message['content'] for item in records for message in item['messages'] if message['role'] == 'assistant'}), 100)
        self.assertTrue(all(len(item["messages"]) >= 6 for item in records))
        self.assertTrue(all(item["messages"][-1]["role"] == "assistant" for item in records))

    def test_corpus_covers_distinct_conversation_behaviors(self):
        records = list(iter_dialogue_dataset(CORPUS))
        transcript = "\n".join(
            message["content"] for item in records for message in item["messages"]
        )
        for expected in ("訂正", "確認", "休", "短く", "前提", "ありがとう", "エラー", "API", "先生", "久しぶり"):
            with self.subTest(expected=expected):
                self.assertIn(expected, transcript)


if __name__ == "__main__":
    unittest.main()
