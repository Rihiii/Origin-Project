"""Tests for the quality-filtered Japanese OASST2 multi-turn importer."""
import json
import tempfile
import unittest
from pathlib import Path

from examples.prepare_oasst2_multiturn_ja import prepare_oasst2_multiturn


def convo(prompt, suffix, *, roles=None, japanese=True):
    turns = [
        {"from": "human", "value": prompt},
        {"from": "gpt", "value": f"{suffix}について説明します。"},
        {"from": "human", "value": "もう少し具体的な例を教えてください。"},
        {"from": "gpt", "value": "具体例を挙げると、実際の場面で理解しやすくなります。"},
    ]
    if roles:
        for item, role in zip(turns, roles):
            item["from"] = role
    if not japanese:
        turns[1]["value"] = "Here is an English response."
    return {"conversations": turns}


class OASST2ImporterTests(unittest.TestCase):
    def test_filters_and_deduplicates_multi_turn_chat_paths(self):
        rows = [
            convo("日本語で質問その一について詳しく教えてください。", "仕組み"),
            convo("日本語で質問その一について詳しく教えてください。", "別の回答"),
            convo("日本語で質問その二について詳しく教えてください。", "考え方"),
            convo("日本語で質問その三について詳しく教えてください。", "方法"),
            convo("日本語で質問その四について詳しく教えてください。", "結果"),
            convo("日本語で質問その五について詳しく教えてください。", "例"),
            {"conversations": [
                {"from": "human", "value": "一回だけの質問です。"},
                {"from": "gpt", "value": "一回だけの回答です。"},
            ]},
            convo("日本語の質問に対する回答を教えてください。", "English", japanese=False),
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "oasst.jsonl"
            manifest_path = Path(directory) / "manifest.json"
            report = prepare_oasst2_multiturn(
                rows, output, manifest_path, dataset_revision="a" * 40,
                max_dialogues=10, minimum_dialogues=4, seed=7,
            )
            records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(records), 5)
            self.assertEqual(report["counts"]["repeated_initial_prompts_removed"], 1)
            self.assertEqual(report["counts"]["rows_rejected"], 2)
            self.assertTrue(all(len(record["messages"]) == 4 for record in records))
            self.assertTrue(all(record["messages"][-1]["role"] == "assistant" for record in records))
            self.assertEqual(json.loads(manifest_path.read_text(encoding="utf-8"))["source"]["license"], "Apache-2.0")

    def test_rejects_small_or_unpinned_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "immutable commit SHA"):
                prepare_oasst2_multiturn(
                    [convo("日本語の質問その一をここに書きます。", "回答")],
                    Path(directory) / "out.jsonl", Path(directory) / "manifest.json",
                    dataset_revision="main", max_dialogues=5, minimum_dialogues=1,
                )
            with self.assertRaisesRegex(ValueError, "at least 2 required"):
                prepare_oasst2_multiturn(
                    [convo("日本語の質問その一をここに書きます。", "回答")],
                    Path(directory) / "out.jsonl", Path(directory) / "manifest.json",
                    dataset_revision="b" * 40, max_dialogues=5, minimum_dialogues=2,
                )


if __name__ == "__main__":
    unittest.main()
