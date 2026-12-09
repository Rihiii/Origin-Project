"""Tests for the end-to-end leakage-aware dialogue workflow."""
import tempfile
import unittest
from pathlib import Path

from src.origin.dialogue_data import save_dialogue_dataset
from src.origin.dialogue_data import ROLE_PREFIX
from src.origin.dialogue_workflow import _build_training_texts, train_dialogue_file


class DialogueWorkflowTests(unittest.TestCase):
    def test_tokenizer_corpus_matches_training_message_boundaries(self):
        dialogues = [{"messages": [
            {"role": "system", "content": "規則"},
            {"role": "user", "content": "質問"},
            {"role": "assistant", "content": "回答"},
        ]}]
        self.assertEqual(
            _build_training_texts(dialogues),
            [
                ROLE_PREFIX["system"] + "規則\n",
                ROLE_PREFIX["user"] + "質問\n",
                ROLE_PREFIX["assistant"] + "回答",
            ],
        )

    def test_train_file_fits_tokenizer_on_train_and_saves_checkpoint(self):
        records = [
            {"messages": [
                {"role": "user", "content": f"質問の内容です。識別番号は{index}。"},
                {"role": "assistant", "content": f"回答の内容です。識別番号は{index}。"},
            ]}
            for index in range(15)
        ]
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / "dialogues.jsonl"
            checkpoint = Path(folder) / "model.json"
            save_dialogue_dataset(dataset, records)
            report = train_dialogue_file(
                dataset, checkpoint, seed=11, vocab_size=300,
                context_size=48, model_dimension=8, num_heads=2,
                num_layers=1, epochs=1, batch_size=4,
            )
            self.assertTrue(checkpoint.exists())
            self.assertEqual(report["tokenizer_fit_split"], "train")
            self.assertEqual(sum(report["split_counts"].values()), 15)
            self.assertGreater(report["training"]["test_target_tokens"], 0)

    def test_requires_three_dialogues(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / "dialogues.jsonl"
            save_dialogue_dataset(dataset, [
                {"messages": [
                    {"role": "user", "content": "質問です。"},
                    {"role": "assistant", "content": "回答です。"},
                ]}
            ])
            with self.assertRaises(ValueError):
                train_dialogue_file(dataset, Path(folder) / "model.json")


if __name__ == "__main__":
    unittest.main()
