from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from examples.audit_architect_experimental_corpus import audit_corpus
from examples.evaluate_origin_torch_dialogues import (
    evaluate_checkpoint, _generation_health, _reference_character_similarity,
)
from examples.train_origin_torch_sft import _bounded_sample_stream
from src.origin.dialogue_data import iter_dialogue_samples, ROLE_PREFIX


class ExperimentalCorpusAuditTests(unittest.TestCase):
    def _record(self, record_id="seed-1"):
        return {
            "messages": [
                {"role": "system", "content": "You are ORIGIN Architect."},
                {"role": "user", "content": "Explain a queue."},
                {"role": "assistant", "content": "A queue is a FIFO data structure."},
            ],
            "metadata": {
                "id": record_id,
                "topic_id": "cs-queue",
                "category": "computer-science",
                "source": "derived_from_origin_foundational_knowledge",
                "license": "CC0-1.0",
                "generation": "template_augmented_original",
                "review_status": "synthetic_draft_requires_human_review",
            },
        }

    def test_audit_marks_valid_seed_as_experimental_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "seed.jsonl"
            path.write_text(json.dumps(self._record()) + "\n", encoding="utf-8")
            report = audit_corpus(path)
        self.assertTrue(report["ready_for_experimental_training"])
        self.assertEqual(report["training_classification"], "experimental_only")
        self.assertTrue(report["human_review_required"])
        self.assertFalse(report["automatic_quality_approval"])
        self.assertFalse(report["production_deployment_allowed"])

    def test_audit_rejects_changed_review_status(self):
        record = self._record()
        record["metadata"]["review_status"] = "reviewed"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "seed.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            report = audit_corpus(path)
        self.assertFalse(report["ready_for_experimental_training"])
        self.assertTrue(any("unexpected_review_status" in item for item in report["errors"]))

    def test_audit_rejects_duplicate_ids(self):
        rows = [self._record("same"), self._record("same")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "seed.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            report = audit_corpus(path)
        self.assertFalse(report["ready_for_experimental_training"])
        self.assertTrue(any("duplicate_id" in item for item in report["errors"]))


class BoundedTrainingSampleTests(unittest.TestCase):
    def test_reservoir_sampling_is_bounded_and_reproducible(self):
        first = _bounded_sample_stream((( [i], i) for i in range(1000)), 25, 42)
        second = _bounded_sample_stream((( [i], i) for i in range(1000)), 25, 42)
        self.assertEqual(len(first), 25)
        self.assertEqual(first, second)
        self.assertGreater(max(target for _, target in first), 100)

    def test_non_positive_limit_is_rejected(self):
        with self.assertRaises(ValueError):
            _bounded_sample_stream(iter([([1], 1)]), 0, 42)


class GenerationCollapseHeuristicTests(unittest.TestCase):
    def test_repeated_character_output_is_flagged(self):
        result = _generation_health([
            {"generated_answer": "確認確認確認確認確認"},
            {"generated_answer": "確認確認確認確認確認"},
        ])
        self.assertEqual(result["status"], "collapsed")
        self.assertTrue(result["warnings"])

    def test_varied_text_is_not_flagged_as_obvious_collapse(self):
        result = _generation_health([
            {"generated_answer": "Pythonのキューは先入先出のデータ構造です。"},
            {"generated_answer": "イベントを受け取り、独立した処理を実行します。"},
        ])
        self.assertEqual(result["status"], "not_obviously_collapsed")


class ExperimentalGenerationDiagnosticTests(unittest.TestCase):
    def test_reference_similarity_is_character_surface_overlap_only(self):
        self.assertEqual(_reference_character_similarity("日本語", "日本語"), 1.0)
        self.assertLess(_reference_character_similarity("日本語", "Python"), 1.0)

    def test_report_compares_greedy_and_sampling_without_quality_approval(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "candidate.pt"
            checkpoint.write_bytes(b"test-checkpoint")
            split = root / "test.jsonl"
            dialogue = {
                "messages": [
                    {"role": "system", "content": "You are ORIGIN Architect."},
                    {"role": "user", "content": "Explain a stack."},
                    {"role": "assistant", "content": "A stack is LIFO."},
                ]
            }
            split.write_text(json.dumps(dialogue) + "\n", encoding="utf-8")
            output = root / "report.json"
            calls = []

            def loader(path, device):
                return object(), object()

            def generator(model, tokenizer, prompt, **kwargs):
                self.assertIn("Explain a stack.", prompt)
                calls.append(kwargs)
                if kwargs["top_k"] == 1:
                    self.assertEqual(kwargs["temperature"], 0.0)
                    yield "greedy output"
                else:
                    self.assertEqual(kwargs["temperature"], 0.7)
                    self.assertEqual(kwargs["top_k"], 40)
                    yield "sampled output"

            report = evaluate_checkpoint(
                checkpoint, split, output,
                model_loader=loader, text_generator=generator,
            )
            saved = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(report["checkpoint_sha256"], saved["checkpoint_sha256"])
        self.assertEqual(report["prompts_evaluated"], 1)
        self.assertEqual(report["examples"][0]["generated_answer"], "greedy output")
        self.assertEqual(report["sampling_examples"][0]["generated_answer"], "sampled output")
        self.assertEqual(len(calls), 2)
        self.assertEqual(report["evaluation_classification"], "experimental_diagnostic_only")
        self.assertTrue(report["human_review_required"])
        self.assertFalse(report["automatic_quality_approval"])
        self.assertFalse(report["production_ready"])
        self.assertIsNone(report["semantic_quality_score"])
        self.assertTrue(report["candidate_not_obviously_collapsed"])
        self.assertIn("reference_similarity_diagnostic", report)
        self.assertGreaterEqual(report["reference_similarity_diagnostic"]["greedy_mean"], 0.0)
        self.assertLessEqual(report["reference_similarity_diagnostic"]["greedy_mean"], 1.0)

    def test_prompt_count_is_bounded(self):
        with self.assertRaises(ValueError):
            evaluate_checkpoint("missing.pt", "missing.jsonl", "out.json", max_prompts=33)


class DialogueFormattingRegressionTests(unittest.TestCase):
    class RecordingTokenizer:
        eos_token_id = 99

        def __init__(self):
            self.encoded = []

        def add_special_tokens(self, tokens):
            self.special_tokens = list(tokens)

        def encode(self, text):
            self.encoded.append(text)
            return [1]

    def test_non_assistant_messages_use_real_newline_not_literal_backslash_n(self):
        tokenizer = self.RecordingTokenizer()
        dialogue = {"messages": [
            {"role": "user", "content": "質問です"},
            {"role": "assistant", "content": "回答です"},
        ]}
        list(iter_dialogue_samples(tokenizer, [dialogue], context_size=8))
        self.assertIn("質問です" + "\n", tokenizer.encoded)
        self.assertNotIn("質問です" + "\\" + "n", tokenizer.encoded)

    def test_training_role_prefixes_match_prompt_formatter(self):
        self.assertEqual(ROLE_PREFIX["user"], "### ユーザー:" + "\n")
        self.assertEqual(ROLE_PREFIX["assistant"], "### ORIGIN:" + "\n")


if __name__ == "__main__":
    unittest.main()
