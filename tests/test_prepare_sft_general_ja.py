"""Tests for licensed Japanese SFT ingestion and provenance gates."""
import json, tempfile, unittest
from pathlib import Path
from examples.prepare_sft_general_ja import prepare_sft_general_ja

def make_row(record_id, *, quality_score=4, license_name="Apache-2.0", all_checks=True):
    return {
        "id": record_id, "language": "ja",
        "messages": [{"role": "user", "content": f"質問{record_id}"}, {"role": "assistant", "content": f"回答{record_id}。"}],
        "quality_scores": {"language_naturalness": quality_score, "safety_compliance": 5},
        "quality_checks": {key: all_checks for key in (
            "two_turn_chat", "per_message_japanese_ratio", "exact_deduplication",
            "near_duplicate_prompt_simhash", "template_repetition_screen", "safety_recency_screen"
        )},
        "provenance": {"source_dataset": "llm-jp/magpie-sft-v1.0", "source_license": license_name, "source_record_id": record_id},
    }

class PrepareSFTGeneralJATests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.source, self.curated = root / "source.jsonl", root / "curated.jsonl"
        self.output, self.manifest = root / "combined.jsonl", root / "manifest.json"
        self.multiturn = root / "oasst.jsonl"

    def test_keeps_only_rows_passing_quality_and_provenance_gates(self):
        rows = [make_row("good-1"), make_row("good-2", quality_score=5),
                make_row("low-score", quality_score=3),
                make_row("wrong-license", license_name="CC-BY-NC-4.0"),
                make_row("failed-check", all_checks=False)]
        self.source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        curated = {"group_id": "curated-1", "messages": [
            {"role": "user", "content": "今日はどう？"}, {"role": "assistant", "content": "元気だよ。"},
            {"role": "user", "content": "よかった。"}, {"role": "assistant", "content": "ありがとう。"}]}
        self.curated.write_text(json.dumps(curated, ensure_ascii=False) + "\n", encoding="utf-8")
        multi = {"group_id": "oasst2-test-1", "messages": [
            {"role": "user", "content": "この仕組みをもう少し詳しく教えてください。"},
            {"role": "assistant", "content": "順番に説明します。まず入力を確認します。"},
            {"role": "user", "content": "次に何を確認しますか？"},
            {"role": "assistant", "content": "最後に結果と条件が一致するか確認します。"},
        ]}
        self.multiturn.write_text(json.dumps(multi, ensure_ascii=False) + "\\n", encoding="utf-8")
        report = prepare_sft_general_ja(
            self.source, self.curated, self.output, self.manifest,
            multiturn_path=self.multiturn, minimum_records=2, maximum_records=5,
        )
        self.assertEqual(report["counts"]["source_records_selected"], 2)
        self.assertEqual(report["counts"]["source_records_rejected"], 3)
        self.assertEqual(report["counts"]["curated_multiturn_dialogues_added"], 1)
        self.assertEqual(report["counts"]["oasst2_multiturn_dialogues_added"], 1)
        saved = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(saved), 4)
        self.assertTrue(any(item.get("group_id") == "curated-1" for item in saved))
        self.assertTrue(any(item.get("group_id") == "oasst2-test-1" for item in saved))
        self.assertEqual(json.loads(self.manifest.read_text(encoding="utf-8"))["source"]["license"], "Apache-2.0")

    def test_rejects_source_with_too_few_approved_examples(self):
        self.source.write_text(json.dumps(make_row("low", quality_score=2), ensure_ascii=False) + "\n", encoding="utf-8")
        curated = {"group_id": "curated-1", "messages": [
            {"role": "user", "content": "こんにちは"}, {"role": "assistant", "content": "こんにちは。"}]}
        self.curated.write_text(json.dumps(curated, ensure_ascii=False) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "at least 2 required"):
            prepare_sft_general_ja(self.source, self.curated, self.output, self.manifest, minimum_records=2, maximum_records=5)

if __name__ == "__main__":
    unittest.main()
