"""Integrity and language-contract tests for Architect's cross-language task corpus."""
import json
import unittest
from collections import Counter
from pathlib import Path

from src.origin.code_tasks import validate_code_tasks
from src.origin.architect_benchmark import _architect_project_files
from src.origin.polyglot_runner import validate_polyglot_project

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "architect_tasks" / "polyglot_source.jsonl"
EXPECTED_LANGUAGES = {"python", "java", "csharp", "cpp"}


class ArchitectPolyglotCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = [
            json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.tasks = validate_code_tasks(cls.raw)
        cls.raw_by_id = {row["id"]: row for row in cls.raw}

    def test_corpus_has_eight_tasks_per_supported_language(self):
        counts = Counter(task["language"] for task in self.tasks)
        self.assertEqual(set(counts), EXPECTED_LANGUAGES)
        self.assertEqual(dict(counts), {
            "python": 8, "java": 8, "csharp": 8, "cpp": 8,
        })

    def test_ids_and_prompts_are_unique_and_references_exist(self):
        ids = [task["id"] for task in self.tasks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(self.raw), len(self.tasks))
        for task in self.tasks:
            raw = self.raw_by_id[task["id"]]
            self.assertIsInstance(raw.get("reference_solution"), str)
            self.assertTrue(raw["reference_solution"].strip())
            self.assertTrue(task["tests"].strip())
            self.assertEqual(
                raw.get("provenance", {}).get("review_status"),
                "draft_requires_human_review",
            )

    def test_every_reference_project_obeys_its_language_and_harness_contract(self):
        for task in self.tasks:
            with self.subTest(task=task["id"]):
                raw = self.raw_by_id[task["id"]]
                files = _architect_project_files(task, raw["reference_solution"])
                normalized = validate_polyglot_project(task["language"], files)
                self.assertIn("__origin_tests__/", next(
                    path for path in normalized if path.startswith("__origin_tests__/")
                ))

    def test_five_new_semantic_skills_are_present_for_each_language(self):
        for language in EXPECTED_LANGUAGES:
            ids = {task["id"] for task in self.tasks if task["language"] == language}
            for skill in (
                "clamp-bounds", "ascii-palindrome", "merge-sorted-unique",
                "first-unique-character", "balanced-brackets",
            ):
                self.assertIn(f"{language}-{skill}", ids)


if __name__ == "__main__":
    unittest.main()
