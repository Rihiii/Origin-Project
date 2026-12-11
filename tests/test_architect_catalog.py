from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from api.architect_catalog import TrustedArchitectTaskCatalog


def task(task_id="python-add"):
    return {
        "id": task_id,
        "language": "python",
        "category": "fundamentals",
        "difficulty": "easy",
        "task_type": "implementation",
        "prompt": "Implement add(a, b) returning the sum.",
        "starter_code": "def add(a, b):\n    pass\n",
        "tests": (
            "import unittest\n"
            "from candidate import add\n"
            "class AddTests(unittest.TestCase):\n"
            "    def test_positive(self): self.assertEqual(add(2, 3), 5)\n"
        ),
    }


class TrustedArchitectTaskCatalogTests(unittest.TestCase):
    def write_catalog(self, directory, records):
        path = Path(directory) / "tasks.jsonl"
        path.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )
        return path

    def test_loads_tasks_and_does_not_expose_test_harness_in_listing(self):
        with tempfile.TemporaryDirectory() as directory:
            catalog = TrustedArchitectTaskCatalog(self.write_catalog(directory, [task()]))
            listed = catalog.list_public()
            self.assertEqual(listed[0]["id"], "python-add")
            self.assertNotIn("tests", listed[0])
            self.assertEqual(catalog.get("python-add")["tests"], task()["tests"])

    def test_provider_keeps_host_tests_and_adds_user_instruction_only_to_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            catalog = TrustedArchitectTaskCatalog(self.write_catalog(directory, [task()]))
            provider = catalog.provider("python-add")
            result = provider("also handle negative values", language="python", history=[])
            self.assertIn("negative values", result["prompt"])
            self.assertEqual(result["tests"], task()["tests"])

    def test_provider_rejects_language_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            catalog = TrustedArchitectTaskCatalog(self.write_catalog(directory, [task()]))
            with self.assertRaises(ValueError):
                catalog.provider("python-add")("code", language="cpp", history=[])

    def test_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_catalog(directory, [task(), task()])
            with self.assertRaisesRegex(ValueError, "duplicate task id"):
                TrustedArchitectTaskCatalog(path)

    def test_missing_catalog_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                TrustedArchitectTaskCatalog(Path(directory) / "missing.jsonl")


if __name__ == "__main__":
    unittest.main()
