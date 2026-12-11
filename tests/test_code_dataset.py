"""Tests for Origin Architect code dataset preparation and leakage audits."""
import json
import tempfile
import unittest
from pathlib import Path

from src.origin.code_dataset import (
    audit_code_task_splits,
    load_source_code_tasks,
    export_architect_dialogue_splits,
    prepare_code_task_splits,
)
from src.origin.dialogue_data import load_dialogue_dataset
from src.origin.code_tasks import evaluate_code_tasks


class CodeDatasetPreparationTests(unittest.TestCase):
    def _task(self, task_id, prompt):
        return {
            "id": task_id,
            "language": "python",
            "prompt": prompt,
            "starter_code": "def solve():\n    pass\n",
            "reference_solution": "def solve():\n    return 1\n",
            "tests": (
                "class CandidateTests(unittest.TestCase):\n"
                "    def test_result(self):\n"
                "        self.assertEqual(candidate.solve(), 1)\n"
            ),
            "category": "fundamentals",
            "difficulty": "easy",
            "task_type": "implementation",
            "provenance": {
                "source": "originally_authored",
                "license": "project_internal",
                "authoring_method": "human",
                "review_status": "reviewed",
            },
        }

    def test_prepare_creates_deterministic_leakage_free_splits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.jsonl"
            tasks = [self._task(f"task-{index}", f"Implement operation {index}.") for index in range(10)]
            source.write_text("".join(json.dumps(task) + "\n" for task in tasks), encoding="utf-8")
            output = root / "splits"
            report = prepare_code_task_splits(source, output, seed=7)
            self.assertFalse(report["errors"])
            self.assertTrue(report["ready_for_training_review"])
            self.assertEqual(sum(item["tasks"] for item in report["splits"].values()), 10)
            first = {name: (output / f"{name}.jsonl").read_text(encoding="utf-8") for name in ("train", "validation", "test")}
            prepare_code_task_splits(source, output, seed=7)
            second = {name: (output / f"{name}.jsonl").read_text(encoding="utf-8") for name in first}
            self.assertEqual(first, second)
            export_report = export_architect_dialogue_splits(output, root / "sft")
            self.assertTrue(export_report["training_safety"]["approved"])
            self.assertEqual(len(load_dialogue_dataset(root / "sft" / "train.jsonl")), 8)

    def test_all_reference_solutions_pass_their_unit_tests(self):
        repository_root = Path(__file__).resolve().parents[1]
        records = load_source_code_tasks(repository_root / "data/architect_tasks/source.jsonl")
        solutions = {record["id"]: record["reference_solution"] for record in records}
        report = evaluate_code_tasks(records, solutions)
        self.assertEqual(report["summary"]["passed"], len(records), report["results"])
        self.assertEqual(report["summary"]["pass_rate"], 1.0)

    def test_duplicate_content_with_different_ids_is_removed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.jsonl"
            tasks = [
                self._task("same-a", "Implement identical operation."),
                self._task("same-b", "Implement identical operation."),
                self._task("other-a", "Implement operation A."),
                self._task("other-b", "Implement operation B."),
            ]
            source.write_text("".join(json.dumps(task) + "\n" for task in tasks), encoding="utf-8")
            report = prepare_code_task_splits(source, root / "splits")
            self.assertEqual(report["source_tasks"], 4)
            self.assertEqual(report["duplicates_removed"], 1)
            self.assertEqual(sum(item["tasks"] for item in report["splits"].values()), 3)

    def test_audit_warns_when_provenance_is_unreviewed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.jsonl"
            tasks = [self._task(f"task-{index}", f"Implement operation {index}.") for index in range(3)]
            tasks[0]["provenance"]["review_status"] = "unreviewed"
            source.write_text("".join(json.dumps(task) + "\n" for task in tasks), encoding="utf-8")
            report = prepare_code_task_splits(source, root / "splits")
            self.assertFalse(report["ready_for_training_review"])
            self.assertTrue(any("contains_tasks_not_marked_reviewed" in warning for warning in report["warnings"]))

    def test_export_refuses_unreviewed_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.jsonl"
            tasks = [self._task(f"task-{index}", f"Implement operation {index}.") for index in range(3)]
            tasks[0]["provenance"]["review_status"] = "draft"
            source.write_text("".join(json.dumps(task) + "\n" for task in tasks), encoding="utf-8")
            prepare_code_task_splits(source, root / "splits")
            with self.assertRaisesRegex(ValueError, "not approved for training"):
                export_architect_dialogue_splits(root / "splits", root / "sft")

    def test_rejects_invalid_reference_solution_syntax(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.jsonl"
            tasks = [self._task(f"task-{index}", f"Implement operation {index}.") for index in range(3)]
            tasks[0]["reference_solution"] = "def broken(:\n    pass"
            source.write_text("".join(json.dumps(task) + "\n" for task in tasks), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid Python syntax"):
                prepare_code_task_splits(source, root / "splits")

    def test_polyglot_seed_dataset_contains_all_languages_as_unreviewed_drafts(self):
        repository_root = Path(__file__).resolve().parents[1]
        records = load_source_code_tasks(repository_root / "data/architect_tasks/polyglot_source.jsonl")
        self.assertEqual(len(records), 32)
        self.assertEqual({item["language"] for item in records}, {"python", "java", "csharp", "cpp"})
        self.assertTrue(all(item["provenance"]["review_status"] == "draft_requires_human_review" for item in records))
        self.assertEqual(sum(item["category"] == "multi_file" for item in records), 4)

    def test_multilingual_seed_splits_are_created_but_training_export_is_blocked(self):
        repository_root = Path(__file__).resolve().parents[1]
        source = repository_root / "data/architect_tasks/polyglot_source.jsonl"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = prepare_code_task_splits(source, root / "splits", seed=42)
            self.assertEqual(report["source_tasks"], 32)
            self.assertFalse(report["ready_for_training_review"])
            self.assertTrue(any("not_reviewed" in warning for warning in report["warnings"]))
            with self.assertRaisesRegex(ValueError, "not approved for training"):
                export_architect_dialogue_splits(root / "splits", root / "sft")

    def test_java_csharp_cpp_tasks_are_accepted_for_multilingual_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.jsonl"
            records = []
            for language, code in (
                ("Java", "public class Calculator {}"),
                ("C#", "public static class Calculator {}"),
                ("C++", "int add(int a, int b) { return a + b; }"),
            ):
                task = self._task("task-" + language, "Implement an example.")
                task["language"] = language
                task["starter_code"] = code
                task["reference_solution"] = code
                records.append(task)
            source.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
            loaded = load_source_code_tasks(source)
            self.assertEqual([item["language"] for item in loaded], ["java", "csharp", "cpp"])

    def test_non_python_reference_solutions_are_preserved_for_compiler_review(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.jsonl"
            task = self._task("java-task", "Implement a Java calculator.")
            task["language"] = "java"
            task["starter_code"] = "public class Calculator { }"
            task["reference_solution"] = "public class Calculator { public static int add(int a, int b) { return a + b; } }"
            source.write_text(json.dumps(task) + "\n", encoding="utf-8")
            loaded = load_source_code_tasks(source)
            self.assertEqual(loaded[0]["language"], "java")
            self.assertIn("public class Calculator", loaded[0]["reference_solution"])

    def test_duplicate_ids_are_rejected_in_source_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.jsonl"
            tasks = [self._task("duplicate", "First task."), self._task("duplicate", "Second task.")]
            source.write_text("".join(json.dumps(task) + "\n" for task in tasks), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate task id"):
                prepare_code_task_splits(source, root / "splits")

    def test_audit_detects_cross_split_leakage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = self._task("repeated", "Implement repeated operation.")
            for split in ("train", "validation", "test"):
                (root / f"{split}.jsonl").write_text(json.dumps(task) + "\n", encoding="utf-8")
            report = audit_code_task_splits(root)
            self.assertTrue(any(item.startswith("cross_split_exact_duplicates") for item in report["errors"]))


if __name__ == "__main__":
    unittest.main()
