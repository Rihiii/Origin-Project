"""Integrity tests for the frozen reasoning validation and test datasets."""
import unittest

from src.origin.reasoning_benchmark import load_reasoning_tasks


class ReasoningTaskDatasetTests(unittest.TestCase):
    def test_validation_and_test_sets_are_balanced_and_disjoint(self):
        validation = load_reasoning_tasks("data/reasoning_tasks/validation.jsonl")
        test = load_reasoning_tasks("data/reasoning_tasks/test.jsonl")
        self.assertEqual(len(validation), 30)
        self.assertEqual(len(test), 30)
        validation_ids = {row["id"] for row in validation}
        test_ids = {row["id"] for row in test}
        validation_prompts = {row["prompt"].casefold().strip() for row in validation}
        test_prompts = {row["prompt"].casefold().strip() for row in test}
        self.assertFalse(validation_ids & test_ids)
        self.assertFalse(validation_prompts & test_prompts)
        for dataset in (validation, test):
            self.assertEqual(
                {row["category"] for row in dataset},
                {"mathematics", "logic", "constraints", "planning", "multi_step"},
            )
            self.assertEqual(
                {row["difficulty"] for row in dataset},
                {"easy", "medium", "hard"},
            )

    def test_all_task_ids_are_namespaced_by_split(self):
        validation = load_reasoning_tasks("data/reasoning_tasks/validation.jsonl")
        test = load_reasoning_tasks("data/reasoning_tasks/test.jsonl")
        self.assertTrue(all(row["id"].startswith(("math-", "logic-", "constraints-", "planning-", "multi-", "test-")) for row in validation))
        self.assertTrue(all(row["id"].startswith("test-") for row in test))


if __name__ == "__main__":
    unittest.main()
