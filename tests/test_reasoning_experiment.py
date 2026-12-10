"""Tests for controlled baseline/candidate reasoning experiments."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from examples import compare_origin_reasoning as experiment


class FakeTokenizer:
    def encode(self, text):
        return list(text.encode("utf-8"))


class FakeModel:
    context_size = 10000


class ReasoningExperimentTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [
            {"id": "one", "prompt": "What is 1 + 1?", "category": "mathematics", "difficulty": "easy"},
            {"id": "two", "prompt": "What is 2 + 2?", "category": "mathematics", "difficulty": "easy"},
        ]

    def test_solver_uses_stable_per_task_seed_and_strips_prompt(self):
        seeds = []
        def generate(model, tokenizer, prompt, **kwargs):
            seeds.append(kwargs["seed"])
            yield prompt
            yield "2"
        with patch.object(experiment, "load_torch_checkpoint", return_value=(FakeModel(), FakeTokenizer())), patch.object(experiment, "iter_generate_torch_text", side_effect=generate):
            solver = experiment._checkpoint_solver(
                "fake.pt", self.tasks, device="cpu", max_new_tokens=8, seed=17
            )
            self.assertEqual(solver({"id": "one", "prompt": "What is 1 + 1?", "category": "mathematics", "difficulty": "easy"}), "2")
            self.assertEqual(solver({"id": "two", "prompt": "What is 2 + 2?", "category": "mathematics", "difficulty": "easy"}), "2")
        self.assertEqual(seeds, [17, 18])

    def test_solver_rejects_prompt_exceeding_context(self):
        class SmallModel:
            context_size = 2
        with patch.object(experiment, "load_torch_checkpoint", return_value=(SmallModel(), FakeTokenizer())):
            solver = experiment._checkpoint_solver(
                "fake.pt", self.tasks, device="cpu", max_new_tokens=8, seed=0
            )
            with self.assertRaisesRegex(ValueError, "context size"):
                solver({"id": "one", "prompt": "too long", "category": "mathematics", "difficulty": "easy"})

    def test_cli_writes_comparison_and_gate_reports(self):
        def generate(model, tokenizer, prompt, **kwargs):
            yield prompt
            yield model.answer
        class ModelWithAnswer(FakeModel):
            def __init__(self, answer):
                self.answer = answer
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / "baseline.pt"
            candidate = root / "candidate.pt"
            baseline.write_bytes(b"baseline")
            candidate.write_bytes(b"candidate")
            def load(path, device):
                return ModelWithAnswer("wrong" if str(path) == str(baseline) else "2"), FakeTokenizer()
            with patch.object(experiment, "load_torch_checkpoint", side_effect=load), patch.object(experiment, "iter_generate_torch_text", side_effect=generate):
                result = experiment.main([
                    "--baseline", str(baseline), "--candidate", str(candidate),
                    "--tasks", str(self._write_tasks(root)),
                    "--minimum-tasks", "1", "--minimum-improvement", "0.1",
                    "--output-dir", str(root / "reports"),
                ])
            self.assertEqual(result, 0)
            self.assertTrue((root / "reports" / "baseline.json").is_file())
            self.assertTrue((root / "reports" / "candidate.json").is_file())
            self.assertTrue((root / "reports" / "experiment.json").is_file())

    def _write_tasks(self, root):
        import json
        path = root / "tasks.jsonl"
        path.write_text("\\n".join(json.dumps({
            **task, "expected_answer": "2" if task["id"] == "one" else "4"
        }) for task in self.tasks) + "\\n", encoding="utf-8")
        return path


if __name__ == "__main__":
    unittest.main()
