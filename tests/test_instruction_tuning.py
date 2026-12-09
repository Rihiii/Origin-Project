"""Tests for ORIGIN instruction tuning."""
import unittest

from src.origin import (
    CharacterTokenizer, TransformerLanguageModel, create_instruction_samples,
    evaluate_instruction_model, format_instruction_prompt,
    generate_instruction_response, train_instructions,
)


class InstructionTuningTests(unittest.TestCase):
    def setUp(self):
        self.examples = [
            {"instruction": "あいさつして", "output": "こんにちは"},
            {"question": "色は？", "answer": "青です"},
        ]
        corpus = [
            format_instruction_prompt(item.get("instruction", item.get("question")),
                                      item.get("input", ""))
            + item.get("output", item.get("answer", ""))
            for item in self.examples
        ]
        self.tokenizer = CharacterTokenizer(corpus)
        self.model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=8,
            model_dimension=4, num_heads=2, seed=35,
        )

    def test_samples_train_answer_tokens_only_and_use_fixed_context(self):
        samples = create_instruction_samples(self.tokenizer, self.examples, 8)
        expected = sum(len(self.tokenizer.encode(item.get("output", item.get("answer"))))
                       for item in self.examples)
        self.assertEqual(len(samples), expected)
        self.assertTrue(all(len(context) == 8 for context, _ in samples))
        self.assertTrue(all(0 <= target < self.tokenizer.vocabulary_size
                            for _, target in samples))

    def test_prompt_format_includes_optional_input(self):
        prompt = format_instruction_prompt("要約して", "本文")
        self.assertIn("### 指示:", prompt)
        self.assertIn("### 入力:", prompt)
        self.assertTrue(prompt.endswith("### 回答:\n"))

    def test_training_updates_and_reports_answer_sample_count(self):
        before = self.model.evaluate_loss(
            create_instruction_samples(self.tokenizer, self.examples, 8)
        )
        result = train_instructions(
            self.model, self.tokenizer, self.examples,
            epochs=2, batch_size=4, optimizer="adam",
        )
        after = self.model.evaluate_loss(
            create_instruction_samples(self.tokenizer, self.examples, 8)
        )
        self.assertEqual(result["training_samples"], len(
            create_instruction_samples(self.tokenizer, self.examples, 8)
        ))
        self.assertTrue(result["answer_tokens_only"])
        self.assertTrue(all(isinstance(loss, float) for loss in result["history"]))
        self.assertLess(after, before)

    def test_generation_returns_answer_separately(self):
        result = generate_instruction_response(
            self.model, self.tokenizer, "あいさつして",
            max_new_tokens=3, temperature=0, seed=4,
        )
        self.assertTrue(result["generated_text"].startswith(result["prompt"]))
        self.assertEqual(
            result["generated_text"][len(result["prompt"]):], result["answer"]
        )

    def test_evaluation_reports_teacher_forced_metrics(self):
        result = evaluate_instruction_model(self.model, self.tokenizer, self.examples)
        self.assertEqual(result["samples"], len(
            create_instruction_samples(self.tokenizer, self.examples, 8)
        ))
        self.assertEqual(result["metric_scope"], "teacher_forced_next_token")

    def test_rejects_empty_or_invalid_examples(self):
        with self.assertRaises(ValueError):
            create_instruction_samples(self.tokenizer, [], 8)
        with self.assertRaises(ValueError):
            create_instruction_samples(
                self.tokenizer, [{"instruction": "質問", "output": ""}], 8
            )
        with self.assertRaises(ValueError):
            format_instruction_prompt(" ")

if __name__ == "__main__":
    unittest.main()
