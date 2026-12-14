import unittest

from src.origin.architect_model_generation import (
    create_model_backed_revision_generation_pipeline,
)


class FakeTokenizer:
    vocabulary_size = 32

    def encode(self, text):
        return list(text)


class FakeModel:
    vocabulary_size = 32
    context_size = 4096


class ModelBackedRevisionGenerationTests(unittest.TestCase):
    def setUp(self):
        self.candidate = {
            "candidate_id": "candidate-1",
            "is_verified": False,
            "automatic_execution": False,
            "automatic_knowledge_promotion": False,
            "proposal_status": "proposed_unverified",
            "hypothesis": "Correct the boundary handling",
            "validation_cases": [
                {
                    "language": "python",
                    "case_id": "case-positive",
                    "evaluation_split": "principle_revision_validation",
                    "polarity": "positive",
                },
                {
                    "language": "python",
                    "case_id": "case-negative",
                    "evaluation_split": "principle_revision_validation",
                    "polarity": "negative",
                },
            ],
        }

    def test_generates_bound_specification_and_unverified_source(self):
        calls = []

        def generator(model, tokenizer, prompt, **kwargs):
            calls.append((prompt, kwargs))
            if "SPECIFICATION" in prompt:
                output = {
                    "candidate_id": "candidate-1",
                    "language": "python",
                    "objective": ["Fix boundary handling"],
                    "affected_files": ["src/example.py"],
                    "target_symbols": ["solve"],
                    "preconditions": ["Input is a sequence"],
                    "postconditions": ["Boundary values are handled"],
                    "constraints": ["Preserve public API"],
                    "validation_case_ids": ["case-positive", "case-negative"],
                    "unresolved_assumptions": [],
                }
            else:
                output = {"files": {"src/example.py": "def solve(items):\n    return len(items)\n"}}
            import json
            return prompt + json.dumps(output)

        pipeline = create_model_backed_revision_generation_pipeline(
            FakeModel(), FakeTokenizer(), generator=generator
        )
        result = pipeline(self.candidate, "python")

        self.assertEqual(result["candidate_id"], "candidate-1")
        self.assertEqual(result["pipeline_status"], "generated_unverified")
        self.assertFalse(result["execution_authorized"])
        self.assertFalse(result["automatic_knowledge_promotion"])
        self.assertEqual(result["artifact"]["implementation_files"]["src/example.py"].splitlines()[0], "def solve(items):")
        self.assertEqual(
            result["artifact"]["specification_sha256"],
            result["specification"]["specification_sha256"],
        )
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(call[1]["temperature"] == 0.0 for call in calls))

    def test_rejects_proposals_without_explicit_unverified_status(self):
        candidate = dict(self.candidate)
        candidate.pop("proposal_status")
        pipeline = create_model_backed_revision_generation_pipeline(
            FakeModel(), FakeTokenizer(), generator=lambda *args, **kwargs: "{}"
        )
        with self.assertRaisesRegex(ValueError, "must explicitly be a proposed_unverified"):
            pipeline(candidate, "python")

    def test_rejects_invalid_json_without_repairing_model_output(self):
        def generator(model, tokenizer, prompt, **kwargs):
            return prompt + "Here is the answer: {}"

        pipeline = create_model_backed_revision_generation_pipeline(
            FakeModel(), FakeTokenizer(), generator=generator
        )
        with self.assertRaisesRegex(ValueError, "strict JSON"):
            pipeline(self.candidate, "python")

    def test_rejects_case_binding_mismatch(self):
        def generator(model, tokenizer, prompt, **kwargs):
            import json
            if "SPECIFICATION" in prompt:
                return prompt + json.dumps({
                    "candidate_id": "candidate-1",
                    "language": "python",
                    "objective": ["Fix"],
                    "affected_files": ["src/example.py"],
                    "target_symbols": ["solve"],
                    "preconditions": ["Input"],
                    "postconditions": ["Output"],
                    "constraints": ["Keep API"],
                    "validation_case_ids": ["case-positive"],
                    "unresolved_assumptions": [],
                })
            return prompt + json.dumps({"files": {"src/example.py": "def solve(): pass"}})

        pipeline = create_model_backed_revision_generation_pipeline(
            FakeModel(), FakeTokenizer(), generator=generator
        )
        with self.assertRaisesRegex(ValueError, "do not match"):
            pipeline(self.candidate, "python")

    def test_rejects_unsafe_generated_paths(self):
        def generator(model, tokenizer, prompt, **kwargs):
            import json
            if "SPECIFICATION" in prompt:
                return prompt + json.dumps({
                    "candidate_id": "candidate-1",
                    "language": "python",
                    "objective": ["Fix"],
                    "affected_files": ["src/example.py"],
                    "target_symbols": ["solve"],
                    "preconditions": ["Input"],
                    "postconditions": ["Output"],
                    "constraints": ["Keep API"],
                    "validation_case_ids": ["case-positive", "case-negative"],
                    "unresolved_assumptions": [],
                })
            return prompt + json.dumps({"files": {"../escape.py": "pass"}})

        pipeline = create_model_backed_revision_generation_pipeline(
            FakeModel(), FakeTokenizer(), generator=generator
        )
        with self.assertRaisesRegex(ValueError, "project root"):
            pipeline(self.candidate, "python")

    def test_rejects_prompt_larger_than_context(self):
        class SmallModel(FakeModel):
            context_size = 8

        pipeline = create_model_backed_revision_generation_pipeline(
            SmallModel(), FakeTokenizer(), generator=lambda *args, **kwargs: "{}"
        )
        with self.assertRaisesRegex(ValueError, "context window"):
            pipeline(self.candidate, "python")


    def _generator_for_files(self, files):
        import json

        def generator(model, tokenizer, prompt, **kwargs):
            if "SPECIFICATION" in prompt:
                return prompt + json.dumps({
                    "candidate_id": "candidate-1",
                    "language": "python",
                    "objective": ["Fix boundary handling"],
                    "affected_files": ["src/example.py"],
                    "target_symbols": ["solve"],
                    "preconditions": ["Input is a sequence"],
                    "postconditions": ["Boundary values are handled"],
                    "constraints": ["Preserve public API"],
                    "validation_case_ids": ["case-positive", "case-negative"],
                    "unresolved_assumptions": [],
                })
            return prompt + json.dumps({"files": files})

        return generator

    def test_rejects_noncanonical_paths(self):
        for unsafe_path in ("src//example.py", "src/./example.py", "C:/temp/example.py"):
            with self.subTest(path=unsafe_path):
                pipeline = create_model_backed_revision_generation_pipeline(
                    FakeModel(), FakeTokenizer(),
                    generator=self._generator_for_files({unsafe_path: "pass"}),
                )
                with self.assertRaisesRegex(ValueError, "project root"):
                    pipeline(self.candidate, "python")

    def test_rejects_case_insensitive_path_collisions(self):
        pipeline = create_model_backed_revision_generation_pipeline(
            FakeModel(), FakeTokenizer(),
            generator=self._generator_for_files({
                "src/Example.py": "pass",
                "src/example.py": "pass",
            }),
        )
        with self.assertRaisesRegex(ValueError, "case-insensitive"):
            pipeline(self.candidate, "python")

    def test_rejects_oversized_single_source_file(self):
        pipeline = create_model_backed_revision_generation_pipeline(
            FakeModel(), FakeTokenizer(),
            generator=self._generator_for_files({"src/example.py": "x" * 128_001}),
        )
        with self.assertRaisesRegex(ValueError, "max_file_bytes"):
            pipeline(self.candidate, "python")

    def test_specification_must_explicitly_bind_candidate_id_and_language(self):
        for field in ("candidate_id", "language"):
            def generator(model, tokenizer, prompt, **kwargs):
                import json
                if "SPECIFICATION" in prompt:
                    output = {
                        "candidate_id": "candidate-1",
                        "language": "python",
                        "objective": ["Fix"],
                        "affected_files": ["src/example.py"],
                        "target_symbols": ["solve"],
                        "preconditions": ["Input"],
                        "postconditions": ["Output"],
                        "constraints": ["Keep API"],
                        "validation_case_ids": ["case-positive", "case-negative"],
                        "unresolved_assumptions": [],
                    }
                    output.pop(field)
                    return prompt + json.dumps(output)
                return prompt + json.dumps({"files": {"src/example.py": "def solve(): pass"}})

            pipeline = create_model_backed_revision_generation_pipeline(
                FakeModel(), FakeTokenizer(), generator=generator
            )
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "explicitly return"):
                    pipeline(self.candidate, "python")

    def test_generated_paths_must_match_specification_exactly(self):
        for generated_paths in (
            {"src/other.py": "def solve(): pass"},
            {
                "src/example.py": "def solve(): pass",
                "src/extra.py": "def extra(): pass",
            },
        ):
            pipeline = create_model_backed_revision_generation_pipeline(
                FakeModel(), FakeTokenizer(),
                generator=self._generator_for_files(generated_paths),
            )
            with self.subTest(paths=sorted(generated_paths)):
                with self.assertRaisesRegex(ValueError, "exactly match the specification"):
                    pipeline(self.candidate, "python")

    def test_specification_rejects_unsafe_affected_file_paths(self):
        import json

        for path in (
            "../escape.py",
            ".github/workflows/unsafe.py",
            "src\\unsafe.py",
            "src/" + chr(0) + "unsafe.py",
        ):
            def generator(model, tokenizer, prompt, **kwargs):
                if "SPECIFICATION" in prompt:
                    output = {
                        "candidate_id": "candidate-1",
                        "language": "python",
                        "objective": ["Fix"],
                        "affected_files": [path],
                        "target_symbols": ["solve"],
                        "preconditions": ["Input"],
                        "postconditions": ["Output"],
                        "constraints": ["Keep API"],
                        "validation_case_ids": ["case-positive", "case-negative"],
                        "unresolved_assumptions": [],
                    }
                else:
                    output = {"files": {path: "def solve(): pass"}}
                return prompt + json.dumps(output)

            pipeline = create_model_backed_revision_generation_pipeline(
                FakeModel(), FakeTokenizer(), generator=generator
            )
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    pipeline(self.candidate, "python")

    def test_rejects_more_than_twenty_validation_cases(self):
        candidate = dict(self.candidate)
        candidate["validation_cases"] = self.candidate["validation_cases"] * 11
        pipeline = create_model_backed_revision_generation_pipeline(
            FakeModel(), FakeTokenizer(), generator=lambda *args, **kwargs: "{}"
        )
        with self.assertRaisesRegex(ValueError, "20 validation cases"):
            pipeline(candidate, "python")

    def test_rejects_duplicate_validation_case_ids(self):
        candidate = dict(self.candidate)
        candidate["validation_cases"] = [
            dict(self.candidate["validation_cases"][0]),
            dict(self.candidate["validation_cases"][0]),
        ]
        pipeline = create_model_backed_revision_generation_pipeline(
            FakeModel(), FakeTokenizer(), generator=lambda *args, **kwargs: "{}"
        )
        with self.assertRaisesRegex(ValueError, "unique"):
            pipeline(candidate, "python")


    def test_rejects_reserved_repository_directories(self):
        for unsafe_path in (".git/config.py", ".github/workflows/inject.py", "__ORIGIN_TESTS__/test.py"):
            with self.subTest(path=unsafe_path):
                pipeline = create_model_backed_revision_generation_pipeline(
                    FakeModel(), FakeTokenizer(),
                    generator=self._generator_for_files({unsafe_path: "pass"}),
                )
                with self.assertRaises(ValueError):
                    pipeline(self.candidate, "python")

    def test_rejects_nul_bytes_in_generated_source(self):
        pipeline = create_model_backed_revision_generation_pipeline(
            FakeModel(), FakeTokenizer(),
            generator=self._generator_for_files({"src/example.py": "pass\x00"}),
        )
        with self.assertRaisesRegex(ValueError, "NUL"):
            pipeline(self.candidate, "python")


if __name__ == "__main__":
    unittest.main()
