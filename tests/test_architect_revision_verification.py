"""Tests for the explicit Architect principle-revision adapter coordinator."""
import hashlib
import unittest

from src.origin.architect_revision_verification import (
    create_manifest_revision_task_materializer,
    create_principle_revision_candidate_provider,
    create_revision_artifact_builder,
    create_revision_generation_pipeline,
    create_revision_specification_builder,
    create_polyglot_revision_adapter,
    run_principle_revision_verification,
    run_architect_revision_feedback_loop,
    run_architect_revision_feedback_iterations
)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def candidate():
    return {
        "candidate_id": "candidate-001",
        "proposal_status": "proposed_unverified",
        "is_verified": False,
        "automatic_execution": False,
        "automatic_knowledge_promotion": False,
        "validation_cases": [
            {"case_id": "py-positive", "language": "python", "polarity": "positive",
             "evaluation_split": "principle_revision_validation",
             "definition_status": "requires_fresh_host_test_definition"},
            {"case_id": "py-negative", "language": "python", "polarity": "negative",
             "evaluation_split": "principle_revision_validation",
             "definition_status": "requires_fresh_host_test_definition"},
        ],
    }


def adapter_result(status="supports", task_set="fixed"):
    return {
        "status": status,
        "task_set_sha256": digest(task_set),
        "result_digest": digest(status + task_set),
    }


class ArchitectRevisionVerificationTests(unittest.TestCase):
    def test_evaluation_budget_is_checked_before_any_adapter_runs(self):
        calls = []
        def adapter(_candidate, _case):
            calls.append(True)
            return adapter_result()
        with self.assertRaisesRegex(ValueError, "planned evaluation count"):
            run_principle_revision_verification(
                [candidate()], {"host-A": adapter, "host-B": adapter}, max_evaluations=3
            )
        self.assertEqual(calls, [])

    def test_candidate_case_and_evaluator_limits_fail_closed(self):
        item = candidate()
        item["validation_cases"] = item["validation_cases"] * 11
        with self.assertRaisesRegex(ValueError, "validation cases per candidate"):
            run_principle_revision_verification([item], {})
        with self.assertRaisesRegex(ValueError, "configured evaluators"):
            run_principle_revision_verification(
                [candidate()],
                {f"host-{index}": (lambda *_: adapter_result()) for index in range(11)},
            )

    def test_feedback_iterations_enforces_initial_candidate_budget(self):
        with self.assertRaisesRegex(ValueError, "initial candidates"):
            run_architect_revision_feedback_iterations(
                [candidate(), dict(candidate(), candidate_id="candidate-002")],
                lambda *_: {}, {}, lambda *_: [], max_total_candidates=1,
            )

    def test_candidate_provider_discovers_only_challenged_principles(self):
        class Lessons:
            def propose_principle_challenges(self, *, max_tasks):
                self.limit = max_tasks
                return [
                    {"challenge_id": "challenge-supported"},
                    {"challenge_id": "challenge-counterexample"},
                ]

        class Reviews:
            def assess(self, challenge_id):
                return {"decision": "challenged" if challenge_id.endswith("counterexample") else "supported_provisionally"}

            def propose_principle_revisions(self, challenge_id):
                item = candidate()
                item["candidate_id"] = "revision-from-evidence"
                item["challenge_id"] = challenge_id
                return [item]

        lessons, reviews = Lessons(), Reviews()
        provider = create_principle_revision_candidate_provider(lessons, reviews)
        result = provider({"id": "task"}, {"status": "accepted"})
        self.assertEqual(lessons.limit, 8)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["challenge_id"], "challenge-counterexample")
        self.assertFalse(result[0]["is_verified"])
        self.assertFalse(result[0]["automatic_execution"])
        self.assertFalse(result[0]["automatic_knowledge_promotion"])

    def test_candidate_provider_bounds_candidates_and_rejects_invalid_proposals(self):
        class Lessons:
            def propose_principle_challenges(self, *, max_tasks):
                return [{"challenge_id": "challenge"}]

        class Reviews:
            def assess(self, challenge_id):
                return {"decision": "challenged"}

            def propose_principle_revisions(self, challenge_id):
                items = []
                for index in range(4):
                    item = candidate()
                    item["candidate_id"] = f"revision-{index}"
                    items.append(item)
                return items

        provider = create_principle_revision_candidate_provider(
            Lessons(), Reviews(), max_candidates=2
        )
        self.assertEqual(len(provider({}, {})), 2)

        class InvalidReviews(Reviews):
            def propose_principle_revisions(self, challenge_id):
                item = candidate()
                item["automatic_execution"] = True
                return [item]

        invalid = create_principle_revision_candidate_provider(Lessons(), InvalidReviews())
        with self.assertRaisesRegex(ValueError, "automatic execution"):
            invalid({}, {})

    def test_two_configured_adapters_support_all_cases_provisionally(self):
        def host_a(_candidate, _case):
            return adapter_result()
        def host_b(_candidate, _case):
            return adapter_result()
        report = run_principle_revision_verification(
            [candidate()], {"trusted-host-A": host_a, "trusted-host-B": host_b}
        )
        self.assertEqual(report["evaluation_count"], 4)
        self.assertEqual(report["comparison"]["ranked_candidates"][0]["decision"], "supported_provisionally")
        self.assertEqual({row["evaluator_id"] for row in report["evaluations"]},
                         {"trusted-host-A", "trusted-host-B"})
        self.assertTrue(all(row["evaluation_source"] == "host_independent" for row in report["evaluations"]))
        self.assertFalse(report["is_verified"])
        self.assertFalse(report["automatic_knowledge_promotion"])

    def test_one_counterexample_rejects_candidate_even_with_other_support(self):
        def host_a(_candidate, case):
            return adapter_result("counterexample_found" if case["case_id"] == "py-negative" else "supports")
        def host_b(_candidate, _case):
            return adapter_result()
        report = run_principle_revision_verification(
            [candidate()], {"host-A": host_a, "host-B": host_b}
        )
        self.assertEqual(report["comparison"]["ranked_candidates"][0]["decision"], "rejected_counterexample")

    def test_missing_adapters_fail_closed_as_insufficient_evidence(self):
        report = run_principle_revision_verification([candidate()], {})
        self.assertEqual(report["evaluation_count"], 0)
        self.assertEqual(report["comparison"]["ranked_candidates"][0]["decision"], "insufficient_evidence")

    def test_adapter_timeout_is_reported_and_not_counted_as_support(self):
        def timed_out(_candidate, _case):
            raise TimeoutError()
        report = run_principle_revision_verification([candidate()], {"host-A": timed_out})
        self.assertEqual(report["adapter_error_count"], 2)
        self.assertTrue(all(row["error"] == "adapter_timeout" for row in report["adapter_errors"]))
        self.assertEqual(report["comparison"]["ranked_candidates"][0]["decision"], "insufficient_evidence")

    def test_adapter_cannot_override_coordinator_bound_evaluator_identity(self):
        def adapter(_candidate, _case):
            return adapter_result() | {"evaluator_id": "spoofed", "candidate_id": "other"}
        report = run_principle_revision_verification([candidate()], {"configured-host": adapter})
        self.assertEqual({row["evaluator_id"] for row in report["evaluations"]}, {"configured-host"})
        self.assertEqual({row["candidate_id"] for row in report["evaluations"]}, {"candidate-001"})

    def test_invalid_adapter_digest_is_discarded(self):
        def adapter(_candidate, _case):
            return {"status": "supports", "task_set_sha256": "not-a-digest",
                    "result_digest": digest("result")}
        report = run_principle_revision_verification([candidate()], {"host-A": adapter})
        self.assertEqual(report["evaluation_count"], 0)
        self.assertEqual(report["adapter_error_count"], 2)
        self.assertEqual(report["comparison"]["ranked_candidates"][0]["decision"], "insufficient_evidence")

    def test_non_text_adapter_status_is_rejected_without_crashing(self):
        def adapter(_candidate, _case):
            return {"status": [], "task_set_sha256": digest("set"),
                    "result_digest": digest("result")}
        report = run_principle_revision_verification([candidate()], {"host-A": adapter})
        self.assertEqual(report["evaluation_count"], 0)
        self.assertEqual(report["adapter_error_count"], 2)

    def test_different_task_sets_are_not_combined(self):
        def host_a(_candidate, _case):
            return adapter_result(task_set="set-A")
        def host_b(_candidate, _case):
            return adapter_result(task_set="set-B")
        report = run_principle_revision_verification(
            [candidate()], {"host-A": host_a, "host-B": host_b}
        )
        self.assertEqual(report["comparison"]["ranked_candidates"][0]["decision"], "incomparable_task_sets")

    def test_rejects_verified_or_auto_promoting_candidate(self):
        item = candidate()
        item["is_verified"] = True
        with self.assertRaisesRegex(ValueError, "unverified"):
            run_principle_revision_verification([item], {})
        item = candidate()
        item["automatic_execution"] = True
        with self.assertRaisesRegex(ValueError, "automatic execution"):
            run_principle_revision_verification([item], {})
        item = candidate()
        item["automatic_knowledge_promotion"] = True
        with self.assertRaisesRegex(ValueError, "promotion"):
            run_principle_revision_verification([item], {})

    def test_rejects_wrong_evaluation_split_before_adapter_execution(self):
        item = candidate()
        item["validation_cases"][0]["evaluation_split"] = "test"
        called = []
        def adapter(_candidate, _case):
            called.append(True)
            return adapter_result()
        with self.assertRaisesRegex(ValueError, "principle_revision_validation"):
            run_principle_revision_verification([item], {"host-A": adapter})
        self.assertEqual(called, [])



    def test_polyglot_adapter_materializes_and_dispatches_all_four_languages(self):
        contracts = {
            "python": ("solution.py", "pass\n", "__origin_tests__/test_project.py", "import unittest\nclass T(unittest.TestCase):\n def test_ok(self): self.assertTrue(True)\n"),
            "java": ("Main.java", "class Main {}\n", "__origin_tests__/OriginTests.java", "class OriginTests { public static void main(String[] args) {} }\n"),
            "csharp": ("Program.cs", "class Program {}\n", "__origin_tests__/OriginTests.cs", "class OriginTests { static void Main() {} }\n"),
            "cpp": ("main.cpp", "int main(){return 0;}\n", "__origin_tests__/origin_tests.cpp", "int main(){return 0;}\n"),
        }
        calls = []
        def materializer(_candidate, case):
            source_path, source, test_path, test_source = contracts[case["language"]]
            return {"files": {source_path: source, test_path: test_source}}
        def fake_evaluator(language, files, *, timeout_seconds):
            calls.append((language, timeout_seconds, tuple(sorted(files))))
            return {"passed": True, "status": "passed", "return_code": 0, "stdout": "ok", "stderr": ""}
        adapter = create_polyglot_revision_adapter(materializer, evaluator=fake_evaluator)
        for language in ("python", "java", "csharp", "cpp"):
            case = {"language": language, "case_id": language + "-case",
                    "polarity": "positive", "evaluation_split": "principle_revision_validation"}
            result = adapter(candidate(), case)
            self.assertEqual(result["status"], "supports")
            self.assertEqual(len(result["task_set_sha256"]), 64)
            self.assertEqual(len(result["result_digest"]), 64)
        self.assertEqual({item[0] for item in calls}, {"python", "java", "csharp", "cpp"})

    def test_polyglot_build_or_test_failure_is_inconclusive_by_default(self):
        def materializer(_candidate, _case):
            return {"files": {"solution.py": "pass\n",
                              "__origin_tests__/test_project.py": "import unittest\nclass T(unittest.TestCase): pass\n"}}
        def failed_evaluator(_language, _files, *, timeout_seconds):
            return {"passed": False, "status": "compile_or_test_failed",
                    "return_code": 1, "stdout": "", "stderr": "failed"}
        adapter = create_polyglot_revision_adapter(materializer, evaluator=failed_evaluator)
        result = adapter(candidate(), {"language": "python", "case_id": "case",
                                       "polarity": "negative",
                                       "evaluation_split": "principle_revision_validation"})
        self.assertEqual(result["status"], "inconclusive")

    def test_polyglot_counterexample_requires_explicit_trusted_classifier(self):
        def materializer(_candidate, _case):
            return {"files": {"solution.py": "pass\n",
                              "__origin_tests__/test_project.py": "import unittest\nclass T(unittest.TestCase): pass\n"}}
        def failed_evaluator(_language, _files, *, timeout_seconds):
            return {"passed": False, "status": "compile_or_test_failed",
                    "return_code": 1, "stdout": "", "stderr": "failed"}
        adapter = create_polyglot_revision_adapter(
            materializer, evaluator=failed_evaluator,
            result_classifier=lambda _result: "counterexample_found",
        )
        result = adapter(candidate(), {"language": "python", "case_id": "case",
                                       "polarity": "negative",
                                       "evaluation_split": "principle_revision_validation"})
        self.assertEqual(result["status"], "counterexample_found")


    def test_polyglot_adapter_rejects_invalid_case_before_materialization(self):
        called = []
        def materializer(_candidate, _case):
            called.append(True)
            raise AssertionError("must not materialize an invalid case")
        adapter = create_polyglot_revision_adapter(materializer, evaluator=lambda *_a, **_k: {})
        invalid = {"language": "python", "case_id": "case",
                   "polarity": "positive", "evaluation_split": "test"}
        with self.assertRaisesRegex(ValueError, "principle_revision_validation"):
            adapter(candidate(), invalid)
        self.assertEqual(called, [])

    def test_task_set_digest_is_independent_of_candidate_implementation(self):
        def materializer(item, _case):
            return {"files": {
                "solution.py": item["implementation"],
                "__origin_tests__/test_project.py":
                    "import unittest\nclass T(unittest.TestCase):\n def test_ok(self): self.assertTrue(True)\n",
            }}
        def evaluator(_language, _files, *, timeout_seconds):
            return {"passed": True, "status": "passed", "return_code": 0,
                    "stdout": "same", "stderr": ""}
        adapter = create_polyglot_revision_adapter(materializer, evaluator=evaluator)
        case = {"language": "python", "case_id": "same-case", "polarity": "positive",
                "evaluation_split": "principle_revision_validation"}
        first = adapter({"implementation": "value = 1\n"}, case)
        second = adapter({"implementation": "value = 2\n"}, case)
        self.assertEqual(first["task_set_sha256"], second["task_set_sha256"])


    def test_manifest_materializer_uses_trusted_tests_not_candidate_tests(self):
        test_path = "__origin_tests__/test_project.py"
        trusted_test = "import unittest\nclass T(unittest.TestCase):\n def test_value(self): self.assertEqual(1, 1)\n"
        materializer = create_manifest_revision_task_materializer({
            "case-1": {"python": {test_path: trusted_test}}
        })
        item = {"implementation_files": {"python": {"solution.py": "value = 1\n"}}}
        result = materializer(item, {"case_id": "case-1", "language": "python"})
        self.assertEqual(result["files"][test_path], trusted_test)
        self.assertEqual(result["files"]["solution.py"], "value = 1\n")

    def test_manifest_materializer_rejects_missing_artifact_or_untrusted_test(self):
        test_path = "__origin_tests__/test_project.py"
        materializer = create_manifest_revision_task_materializer({
            "case-1": {"python": {test_path: "import unittest\n"}}
        })
        with self.assertRaisesRegex(ValueError, "explicit implementation_files"):
            materializer({}, {"case_id": "case-1", "language": "python"})
        with self.assertRaisesRegex(ValueError, "cannot supply"):
            materializer(
                {"implementation_files": {"python": {
                    "solution.py": "value = 1", test_path: "candidate-controlled"
                }}},
                {"case_id": "case-1", "language": "python"},
            )
        with self.assertRaisesRegex(ValueError, "no trusted test definition"):
            materializer(
                {"implementation_files": {"python": {"solution.py": "value = 1"}}},
                {"case_id": "unknown", "language": "python"},
            )

    def test_manifest_materializer_normalizes_language_and_keeps_catalog_separate(self):
        test_path = "__origin_tests__/OriginTests.cs"
        materializer = create_manifest_revision_task_materializer({
            "case-cs": {"C#": {test_path: "class OriginTests { static void Main() {} }"}}
        })
        result = materializer(
            {"implementation_files": {"csharp": {"Program.cs": "class Program {}"}}},
            {"case_id": "case-cs", "language": "C#"},
        )
        self.assertIn(test_path, result["files"])
        self.assertIn("Program.cs", result["files"])


    def test_revision_artifact_builder_returns_hashed_unverified_files(self):
        proposal = candidate()
        builder = create_revision_artifact_builder(
            lambda item, language: {"solution.py": "def answer(): return 42\n"}
        )
        result = builder(proposal, "Python")
        self.assertEqual(result["candidate_id"], proposal["candidate_id"])
        self.assertEqual(result["language"], "python")
        self.assertEqual(result["artifact_status"], "generated_unverified")
        self.assertFalse(result["execution_authorized"])
        self.assertEqual(len(result["artifact_sha256"]), 64)
        self.assertEqual(result["implementation_files"]["solution.py"], "def answer(): return 42\n")

    def test_revision_artifact_builder_rejects_unsafe_or_untrusted_output(self):
        proposal = candidate()
        for files, message in (
            ({"../escape.py": "x = 1"}, "inside the project root"),
            ({"__origin_tests__/test_project.py": "x = 1"}, "reserved test files"),
            ({"solution.txt": "x = 1"}, "unsupported python source extension"),
            ({"solution.py": " "}, "non-empty text"),
        ):
            builder = create_revision_artifact_builder(lambda _item, _language, f=files: f)
            with self.assertRaisesRegex(ValueError, message):
                builder(proposal, "python")
        verified = dict(proposal, is_verified=True)
        with self.assertRaisesRegex(ValueError, "unverified"):
            create_revision_artifact_builder(lambda *_: {"solution.py": "x=1"})(verified, "python")

    def test_revision_artifact_builder_enforces_size_and_file_limits(self):
        proposal = candidate()
        with self.assertRaisesRegex(ValueError, "max_files"):
            create_revision_artifact_builder(
                lambda *_: {"a.py": "a=1", "b.py": "b=2"}, max_files=1
            )(proposal, "python")
        with self.assertRaisesRegex(ValueError, "max_bytes"):
            create_revision_artifact_builder(
                lambda *_: {"a.py": "a" * 20}, max_bytes=10
            )(proposal, "python")

    def test_revision_artifact_builder_supports_all_four_language_extensions(self):
        proposal = candidate()
        fixtures = {
            "python": {"main.py": "print(1)"},
            "java": {"Main.java": "class Main {}"},
            "csharp": {"Program.cs": "class Program {}"},
            "cpp": {"main.cpp": "int main() { return 0; }"},
        }
        for language, files in fixtures.items():
            result = create_revision_artifact_builder(lambda _item, _lang, f=files: f)(
                proposal, language
            )
            self.assertEqual(result["language"], language)
            self.assertEqual(result["implementation_files"], files)


    def test_revision_specification_builder_returns_bound_unverified_spec(self):
        proposal = candidate()
        spec = {
            "candidate_id": proposal["candidate_id"], "language": "python",
            "objective": "Preserve the declared output contract.",
            "affected_files": ["solution.py"], "target_symbols": ["answer"],
            "preconditions": ["Input is a finite integer."],
            "postconditions": ["Return an integer."],
            "constraints": ["Use only the Python standard library."],
            "validation_case_ids": ["py-positive", "py-negative"],
            "unresolved_assumptions": ["The maximum input size is not yet known."],
        }
        builder = create_revision_specification_builder(lambda _item, _language: spec)
        result = builder(proposal, "Python")
        self.assertEqual(result["candidate_id"], proposal["candidate_id"])
        self.assertEqual(result["language"], "python")
        self.assertEqual(result["specification_status"], "proposed_unverified")
        self.assertFalse(result["execution_authorized"])
        self.assertFalse(result["automatic_knowledge_promotion"])
        self.assertEqual(len(result["specification_sha256"]), 64)
        self.assertEqual(result["validation_case_ids"], ["py-negative", "py-positive"])

    def test_revision_specification_builder_rejects_mismatched_or_incomplete_specs(self):
        proposal = candidate()
        base = {
            "candidate_id": proposal["candidate_id"], "language": "python",
            "objective": "Preserve behavior.", "affected_files": ["solution.py"],
            "target_symbols": ["answer"], "preconditions": ["Input is valid."],
            "postconditions": ["Return is stable."], "constraints": ["No network access."],
            "validation_case_ids": ["py-positive", "py-negative"],
        }
        for change, message in (
            ({"candidate_id": "other"}, "does not match"),
            ({"validation_case_ids": ["py-positive"]}, "do not match"),
            ({"postconditions": []}, "postconditions"),
            ({"language": "java"}, "language does not match"),
            ({"validation_case_ids": ["py-positive", "py-positive"]}, "unique"),
        ):
            invalid = {**base, **change}
            builder = create_revision_specification_builder(lambda _item, _language, s=invalid: s)
            with self.assertRaisesRegex(ValueError, message):
                builder(proposal, "python")

    def test_revision_specification_builder_requires_candidate_case_binding(self):
        proposal = candidate()
        builder = create_revision_specification_builder(lambda *_: {})
        with self.assertRaisesRegex(ValueError, "validation cases"):
            builder(dict(proposal, validation_cases=[]), "python")
        with self.assertRaisesRegex(ValueError, "no validation cases"):
            builder(proposal, "java")
        with self.assertRaisesRegex(ValueError, "unverified"):
            builder(dict(proposal, is_verified=True), "python")


    def test_revision_generation_pipeline_passes_validated_spec_to_artifact_backend(self):
        proposal = candidate()
        specification_payload = {
            "candidate_id": proposal["candidate_id"], "language": "python",
            "objective": "Preserve the declared behavior.",
            "affected_files": ["solution.py"], "target_symbols": ["solve"],
            "preconditions": ["Input follows the task schema."],
            "postconditions": ["Output follows the task schema."],
            "constraints": ["Do not modify trusted tests."],
            "validation_case_ids": ["py-positive", "py-negative"],
            "unresolved_assumptions": ["Maximum input size is unspecified."],
        }
        specification_builder = create_revision_specification_builder(
            lambda _candidate, _language: specification_payload
        )
        observed = {}

        def backend(enriched, language):
            observed["specification"] = enriched["implementation_specification"]
            return {"solution.py": "def solve(value):\\n    return value\\n"}

        artifact_builder = create_revision_artifact_builder(backend)
        pipeline = create_revision_generation_pipeline(specification_builder, artifact_builder)
        result = pipeline(proposal, "Python")
        self.assertEqual(result["pipeline_status"], "generated_unverified")
        self.assertEqual(result["artifact"]["artifact_status"], "generated_unverified")
        self.assertEqual(observed["specification"]["specification_status"], "proposed_unverified")
        self.assertEqual(observed["specification"]["candidate_id"], proposal["candidate_id"])
        self.assertFalse(result["execution_authorized"])
        self.assertFalse(result["automatic_knowledge_promotion"])

    def test_revision_generation_pipeline_rejects_untrusted_builder_outputs(self):
        proposal = candidate()
        wrong_spec = {
            "candidate_id": "another-candidate", "language": "python",
            "specification_status": "proposed_unverified", "execution_authorized": False,
        }
        pipeline = create_revision_generation_pipeline(
            lambda *_: wrong_spec,
            lambda *_: {},
        )
        with self.assertRaisesRegex(ValueError, "candidate_id"):
            pipeline(proposal, "python")

        good_spec = {
            "candidate_id": proposal["candidate_id"], "language": "python",
            "specification_status": "proposed_unverified", "execution_authorized": False,
            "specification_sha256": "a" * 64,
        }
        bad_artifact_pipeline = create_revision_generation_pipeline(
            lambda *_: good_spec,
            lambda *_: {
                "candidate_id": proposal["candidate_id"], "language": "python",
                "artifact_status": "verified", "execution_authorized": False,
            },
        )
        with self.assertRaisesRegex(ValueError, "generated_unverified"):
            bad_artifact_pipeline(proposal, "python")


    def test_feedback_loop_generates_then_evaluates_bound_artifacts(self):
        proposal = candidate()
        generation_calls = []
        evaluation_calls = []

        def generate(item, language):
            generation_calls.append((item["candidate_id"], language))
            return {
                "candidate_id": item["candidate_id"],
                "language": language,
                "pipeline_status": "generated_unverified",
                "execution_authorized": False,
                "automatic_knowledge_promotion": False,
                "artifact": {
                    "candidate_id": item["candidate_id"],
                    "language": language,
                    "artifact_status": "generated_unverified",
                    "execution_authorized": False,
                    "implementation_files": {"solution.py": "answer = 42\\n"},
                    "artifact_sha256": digest(language),
                },
            }

        def evaluator_a(item, case):
            evaluation_calls.append((item["candidate_id"], case["case_id"], item["implementation_files"]["solution.py"]))
            return adapter_result()

        def evaluator_b(item, case):
            return adapter_result()

        report = run_architect_revision_feedback_loop(
            [proposal], generate,
            {"host-A": evaluator_a, "host-B": evaluator_b},
        )
        self.assertEqual(len(generation_calls), 1)
        self.assertEqual(len(evaluation_calls), 2)
        self.assertEqual(report["generated_candidate_count"], 1)
        self.assertEqual(report["candidate_status"]["candidate-001"], "supported_provisionally")
        self.assertFalse(report["is_verified"])
        self.assertFalse(report["automatic_execution"])
        self.assertFalse(report["automatic_knowledge_promotion"])

    def test_feedback_loop_skips_all_evaluation_after_generation_failure(self):
        proposal = candidate()
        calls = []

        def failed_generation(_item, _language):
            raise RuntimeError("backend unavailable")

        def evaluator(_item, _case):
            calls.append(True)
            return adapter_result()

        report = run_architect_revision_feedback_loop(
            [proposal], failed_generation, {"host-A": evaluator},
        )
        self.assertEqual(report["generated_candidate_count"], 0)
        self.assertEqual(calls, [])
        self.assertEqual(report["candidate_status"]["candidate-001"], "generation_failed")
        self.assertEqual(report["verification"]["evaluation_count"], 0)
        self.assertEqual(report["generation_errors"][0]["detail"], "RuntimeError")

    def test_feedback_loop_rejects_unsafe_generation_flags(self):
        proposal = candidate()

        def unsafe_generation(item, language):
            return {
                "candidate_id": item["candidate_id"], "language": language,
                "pipeline_status": "generated_unverified",
                "execution_authorized": True,
                "automatic_knowledge_promotion": False,
                "artifact": {
                    "candidate_id": item["candidate_id"], "language": language,
                    "artifact_status": "generated_unverified",
                    "execution_authorized": False,
                    "implementation_files": {"solution.py": "answer = 42\\n"},
                    "artifact_sha256": digest(language),
                },
            }

        report = run_architect_revision_feedback_loop(
            [proposal], unsafe_generation, {},
        )
        self.assertEqual(report["candidate_status"]["candidate-001"], "generation_failed")
        self.assertEqual(report["verification"]["evaluation_count"], 0)


    def test_feedback_iterations_revise_only_after_counterexamples(self):
        parent = candidate()
        generation_calls = []

        def generate(item, language):
            generation_calls.append(item["candidate_id"])
            return {
                "candidate_id": item["candidate_id"], "language": language,
                "pipeline_status": "generated_unverified",
                "execution_authorized": False, "automatic_knowledge_promotion": False,
                "artifact": {
                    "candidate_id": item["candidate_id"], "language": language,
                    "artifact_status": "generated_unverified", "execution_authorized": False,
                    "implementation_files": {"solution.py": "answer = 42\\n"},
                    "artifact_sha256": digest(item["candidate_id"] + language),
                },
            }

        def evaluator(item, case):
            status = "counterexample_found" if item["candidate_id"] == "candidate-001" and case["case_id"] == "py-positive" else "supports"
            return adapter_result(status, "same-task-set")

        proposal_calls = []

        def proposer(original, evidence):
            proposal_calls.append((original["candidate_id"], len(evidence)))
            child = dict(original)
            child["candidate_id"] = "candidate-002"
            return [child]

        report = run_architect_revision_feedback_iterations(
            [parent], generate,
            {"host-A": evaluator, "host-B": evaluator},
            proposer,
            max_revision_rounds=1,
        )
        self.assertEqual(report["round_count"], 2)
        self.assertEqual(proposal_calls, [("candidate-001", 2)])
        self.assertEqual(report["candidate_status"]["candidate-001"], "rejected_counterexample")
        self.assertEqual(report["candidate_status"]["candidate-002"], "supported_provisionally")
        self.assertEqual(report["candidate_lineage"][0]["parent_candidate_id"], "candidate-001")
        self.assertTrue(report["rounds"][1]["generated_candidate_count"] == 1)
        self.assertFalse(report["automatic_execution"])
        self.assertFalse(report["automatic_knowledge_promotion"])

    def test_feedback_iterations_do_not_revise_inconclusive_candidates(self):
        parent = candidate()
        proposal_calls = []

        def generate(item, language):
            return {
                "candidate_id": item["candidate_id"], "language": language,
                "pipeline_status": "generated_unverified",
                "execution_authorized": False, "automatic_knowledge_promotion": False,
                "artifact": {
                    "candidate_id": item["candidate_id"], "language": language,
                    "artifact_status": "generated_unverified", "execution_authorized": False,
                    "implementation_files": {"solution.py": "answer = 42\\n"},
                    "artifact_sha256": digest(language),
                },
            }

        def evaluator(_item, _case):
            return adapter_result("inconclusive")

        report = run_architect_revision_feedback_iterations(
            [parent], generate, {"host-A": evaluator, "host-B": evaluator},
            lambda *_: proposal_calls.append(True) or [],
            max_revision_rounds=2,
        )
        self.assertEqual(report["round_count"], 1)
        self.assertEqual(proposal_calls, [])
        self.assertEqual(report["candidate_status"]["candidate-001"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
