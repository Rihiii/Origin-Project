"""Tests for controlled Architect improvement planning and selection."""
import unittest

from src.origin.architect_improvement import (
    build_oracle_improvement_advisory,
    run_architect_improvement_cycle,
    create_model_backed_improvement_handler,
)


class ArchitectImprovementTests(unittest.TestCase):
    def task(self):
        return {
            "id": "add-two", "language": "cpp", "category": "fundamentals",
            "difficulty": "easy", "task_type": "implementation",
            "prompt": "Implement add(a, b).", "starter_code": "",
            "tests": "int main() { return add(2, 3) == 5 ? 0 : 1; }",
        }

    def files(self, source="int add(int a, int b) { return 0; }"):
        return {
            "solution.cpp": source,
            "__origin_tests__/origin_tests.cpp": self.task()["tests"],
        }

    def plans(self, count=2):
        return [{
            "title": f"Approach {i}", "hypothesis": f"Hypothesis {i}",
            "change": f"Change {i}", "expected_benefit": "Correct result",
            "risk": "Low", "validation_focus": "Addition behavior",
        } for i in range(count)]

    def test_oracle_advisory_filters_low_sample_and_small_effects(self):
        report = {
            "format": "origin-oracle-human-evaluation", "version": 1,
            "evaluation_method": "human_review_only",
            "paired_comparisons": {
                "a vs b": {
                    "candidate_a": "a", "candidate_b": "b",
                    "delta_definition": "candidate_a minus candidate_b; positive favors candidate_a",
                    "paired_case_count": 3, "paired_review_count": 3,
                    "per_case": [
                        {"case_id": f"case-{i}", "paired_review_count": 1,
                         "mean_score_delta": {
                             "overall": 0.5, "coherence": 0.0, "analysis_depth": 0.5,
                             "faithfulness": -0.1, "context_retention": 0.0, "calibration": 0.0,
                         }}
                        for i in range(3)
                    ],
                    "mean_score_delta": {
                        "overall": 0.5, "coherence": 0.0, "analysis_depth": 0.5,
                        "faithfulness": -0.1, "context_retention": 0.0, "calibration": 0.0,
                    },
                },
                "c vs d": {
                    "candidate_a": "c", "candidate_b": "d",
                    "delta_definition": "candidate_a minus candidate_b; positive favors candidate_a",
                    "paired_case_count": 1, "paired_review_count": 1,
                    "per_case": [{"case_id": "low-1", "paired_review_count": 1,
                        "mean_score_delta": {key: 1.0 for key in (
                            "overall", "coherence", "analysis_depth", "faithfulness",
                            "context_retention", "calibration",
                        )}}],
                    "mean_score_delta": {key: 1.0 for key in (
                        "overall", "coherence", "analysis_depth", "faithfulness",
                        "context_retention", "calibration",
                    )},
                },
            },
        }
        advisory = build_oracle_improvement_advisory(report)
        self.assertEqual(advisory["status"], "advisory_only")
        self.assertEqual(len(advisory["observations"]), 1)
        self.assertEqual(advisory["observations"][0]["deltas"], {
            "overall": 0.5, "analysis_depth": 0.5,
        })
        self.assertTrue(any("No training data" in item for item in advisory["limitations"]))

    def test_oracle_advisory_rejects_untrusted_method_and_nonfinite_delta(self):
        report = {
            "format": "origin-oracle-human-evaluation", "version": 1,
            "evaluation_method": "model_judge", "paired_comparisons": {},
        }
        with self.assertRaisesRegex(ValueError, "human-reviewed"):
            build_oracle_improvement_advisory(report)
        report["evaluation_method"] = "human_review_only"
        report["paired_comparisons"] = {
            "a vs b": {
                "candidate_a": "a", "candidate_b": "b",
                "delta_definition": "candidate_a minus candidate_b; positive favors candidate_a",
                "paired_case_count": 2, "paired_review_count": 2,
                "per_case": [
                    {"case_id": f"nan-{i}", "paired_review_count": 1,
                     "mean_score_delta": {key: float("nan") if key == "overall" else 0.0
                         for key in ("overall", "coherence", "analysis_depth", "faithfulness",
                                     "context_retention", "calibration")}}
                    for i in range(2)
                ],
                "mean_score_delta": {key: float("nan") if key == "overall" else 0.0
                    for key in ("overall", "coherence", "analysis_depth", "faithfulness",
                                "context_retention", "calibration")},
            },
        }
        with self.assertRaisesRegex(ValueError, "finite"):
            build_oracle_improvement_advisory(report)

    def test_oracle_advisory_rejects_direction_and_aggregate_tampering(self):
        dimensions = ("overall", "coherence", "analysis_depth", "faithfulness",
                      "context_retention", "calibration")
        row = {
            "case_id": "case-1", "paired_review_count": 1,
            "mean_score_delta": {key: 0.5 for key in dimensions},
        }
        comparison = {
            "candidate_a": "a", "candidate_b": "b",
            "delta_definition": "candidate_a minus candidate_b; positive favors candidate_a",
            "paired_case_count": 1, "paired_review_count": 1,
            "per_case": [row],
            "mean_score_delta": {key: 0.5 for key in dimensions},
        }
        report = {
            "format": "origin-oracle-human-evaluation", "version": 1,
            "evaluation_method": "human_review_only",
            "paired_comparisons": {"a vs b": comparison},
        }
        comparison["delta_definition"] = "candidate_b minus candidate_a"
        with self.assertRaisesRegex(ValueError, "delta definition"):
            build_oracle_improvement_advisory(report)
        comparison["delta_definition"] = "candidate_a minus candidate_b; positive favors candidate_a"
        comparison["mean_score_delta"]["overall"] = 0.75
        with self.assertRaisesRegex(ValueError, "does not match"):
            build_oracle_improvement_advisory(report)

    def test_model_backed_handler_passes_oracle_hints_to_planner(self):
        import json
        prompts = []
        def generator(model, tokenizer, prompt, **kwargs):
            prompts.append(prompt)
            if "Improvement Planner" in prompt:
                return json.dumps(self.plans(1))
            return json.dumps({"solution.cpp": "int add(int a, int b) { return a + b; }"})
        class FakeTokenizer:
            def encode(self, prompt):
                return list(prompt)
        class FakeModel:
            context_size = 100000
            vocabulary_size = 512
        oracle_report = {
            "format": "origin-oracle-human-evaluation", "version": 1,
            "evaluation_method": "human_review_only",
            "paired_comparisons": {
                "x vs y": {
                    "candidate_a": "x", "candidate_b": "y",
                    "delta_definition": "candidate_a minus candidate_b; positive favors candidate_a",
                    "paired_case_count": 2, "paired_review_count": 2,
                    "per_case": [
                        {"case_id": f"model-case-{i}", "paired_review_count": 1,
                         "mean_score_delta": {
                             "overall": 0.5, "coherence": 0.0, "analysis_depth": 0.5,
                             "faithfulness": 0.0, "context_retention": 0.0, "calibration": 0.0,
                         }}
                        for i in range(2)
                    ],
                    "mean_score_delta": {
                        "overall": 0.5, "coherence": 0.0, "analysis_depth": 0.5,
                        "faithfulness": 0.0, "context_retention": 0.0, "calibration": 0.0,
                    },
                },
            },
        }
        handler = create_model_backed_improvement_handler(
            FakeModel(), FakeTokenizer(),
            task_provider=lambda message, **kwargs: self.task(),
            generator=generator,
            evaluator=lambda language, files, **kwargs: {
                "passed": "return a + b" in files.get("solution.cpp", ""),
                "status": "passed" if "return a + b" in files.get("solution.cpp", "") else "compile_or_test_failed",
            },
            oracle_report_provider=lambda task, baseline: oracle_report,
            max_candidates=1,
        )
        result = handler("Implement add", language="cpp", history=[])
        self.assertEqual(result["oracle_advisory"]["status"], "advisory_only")
        self.assertIn("Oracle advisory (planning hints only)", prompts[0])
        self.assertIn("subjective reviewer signals", prompts[0])

    def test_passing_candidate_replaces_failing_baseline(self):
        calls = []
        def evaluate(language, files, **kwargs):
            calls.append(dict(files))
            passed = "return a + b" in files["solution.cpp"]
            return {"passed": passed, "status": "passed" if passed else "compile_or_test_failed"}
        report = run_architect_improvement_cycle(
            self.task(), self.files(),
            planner=lambda task, baseline: self.plans(),
            implementer=lambda plan, baseline, result, index: {
                "solution.cpp": "int add(int a, int b) { return a + b; }"
                if index == 0 else "int add(int a, int b) { return a - b; }"
            },
            evaluator=evaluate,
        )
        self.assertTrue(report["accepted"])
        self.assertEqual(report["stop_reason"], "verified_improvement_selected")
        self.assertIn("return a + b", report["project_files"]["solution.cpp"])
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0]["__origin_tests__/origin_tests.cpp"], self.task()["tests"])

    def test_candidate_reports_include_reproducible_source_and_harness_fingerprints(self):
        report = run_architect_improvement_cycle(
            self.task(), self.files(),
            planner=lambda task, baseline: self.plans(2),
            implementer=lambda plan, baseline, result, index: {
                "solution.cpp": f"int add(int a, int b) {{ return a + b + {index}; }}"
            },
            evaluator=lambda language, files, **kwargs: {
                "passed": True, "status": "passed", "quality_score": 0.5 + (
                    0.1 if "+ 1" in files["solution.cpp"] else 0.0
                ),
            },
        )
        evidence = report["evidence"]
        self.assertEqual(len(evidence["baseline_source_sha256"]), 64)
        self.assertEqual(len(evidence["protected_harness_sha256"]), 64)
        self.assertEqual(len(evidence["task_sha256"]), 64)
        self.assertEqual(
            {row["protected_harness_sha256"] for row in report["candidates"]},
            {evidence["protected_harness_sha256"]},
        )
        self.assertTrue(all(row["protected_harness_unchanged"] for row in report["candidates"]))
        self.assertEqual(
            len({row["candidate_source_sha256"] for row in report["candidates"]}), 2
        )
        selected = report["selected_candidate"]
        self.assertEqual(
            selected["candidate_source_sha256"],
            next(row["candidate_source_sha256"] for row in report["candidates"]
                 if row["candidate_id"] == selected["candidate_id"]),
        )
        self.assertEqual(selected["baseline_source_sha256"], evidence["baseline_source_sha256"])

    def test_architect_cycle_writes_selected_and_rejected_experiments(self):
        import tempfile
        from pathlib import Path
        from src.origin.improvement_experiment_ledger import read_experiment_ledger

        with tempfile.TemporaryDirectory() as directory:
            ledger_path = str(Path(directory) / "architect.jsonl")
            report = run_architect_improvement_cycle(
                self.task(), self.files(),
                planner=lambda task, baseline: self.plans(2),
                implementer=lambda plan, baseline, result, index: {
                    "solution.cpp": (
                        "int add(int a, int b) { return a + b; }"
                        if index == 0 else "int add(int a, int b) { return a - b; }"
                    )
                },
                evaluator=lambda language, files, **kwargs: {
                    "passed": "return a + b" in files["solution.cpp"],
                    "status": "passed" if "return a + b" in files["solution.cpp"] else "compile_or_test_failed",
                    "quality_score": 0.9 if "return a + b" in files["solution.cpp"] else 0.1,
                },
                experiment_ledger_path=ledger_path,
            )
            records = read_experiment_ledger(ledger_path)
            self.assertTrue(report["accepted"])
            self.assertEqual(report["experiment_ledger"]["records_written"], 2)
            self.assertEqual(len(records), 2)
            self.assertEqual({record["component"] for record in records}, {"architect"})
            self.assertEqual(
                {record["status"] for record in records}, {"accepted", "rejected"}
            )
            self.assertTrue(all(record["evaluation"]["source"] == "host_independent"
                                for record in records))
            accepted = next(record for record in records if record["status"] == "accepted")
            self.assertTrue(accepted["evaluation"]["passed"])
            self.assertEqual(
                accepted["evidence"]["baseline_sha256"],
                report["evidence"]["baseline_source_sha256"],
            )

    def test_architect_ledger_marks_invalid_candidate_as_not_run(self):
        import tempfile
        from pathlib import Path
        from src.origin.improvement_experiment_ledger import read_experiment_ledger

        with tempfile.TemporaryDirectory() as directory:
            ledger_path = str(Path(directory) / "architect.jsonl")
            run_architect_improvement_cycle(
                self.task(), self.files(),
                planner=lambda task, baseline: self.plans(1),
                implementer=lambda *args: {
                    "__origin_tests__/origin_tests.cpp": "int main() { return 0; }"
                },
                evaluator=lambda *args, **kwargs: {
                    "passed": False, "status": "compile_or_test_failed"
                },
                experiment_ledger_path=ledger_path,
            )
            record = read_experiment_ledger(ledger_path)[0]
            self.assertEqual(record["status"], "rejected")
            self.assertEqual(record["evaluation"]["source"], "not_run")
            self.assertIsNone(record["evaluation"]["passed"])
            self.assertEqual(record["human_review_status"], "pending")

    def test_candidate_fingerprint_changes_when_source_changes(self):
        fingerprints = []
        for source in (
            "int add(int a, int b) { return a + b; }",
            "int add(int a, int b) { return a - b; }",
        ):
            report = run_architect_improvement_cycle(
                self.task(), self.files(),
                planner=lambda task, baseline: self.plans(1),
                implementer=lambda *args, source=source: {"solution.cpp": source},
                evaluator=lambda *args, **kwargs: {"passed": False, "status": "compile_or_test_failed"},
            )
            fingerprints.append(report["candidates"][0]["candidate_source_sha256"])
        self.assertNotEqual(fingerprints[0], fingerprints[1])

    def test_all_candidates_start_from_same_immutable_baseline(self):
        seen = []
        def implement(plan, baseline, result, index):
            seen.append(baseline["solution.cpp"])
            return {"solution.cpp": f"int add(int a, int b) {{ return {index}; }}"}
        run_architect_improvement_cycle(
            self.task(), self.files(),
            planner=lambda task, baseline: self.plans(),
            implementer=implement,
            evaluator=lambda *args, **kwargs: {"passed": False, "status": "compile_or_test_failed"},
        )
        self.assertEqual(seen, [self.files()["solution.cpp"], self.files()["solution.cpp"]])

    def test_already_passing_baseline_requires_strictly_better_host_score(self):
        def evaluate(language, files, **kwargs):
            better = "return b + a" in files["solution.cpp"]
            return {
                "passed": True, "status": "passed",
                "quality_score": 0.9 if better else 0.7,
            }
        report = run_architect_improvement_cycle(
            self.task(), self.files("int add(int a, int b) { return a + b; }"),
            planner=lambda task, baseline: self.plans(1),
            implementer=lambda *args: {"solution.cpp": "int add(int a, int b) { return b + a; }"},
            evaluator=evaluate,
        )
        self.assertTrue(report["accepted"])
        self.assertEqual(report["selected_candidate"]["evaluation"]["quality_score"], 0.9)

    def test_passing_baseline_is_preserved_without_host_quality_scores(self):
        report = run_architect_improvement_cycle(
            self.task(), self.files("int add(int a, int b) { return a + b; }"),
            planner=lambda task, baseline: self.plans(1),
            implementer=lambda *args: {"solution.cpp": "int add(int a, int b) { return a + b; }"},
            evaluator=lambda *args, **kwargs: {"passed": True, "status": "passed"},
        )
        self.assertFalse(report["accepted"])
        self.assertEqual(report["stop_reason"], "baseline_preserved_no_verified_improvement")
        self.assertEqual(report["project_files"], self.files("int add(int a, int b) { return a + b; }"))

    def test_model_cannot_replace_or_add_protected_harness(self):
        report = run_architect_improvement_cycle(
            self.task(), self.files(),
            planner=lambda task, baseline: self.plans(1),
            implementer=lambda *args: {
                "solution.cpp": "int add(int a, int b) { return a + b; }",
                "__origin_tests__/origin_tests.cpp": "int main() { return 0; }",
            },
            evaluator=lambda *args, **kwargs: {"passed": False, "status": "compile_or_test_failed"},
        )
        self.assertEqual(report["candidates"][0]["status"], "invalid_candidate")
        self.assertFalse(report["accepted"])

    def test_candidate_project_validation_rejects_unsafe_paths(self):
        report = run_architect_improvement_cycle(
            self.task(), self.files(),
            planner=lambda task, baseline: self.plans(1),
            implementer=lambda *args: {"../escape.cpp": "int main() {}"},
            evaluator=lambda *args, **kwargs: {"passed": False, "status": "compile_or_test_failed"},
        )
        self.assertEqual(report["candidates"][0]["status"], "invalid_candidate")

    def test_infrastructure_failure_stops_candidate_generation(self):
        calls = []
        report = run_architect_improvement_cycle(
            self.task(), self.files(),
            planner=lambda task, baseline: self.plans(),
            implementer=lambda *args: calls.append(args) or self.files(),
            evaluator=lambda *args, **kwargs: {
                "passed": False, "status": "sandbox_unavailable",
            },
        )
        self.assertEqual(report["stop_reason"], "baseline_evaluation_unavailable")
        self.assertEqual(calls, [])

    def test_planner_output_is_bounded_and_validated(self):
        with self.assertRaisesRegex(ValueError, "at most"):
            run_architect_improvement_cycle(
                self.task(), self.files(),
                planner=lambda task, baseline: self.plans(6),
                implementer=lambda *args: self.files(),
                evaluator=lambda *args, **kwargs: {"passed": False, "status": "compile_or_test_failed"},
            )

    def test_duplicate_plans_are_rejected(self):
        duplicate = self.plans(1) * 2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            run_architect_improvement_cycle(
                self.task(), self.files(),
                planner=lambda task, baseline: duplicate,
                implementer=lambda *args: self.files(),
                evaluator=lambda *args, **kwargs: {"passed": False, "status": "compile_or_test_failed"},
            )


    def test_model_backed_handler_runs_planning_and_implementation(self):
        class FakeTokenizer:
            def encode(self, prompt):
                return list(prompt)
        class FakeModel:
            context_size = 100000
            vocabulary_size = 512
        def generator(model, tokenizer, prompt, **kwargs):
            import json
            if "Improvement Planner" in prompt:
                return json.dumps(self.plans(1))
            return json.dumps({"solution.cpp": "int add(int a, int b) { return a + b; }"})
        handler = create_model_backed_improvement_handler(
            FakeModel(), FakeTokenizer(),
            task_provider=lambda message, **kwargs: self.task(),
            generator=generator,
            evaluator=lambda language, files, **kwargs: {
                "passed": "return a + b" in files.get("solution.cpp", ""),
                "status": "passed" if "return a + b" in files.get("solution.cpp", "") else "compile_or_test_failed",
            },
            max_candidates=1,
        )
        result = handler("Implement add", language="cpp", history=[])
        self.assertTrue(result["improvement"]["accepted"])
        self.assertTrue(result["verified"])
        self.assertNotIn("__origin_tests__", result["project_files"])

    def test_model_claim_of_pass_without_pass_status_is_not_accepted(self):
        report = run_architect_improvement_cycle(
            self.task(), self.files(),
            planner=lambda task, baseline: self.plans(1),
            implementer=lambda *args: {"solution.cpp": "int add(int a, int b) { return a + b; }"},
            evaluator=lambda *args, **kwargs: {"passed": True, "status": "failed"},
        )
        self.assertFalse(report["accepted"])
        self.assertEqual(report["candidates"][0]["status"], "rejected")



    def test_capability_assessment_is_attached_to_cycle_and_passed_to_planner(self):
        report = {
            "format": "origin-architect-polyglot-evaluation",
            "version": 1,
            "summary": {"complete": True},
            "results": [
                {"id": f"cpp-{index}", "language": "cpp",
                 "category": "algorithms", "difficulty": "medium",
                 "task_type": "implementation", "passed": index > 0,
                 "status": "passed" if index > 0 else "compile_or_test_failed"}
                for index in range(3)
            ],
        }
        seen = {}
        def planner(task, context):
            seen.update(context.get("capability_assessment", {}))
            return self.plans(1)
        result = run_architect_improvement_cycle(
            self.task(), self.files(),
            planner=planner,
            implementer=lambda *args: self.files(),
            evaluator=lambda *args, **kwargs: {
                "passed": False, "status": "compile_or_test_failed",
            },
            capability_reports=[report],
        )
        self.assertEqual(result["capability_assessment"]["languages"]["cpp"]["tasks"], 3)
        self.assertEqual(seen["evidence_source"], "host_evaluated_benchmark_reports")
        self.assertEqual(result["capability_assessment"]["languages"]["java"]["status"], "not_evaluated")

    def test_capability_evidence_threshold_is_validated_without_reports(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            run_architect_improvement_cycle(
                self.task(), self.files(),
                planner=lambda *args: self.plans(1),
                implementer=lambda *args: self.files(),
                evaluator=lambda *args, **kwargs: {
                    "passed": False, "status": "compile_or_test_failed",
                },
                minimum_capability_evidence=0,
            )

    def test_capability_reports_reject_invalid_input_before_planning(self):
        calls = []
        with self.assertRaisesRegex(TypeError, "sequence"):
            run_architect_improvement_cycle(
                self.task(), self.files(),
                planner=lambda *args: calls.append("planner") or self.plans(1),
                implementer=lambda *args: self.files(),
                evaluator=lambda *args, **kwargs: {
                    "passed": False, "status": "compile_or_test_failed",
                },
                capability_reports="not-a-report-list",
            )
        self.assertEqual(calls, [])

    def test_model_handler_uses_historical_capability_diagnosis_in_planner_prompt(self):
        import json
        prompts = []
        def generator(model, tokenizer, prompt, **kwargs):
            prompts.append(prompt)
            if "Improvement Planner" in prompt:
                return json.dumps(self.plans(1))
            return json.dumps({"solution.cpp": "int add(int a, int b) { return a + b; }"})
        class FakeTokenizer:
            def encode(self, prompt):
                return list(prompt)
        class FakeModel:
            context_size = 100000
            vocabulary_size = 512
        capability_report = {
            "format": "origin-architect-polyglot-evaluation",
            "version": 1,
            "summary": {"complete": True},
            "results": [
                {"id": f"cpp-historical-{index}", "language": "cpp",
                 "category": "algorithms", "difficulty": "medium",
                 "task_type": "implementation", "passed": index > 0,
                 "status": "passed" if index > 0 else "compile_or_test_failed"}
                for index in range(3)
            ],
        }
        handler = create_model_backed_improvement_handler(
            FakeModel(), FakeTokenizer(),
            task_provider=lambda message, **kwargs: self.task(),
            generator=generator,
            evaluator=lambda language, files, **kwargs: {
                "passed": "return a + b" in files.get("solution.cpp", ""),
                "status": "passed" if "return a + b" in files.get("solution.cpp", "") else "compile_or_test_failed",
            },
            capability_reports_provider=lambda task, baseline: [capability_report],
            max_candidates=1,
        )
        result = handler("Improve the implementation", language="cpp", history=[])
        self.assertEqual(result["capability_assessment"]["languages"]["cpp"]["tasks"], 3)
        planner_prompt = next(prompt for prompt in prompts if "Improvement Planner" in prompt)
        self.assertIn("historical diagnostic context", planner_prompt)
        self.assertIn("compile_or_test_failed", planner_prompt)

    def test_model_handler_rejects_invalid_capability_provider(self):
        with self.assertRaisesRegex(TypeError, "capability_reports_provider"):
            create_model_backed_improvement_handler(
                object(), object(),
                task_provider=lambda *args, **kwargs: self.task(),
                capability_reports_provider="invalid",
            )


    def test_capability_report_store_round_trip_and_duplicate(self):
        import tempfile
        from pathlib import Path
        from src.origin.architect_capability_store import (
            append_host_evaluated_capability_report, read_host_evaluated_capability_reports,
        )
        report = {"format": "origin-architect-polyglot-evaluation", "version": 1,
                  "summary": {"complete": True}, "results": [
                      {"id": f"persist-{i}", "language": "cpp", "passed": i > 0,
                       "status": "passed" if i > 0 else "compile_or_test_failed"}
                      for i in range(3)]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history" / "reports.jsonl"
            self.assertTrue(append_host_evaluated_capability_report(
                path, report, evaluator_id="ci-v1")["appended"])
            self.assertTrue(append_host_evaluated_capability_report(
                path, report, evaluator_id="ci-v1")["duplicate"])
            stored = read_host_evaluated_capability_reports(path)
            self.assertEqual(stored[0]["results"][0]["id"], "persist-0")
            self.assertNotIn("passed_count", stored[0])

    def test_capability_report_store_rejects_self_report_and_tampering(self):
        import tempfile
        from pathlib import Path
        from src.origin.architect_capability_store import (
            append_host_evaluated_capability_report, read_host_evaluated_capability_reports,
        )
        report = {"format": "origin-architect-polyglot-evaluation", "version": 1,
                  "summary": {"complete": True}, "results": [
                      {"id": "persist-java", "language": "java", "passed": True, "status": "passed"}]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.jsonl"
            with self.assertRaisesRegex(ValueError, "host_independent"):
                append_host_evaluated_capability_report(path, report, evaluator_id="model",
                                                        evaluation_source="model_self_report")
            append_host_evaluated_capability_report(path, report, evaluator_id="ci")
            path.write_text(path.read_text().replace('"passed":true', '"passed":false'), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "report_id"):
                read_host_evaluated_capability_reports(path)

    def test_architect_handler_loads_persisted_capability_history(self):
        import json, tempfile
        from pathlib import Path
        from src.origin.architect_capability_store import append_host_evaluated_capability_report
        prompts = []
        def generator(model, tokenizer, prompt, **kwargs):
            prompts.append(prompt)
            return json.dumps(self.plans(1)) if "Improvement Planner" in prompt else json.dumps({"solution.cpp": "int add(int a, int b) { return a + b; }"})
        class Tokenizer:
            def encode(self, prompt): return list(prompt)
        class Model:
            context_size = 100000
            vocabulary_size = 512
        report = {"format": "origin-architect-polyglot-evaluation", "version": 1,
                  "summary": {"complete": True}, "results": [
                      {"id": f"persist-cpp-{i}", "language": "cpp", "passed": i > 0,
                       "status": "passed" if i > 0 else "compile_or_test_failed"} for i in range(3)]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.jsonl"
            append_host_evaluated_capability_report(path, report, evaluator_id="ci")
            handler = create_model_backed_improvement_handler(
                Model(), Tokenizer(), task_provider=lambda *a, **k: self.task(),
                generator=generator, evaluator=lambda *a, **k: {"passed": False, "status": "compile_or_test_failed"},
                capability_report_store_path=str(path), max_candidates=1)
            result = handler("Improve", language="cpp", history=[])
            self.assertEqual(result["capability_assessment"]["languages"]["cpp"]["tasks"], 3)
            self.assertIn("compile_or_test_failed", next(p for p in prompts if "Improvement Planner" in p))

    def test_capability_report_store_fails_closed_on_corrupt_jsonl(self):
        import tempfile
        from pathlib import Path
        from src.origin.architect_capability_store import read_host_evaluated_capability_reports
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.jsonl"
            path.write_text('{"bad":\\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                read_host_evaluated_capability_reports(path)


if __name__ == "__main__":
    unittest.main()
