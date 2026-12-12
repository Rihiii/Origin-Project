import tempfile
import unittest
from pathlib import Path

from src.origin.memory import MemoryStore
from src.origin.reasoning import ReasoningEngine


def valid_plan(problem, context):
    return {
        "objective": problem,
        "constraints": ["Keep the public interface unchanged"],
        "unknowns": [],
        "acceptance_criteria": ["All required tests pass"],
        "steps": ["Inspect requirements", "Implement", "Verify"],
    }


class ReasoningEngineTests(unittest.TestCase):
    def test_compares_candidates_and_selects_verified_best(self):
        def solver(problem, plan, index, attempt, feedback):
            return {
                "approach": "simple" if index == 0 else "robust",
                "answer": "answer-" + str(index),
            }

        def evaluator(problem, plan, candidate):
            if candidate["approach"] == "robust":
                return {"passed": True, "score": 0.95, "evidence": ["tests: 8/8"]}
            return {"passed": False, "score": 0.4, "issues": ["edge case missing"]}

        engine = ReasoningEngine(valid_plan, solver, evaluator)
        result = engine.solve("Build a parser")
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["answer"], "answer-1")
        self.assertEqual(result["attempts_used"], 1)
        self.assertEqual(result["decision_trace"][0]["candidates"][0]["score"], 0.4)


    def test_candidate_comparison_uses_evaluator_first_and_review_only_as_tiebreaker(self):
        def solver(problem, plan, index, attempt, feedback):
            return {"approach": f"candidate-{index}", "answer": f"answer-{index}"}

        def reviewer(problem, plan, candidate):
            return {
                "concerns": ["risk-a", "risk-b"] if candidate["answer"] == "answer-0" else [],
                "suggested_checks": [],
            }

        def evaluator(problem, plan, candidate):
            return {"passed": True, "score": 1.0, "evidence": ["host tests passed"]}

        result = ReasoningEngine(
            valid_plan, solver, evaluator, reviewer=reviewer, candidate_count=2
        ).solve("Compare two passing approaches")
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["answer"], "answer-1")
        comparison = result["candidate_comparison"]
        self.assertEqual([item["rank"] for item in comparison], [1, 2])
        self.assertEqual(comparison[0]["approach"], "candidate-1")
        self.assertTrue(comparison[0]["selected"])
        self.assertFalse(comparison[1]["selected"])
        self.assertIn("advisory_review", result["selected_candidate"]["selection_policy"])

    def test_evaluator_result_outranks_reviewer_preference(self):
        def solver(problem, plan, index, attempt, feedback):
            return {"approach": f"candidate-{index}", "answer": f"answer-{index}"}

        def reviewer(problem, plan, candidate):
            return {"concerns": []}

        def evaluator(problem, plan, candidate):
            passed = candidate["answer"] == "answer-0"
            return {"passed": passed, "score": 1.0 if passed else 0.0}

        result = ReasoningEngine(
            valid_plan, solver, evaluator, reviewer=reviewer, candidate_count=2
        ).solve("Evaluator must decide correctness")
        self.assertEqual(result["answer"], "answer-0")
        self.assertTrue(result["candidate_comparison"][0]["evaluator_passed"])

    def test_revises_after_failed_round_with_feedback(self):
        seen_feedback = []

        def solver(problem, plan, index, attempt, feedback):
            seen_feedback.append((attempt, feedback))
            return {"approach": "revision", "answer": f"answer-{attempt}"}

        def evaluator(problem, plan, candidate):
            if candidate["answer"] == "answer-1":
                return {"passed": False, "score": 0.3, "issues": ["handle empty input"]}
            return {"passed": True, "score": 0.9, "evidence": ["empty input tested"]}

        engine = ReasoningEngine(
            valid_plan, solver, evaluator, candidate_count=1, max_attempts=3
        )
        result = engine.solve("Implement function")
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["attempts_used"], 2)
        self.assertEqual(seen_feedback[1][1], "handle empty input")

    def test_returns_unverified_when_budget_exhausted(self):
        engine = ReasoningEngine(
            valid_plan,
            lambda *args: {"answer": "candidate"},
            lambda *args: {"passed": False, "score": 0.6, "issues": ["not proven"]},
            candidate_count=1,
            max_attempts=2,
        )
        result = engine.solve("Solve task")
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(result["stop_reason"], "attempt_limit_reached")
        self.assertEqual(result["attempts_used"], 2)

    def test_advisory_review_is_recorded_and_guides_revision(self):
        review_calls = []
        seen_feedback = []

        def reviewer(problem, plan, candidate):
            review_calls.append(candidate["answer"])
            return {
                "strengths": ["Small implementation"],
                "concerns": ["Handle empty input"],
                "assumptions": ["Input may be empty"],
                "suggested_checks": ["Test empty input"],
            }

        def solver(problem, plan, index, attempt, feedback):
            seen_feedback.append(feedback)
            return {"approach": "revision", "answer": f"candidate-{attempt}"}

        def evaluator(problem, plan, candidate):
            passed = candidate["answer"] == "candidate-2"
            return {
                "passed": passed,
                "score": 1.0 if passed else 0.2,
                "issues": [] if passed else ["failed"],
            }

        result = ReasoningEngine(
            valid_plan, solver, evaluator, reviewer=reviewer,
            candidate_count=1, max_attempts=2,
        ).solve("Build a robust function")

        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["review"]["concerns"], ["Handle empty input"])
        self.assertEqual(len(review_calls), 2)
        self.assertIn("Reviewer concern: Handle empty input", seen_feedback[1])

    def test_reviewer_failure_does_not_replace_trusted_evaluator(self):
        def broken_reviewer(*args):
            raise RuntimeError("review offline")

        result = ReasoningEngine(
            valid_plan,
            lambda *args: {"answer": "candidate"},
            lambda *args: {
                "passed": True, "score": 1.0, "evidence": ["trusted test"]
            },
            reviewer=broken_reviewer,
        ).solve("Build a function")

        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["review"]["status"], "unavailable")
        self.assertIn("review offline", result["review"]["error"])

    def test_verified_experience_is_saved_and_retrieved_for_later_reasoning(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "reasoning-memory.json")
            planning_contexts = []

            def planner(problem, context):
                planning_contexts.append(context)
                return valid_plan(problem, context)

            engine = ReasoningEngine(
                planner,
                lambda *args: {"answer": "The verified solution is 42", "approach": "direct"},
                lambda *args: {
                    "passed": True, "score": 1.0,
                    "evidence": ["independent calculation: 42"],
                    "status": "passed",
                },
                memory_store=store,
            )
            first = engine.solve("Calculate the answer to life universe and everything")
            self.assertEqual(first["status"], "accepted")
            self.assertTrue(first["memory"]["saved_verified_experience"])
            self.assertEqual(first["memory"]["retrieved_count"], 0)
            self.assertEqual(len(store.list_memories(category="reasoning_verified")), 1)

            second = engine.solve("Calculate the answer to life universe and everything")
            self.assertEqual(second["status"], "accepted")
            self.assertGreater(second["memory"]["retrieved_count"], 0)
            self.assertTrue(planning_contexts[1]["verified_experiences"])
            self.assertIn(
                "verified solution is 42",
                planning_contexts[1]["verified_experiences"][0]["content"].casefold(),
            )

    def test_unverified_experience_is_separated_from_retrievable_knowledge(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "reasoning-memory.json")
            engine = ReasoningEngine(
                valid_plan,
                lambda *args: {"answer": "unproven guess"},
                lambda *args: {
                    "passed": False, "score": 0.1,
                    "issues": ["independent check failed"],
                    "status": "failed",
                },
                candidate_count=1, max_attempts=1, memory_store=store,
            )
            result = engine.solve("Solve an unverified sample problem")
            self.assertEqual(result["status"], "unverified")
            self.assertFalse(result["memory"]["saved_verified_experience"])
            self.assertEqual(len(store.list_memories(category="reasoning_verified")), 0)
            self.assertEqual(len(store.list_memories(category="reasoning_diagnostics")), 1)

    def test_structured_hypotheses_counterexamples_and_checks_reach_all_callbacks(self):
        received = []
        def planner(problem, context):
            return {**valid_plan(problem, context),
                    "hypotheses": ["The input is sorted"],
                    "counterexamples": ["A descending input disproves the assumption"],
                    "verification_steps": ["Test ascending and descending inputs"]}
        def solver(problem, plan, index, attempt, feedback):
            received.append(("solver", plan["counterexamples"][:]))
            return {"answer": "candidate"}
        def reviewer(problem, plan, candidate):
            received.append(("reviewer", plan["verification_steps"][:]))
            return {}
        def evaluator(problem, plan, candidate):
            received.append(("evaluator", plan["hypotheses"][:]))
            return {"passed": True, "score": 1.0, "evidence": ["both input orders tested"]}
        result = ReasoningEngine(
            planner, solver, evaluator, reviewer=reviewer, candidate_count=1
        ).solve("Check sorting assumptions")
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["plan"]["hypotheses"], ["The input is sorted"])
        self.assertEqual(result["plan"]["counterexamples"], ["A descending input disproves the assumption"])
        self.assertEqual(result["plan"]["verification_steps"], ["Test ascending and descending inputs"])
        self.assertEqual(received, [
            ("solver", ["A descending input disproves the assumption"]),
            ("reviewer", ["Test ascending and descending inputs"]),
            ("evaluator", ["The input is sorted"]),
        ])

    def test_structured_reasoning_lists_are_bounded(self):
        for field, value in (("hypotheses", ["x"] * 21),
                             ("counterexamples", ["x" * 2001]),
                             ("verification_steps", ["x"] * 21)):
            with self.subTest(field=field):
                def planner(problem, context):
                    return {**valid_plan(problem, context), field: value}
                engine = ReasoningEngine(planner, lambda *args: {"answer": "x"},
                                         lambda *args: {"passed": True, "score": 1.0})
                with self.assertRaises(ValueError):
                    engine.solve("bounded plan")

    def test_planner_must_supply_acceptance_criteria(self):
        engine = ReasoningEngine(
            lambda *args: {"objective": "x", "steps": ["do it"]},
            lambda *args: {"answer": "x"},
            lambda *args: {"passed": True, "score": 1.0},
        )
        with self.assertRaises(ValueError):
            engine.solve("x")

    def test_rejects_non_boolean_retryable_and_empty_status(self):
        for invalid in ("yes", 1, None):
            with self.subTest(retryable=invalid):
                engine = ReasoningEngine(
                    valid_plan,
                    lambda *args: {"answer": "x"},
                    lambda *args: {
                        "passed": False, "score": 0.2, "retryable": invalid
                    },
                )
                with self.assertRaises(ValueError):
                    engine.solve("x")
        engine = ReasoningEngine(
            valid_plan,
            lambda *args: {"answer": "x"},
            lambda *args: {
                "passed": False, "score": 0.2, "status": "  "
            },
        )
        with self.assertRaises(ValueError):
            engine.solve("x")

    def test_callbacks_receive_isolated_plan_copies(self):
        observed = []

        def solver(problem, plan, index, attempt, feedback):
            observed.append(list(plan["constraints"]))
            plan["constraints"].append("solver mutation")
            return {"answer": f"candidate-{index}"}

        def evaluator(problem, plan, candidate):
            observed.append(list(plan["constraints"]))
            plan["constraints"].clear()
            return {
                "passed": candidate["answer"] == "candidate-1",
                "score": 1.0 if candidate["answer"] == "candidate-1" else 0.1,
            }

        result = ReasoningEngine(
            valid_plan, solver, evaluator, candidate_count=2
        ).solve("isolation test")
        expected = ["Keep the public interface unchanged"]
        self.assertEqual(observed, [expected, expected, expected, expected])
        self.assertEqual(result["plan"]["constraints"], expected)

    def test_evaluation_diagnosis_is_validated_and_preserved(self):
        diagnosis = {
            "failure_class": "behavior_mismatch",
            "suspected_root_cause": "Boundary behavior may differ",
            "confidence": "low", "supporting_signals": ["expected"],
            "recommended_checks": ["Test boundary values"], "is_proven": False,
        }
        engine = ReasoningEngine(
            valid_plan, lambda *args: {"answer": "candidate"},
            lambda *args: {"passed": False, "score": 0.0, "diagnosis": diagnosis},
        )
        result = engine.solve("diagnose failure")
        self.assertEqual(result["evaluation"]["diagnosis"], diagnosis)
        self.assertEqual(result["decision_trace"][0]["candidates"][0]["diagnosis"], diagnosis)

    def test_rejects_invalid_evaluator_score(self):
        engine = ReasoningEngine(
            valid_plan,
            lambda *args: {"answer": "x"},
            lambda *args: {"passed": True, "score": 2.0},
        )
        with self.assertRaises(ValueError):
            engine.solve("x")

    def test_enforces_bounded_configuration(self):
        with self.assertRaises(ValueError):
            ReasoningEngine(valid_plan, lambda *a: {}, lambda *a: {}, max_attempts=6)
        with self.assertRaises(ValueError):
            ReasoningEngine(valid_plan, lambda *a: {}, lambda *a: {}, candidate_count=0)

    def test_context_must_be_mapping(self):
        engine = ReasoningEngine(
            valid_plan, lambda *a: {"answer": "x"},
            lambda *a: {"passed": True, "score": 1.0},
        )
        with self.assertRaises(TypeError):
            engine.solve("x", context=[])


if __name__ == "__main__":
    unittest.main()
