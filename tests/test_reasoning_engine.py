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
        self.assertIn("handle empty input", seen_feedback[1][1])
        self.assertIn("Failure category: candidate_quality_failure", seen_feedback[1][1])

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
        self.assertEqual(result["review"]["error_type"], "RuntimeError")
        self.assertNotIn("review offline", repr(result))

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

    def test_planner_must_supply_acceptance_criteria(self):
        engine = ReasoningEngine(
            lambda *args: {"objective": "x", "steps": ["do it"]},
            lambda *args: {"answer": "x"},
            lambda *args: {"passed": True, "score": 1.0},
        )
        with self.assertRaises(ValueError):
            engine.solve("x")

    def test_invalid_evaluator_score_fails_closed(self):
        engine = ReasoningEngine(
            valid_plan,
            lambda *args: {"answer": "x"},
            lambda *args: {"passed": True, "score": 2.0},
        )
        result = engine.solve("x")
        self.assertEqual(result["status"], "unverified")
        self.assertFalse(result["evaluation"]["passed"])
        self.assertEqual(
            result["evaluation"]["failure_category"], "evaluator_contract_error"
        )
        self.assertEqual(result["stop_reason"], "evaluation_not_retryable")

    def test_trusted_evaluator_exception_fails_closed_without_retry(self):
        calls = []

        def broken_evaluator(*args):
            calls.append("called")
            raise RuntimeError("secret api token must not appear in result")

        result = ReasoningEngine(
            valid_plan,
            lambda *args: {"answer": "candidate"},
            broken_evaluator,
            candidate_count=3,
            max_attempts=4,
        ).solve("Evaluate candidate safely")

        self.assertEqual(result["status"], "unverified")
        self.assertEqual(result["attempts_used"], 1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            result["evaluation"]["failure_category"], "evaluator_unavailable"
        )
        self.assertEqual(result["evaluation"]["error_type"], "RuntimeError")
        self.assertFalse(result["evaluation"]["passed"])
        self.assertFalse(result["evaluation"]["retryable"])
        self.assertNotIn("secret api token", repr(result))
        self.assertEqual(
            result["decision_trace"][0]["candidates"][0]["failure_category"],
            "evaluator_unavailable",
        )

    def test_invalid_retryable_flag_is_a_non_retryable_contract_failure(self):
        result = ReasoningEngine(
            valid_plan,
            lambda *args: {"answer": "candidate"},
            lambda *args: {
                "passed": True, "score": 1.0, "retryable": "yes"
            },
            candidate_count=2,
            max_attempts=3,
        ).solve("Reject malformed evaluator output")

        self.assertEqual(result["status"], "unverified")
        self.assertEqual(result["attempts_used"], 1)
        self.assertEqual(
            result["evaluation"]["failure_category"], "evaluator_contract_error"
        )

    def test_evaluator_outage_never_saves_verified_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "reasoning-memory.json")

            def broken_evaluator(*args):
                raise ConnectionError("private connection detail")

            result = ReasoningEngine(
                valid_plan,
                lambda *args: {"answer": "unverified candidate"},
                broken_evaluator,
                memory_store=store,
            ).solve("Test evaluator outage memory isolation")

            self.assertEqual(result["status"], "unverified")
            self.assertFalse(result["memory"]["saved_verified_experience"])
            self.assertEqual(store.list_memories(category="reasoning_verified"), [])
            self.assertEqual(len(store.list_memories(category="reasoning_diagnostics")), 1)
            self.assertNotIn("private connection detail", repr(result))

    def test_formal_verification_failure_has_a_distinct_category(self):
        result = ReasoningEngine(
            valid_plan,
            lambda *args: {"answer": "candidate"},
            lambda *args: {
                "passed": False,
                "score": 0.0,
                "status": "formal_verification_blocked",
                "retryable": True,
                "formal_verification": {"status": "disproved"},
                "issues": ["formal claim failed"],
            },
            candidate_count=1,
            max_attempts=1,
        ).solve("Classify formal verification failure")

        self.assertEqual(
            result["evaluation"]["failure_category"],
            "formal_verification_failed",
        )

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
