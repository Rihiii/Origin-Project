import unittest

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

    def test_planner_must_supply_acceptance_criteria(self):
        engine = ReasoningEngine(
            lambda *args: {"objective": "x", "steps": ["do it"]},
            lambda *args: {"answer": "x"},
            lambda *args: {"passed": True, "score": 1.0},
        )
        with self.assertRaises(ValueError):
            engine.solve("x")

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
