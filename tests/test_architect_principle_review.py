"""Tests for evidence-gated Architect principle reviews."""
import hashlib, json, tempfile, unittest
from pathlib import Path
from src.origin.architect_lessons import ArchitectLessonStore
from src.origin.architect_principle_review import ArchitectPrincipleReviewStore, assess_principle_evidence, compare_principle_revision_candidates

def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()

class ArchitectPrincipleReviewTests(unittest.TestCase):
    def _store(self, directory):
        lessons = ArchitectLessonStore(Path(directory) / "lessons.json")
        common = {"category": "fundamentals", "evaluator_result": {"passed": True, "status": "passed", "return_code": 0}}
        for language in ("python", "java", "csharp"):
            lessons.add_verified_lesson(language=language, diagnostic="AssertionError: expected 4 actual 5", **common)
        review = ArchitectPrincipleReviewStore(Path(directory) / "reviews.jsonl", lessons)
        return review, lessons.propose_principle_challenges()[0]

    def _evaluation(self, challenge, language, case_id, evaluator, status="supports"):
        return {"evaluation_source": "host_independent", "challenge_id": challenge["challenge_id"],
            "hypothesis_id": challenge["hypothesis_id"], "language": language, "case_id": case_id,
            "evaluator_id": evaluator, "status": status, "task_set_sha256": digest("fixed-task-set"),
            "result_digest": digest(f"{language}|{case_id}|{evaluator}|{status}"),
            "evaluated_at": "2026-12-12T10:00:00+09:00"}

    def test_model_self_report_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            review, challenge = self._store(directory)
            item = self._evaluation(challenge, "python", "boundary_behavior", "model")
            item["evaluation_source"] = "model_self_report"
            with self.assertRaisesRegex(ValueError, "host_independent"):
                review.record_evaluation(item)

    def test_one_counterexample_challenges_hypothesis_immediately(self):
        with tempfile.TemporaryDirectory() as directory:
            review, challenge = self._store(directory)
            item = self._evaluation(challenge, "python", "boundary_behavior", "evaluator-A", "counterexample_found")
            result = review.record_evaluation(item)
            self.assertEqual(result["decision"], "challenged")
            self.assertFalse(result["is_verified"])
            self.assertFalse(result["automatic_knowledge_promotion"])

    def test_support_requires_two_evaluators_for_every_language_and_case(self):
        with tempfile.TemporaryDirectory() as directory:
            review, challenge = self._store(directory)
            first = self._evaluation(challenge, "python", "boundary_behavior", "evaluator-A")
            self.assertEqual(review.record_evaluation(first)["decision"], "insufficient_evidence")
            for language in challenge["target_languages"]:
                for case in challenge["challenge_cases"]:
                    for evaluator in ("evaluator-A", "evaluator-B"):
                        review.record_evaluation(self._evaluation(challenge, language, case["case_id"], evaluator))
            result = review.assess(challenge["challenge_id"])
            self.assertEqual(result["decision"], "supported_provisionally")
            self.assertFalse(result["is_verified"])

    def test_duplicate_evaluation_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            review, challenge = self._store(directory)
            item = self._evaluation(challenge, "python", "boundary_behavior", "evaluator-A")
            review.record_evaluation(item)
            before = review.path.read_text(encoding="utf-8")
            review.record_evaluation(item)
            self.assertEqual(review.path.read_text(encoding="utf-8"), before)

    def test_evaluation_must_bind_to_current_challenge_case(self):
        with tempfile.TemporaryDirectory() as directory:
            review, challenge = self._store(directory)
            item = self._evaluation(challenge, "python", "invented-case", "evaluator-A")
            with self.assertRaisesRegex(ValueError, "outside the challenge"):
                review.record_evaluation(item)

    def test_hash_chain_tampering_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            review, challenge = self._store(directory)
            review.record_evaluation(self._evaluation(challenge, "python", "boundary_behavior", "evaluator-A"))
            payload = json.loads(review.path.read_text(encoding="utf-8"))
            payload["status"] = "counterexample_found"
            review.path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integrity"):
                review.assess(challenge["challenge_id"])

    def test_inconclusive_never_counts_as_support(self):
        challenge = {"challenge_id": "c1", "hypothesis_id": "h1", "target_languages": ["python"], "challenge_cases": [{"case_id": "case-a"}]}
        items = [{"language": "python", "case_id": "case-a", "evaluator_id": "A", "status": "supports"},
            {"language": "python", "case_id": "case-a", "evaluator_id": "B", "status": "inconclusive"}]
        self.assertEqual(assess_principle_evidence(challenge, items)["decision"], "inconclusive")


    def test_revision_is_not_proposed_without_counterexample(self):
        with tempfile.TemporaryDirectory() as directory:
            review, challenge = self._store(directory)
            review.record_evaluation(self._evaluation(
                challenge, "python", challenge["challenge_cases"][0]["case_id"], "evaluator-A"
            ))
            self.assertEqual(review.propose_principle_revisions(challenge["challenge_id"]), [])

    def test_counterexample_creates_unverified_revision_without_rewriting_source(self):
        with tempfile.TemporaryDirectory() as directory:
            review, challenge = self._store(directory)
            original_hypotheses = review.lesson_store.propose_principle_hypotheses()
            original_review_history = review.path.exists()
            case_id = challenge["challenge_cases"][0]["case_id"]
            evaluation = self._evaluation(
                challenge, challenge["target_languages"][0], case_id, "evaluator-independent",
                "counterexample_found",
            )
            review.record_evaluation(evaluation)
            history_before = review.path.read_text(encoding="utf-8")
            proposals = review.propose_principle_revisions(challenge["challenge_id"])
            self.assertEqual(len(proposals), 3)
            self.assertEqual({item["revision_strategy"] for item in proposals}, {"scope_narrowing", "precondition_based", "exception_boundary"})
            self.assertTrue(all(item["validation_cases"] for item in proposals))
            proposal = proposals[0]
            self.assertEqual(proposal["parent_hypothesis_id"], challenge["hypothesis_id"])
            self.assertEqual(proposal["source_lesson_ids"], challenge["source_lesson_ids"])
            self.assertEqual(proposal["observed_fact"]["result_digest"], evaluation["result_digest"])
            self.assertEqual(proposal["observed_fact"]["task_set_sha256"], evaluation["task_set_sha256"])
            self.assertIsNone(proposal["causal_interpretation"])
            self.assertEqual(proposal["counterexample_confidence"], "single_evaluator_observation")
            self.assertEqual(proposal["proposal_status"], "proposed_unverified")
            self.assertFalse(proposal["is_verified"])
            self.assertFalse(proposal["automatic_execution"])
            self.assertFalse(proposal["automatic_knowledge_promotion"])
            self.assertEqual(review.path.read_text(encoding="utf-8"), history_before)
            self.assertEqual(review.lesson_store.propose_principle_hypotheses(), original_hypotheses)
            self.assertFalse(original_review_history)
            self.assertEqual(
                review.assess(challenge["challenge_id"])["decision"], "challenged"
            )


    def test_candidate_comparison_requires_complete_independent_fresh_case_support(self):
        candidate = {
            "candidate_id": "candidate-A", "revision_strategy": "scope_narrowing",
            "validation_cases": [
                {"case_id": "py-positive", "language": "python", "polarity": "positive", "evaluation_split": "principle_revision_validation"},
                {"case_id": "py-negative", "language": "python", "polarity": "negative", "evaluation_split": "principle_revision_validation"},
            ],
        }
        evaluations = []
        for case_id in ("py-positive", "py-negative"):
            for evaluator in ("host-A", "host-B"):
                evaluations.append({
                    "candidate_id": "candidate-A", "evaluation_source": "host_independent",
                    "language": "python", "case_id": case_id, "evaluation_split": "principle_revision_validation", "evaluator_id": evaluator,
                    "status": "supports", "task_set_sha256": digest("candidate-task-set"),
                    "result_digest": digest(case_id + evaluator),
                })
        result = compare_principle_revision_candidates([candidate], evaluations)
        ranked = result["ranked_candidates"][0]
        self.assertEqual(ranked["decision"], "supported_provisionally")
        self.assertFalse(ranked["is_verified"])
        self.assertIsNone(result["selected_verified_candidate"])

    def test_any_candidate_counterexample_overrides_support(self):
        candidate = {
            "candidate_id": "candidate-B", "revision_strategy": "precondition_based",
            "validation_cases": [{"case_id": "py-positive", "language": "python", "polarity": "positive", "evaluation_split": "principle_revision_validation"}],
        }
        evaluations = [{
            "candidate_id": "candidate-B", "evaluation_source": "host_independent",
            "language": "python", "case_id": "py-positive", "evaluation_split": "principle_revision_validation", "evaluator_id": "host-A",
            "status": "counterexample_found", "task_set_sha256": digest("set"),
            "result_digest": digest("counterexample"),
        }]
        result = compare_principle_revision_candidates([candidate], evaluations)
        self.assertEqual(result["ranked_candidates"][0]["decision"], "rejected_counterexample")

    def test_candidate_comparison_does_not_mix_task_sets(self):
        candidate = {
            "candidate_id": "candidate-C", "revision_strategy": "exception_boundary",
            "validation_cases": [{"case_id": "positive", "language": "java", "polarity": "positive", "evaluation_split": "principle_revision_validation"}],
        }
        evaluations = []
        for evaluator, task_set in (("host-A", "set-one"), ("host-B", "set-two")):
            evaluations.append({
                "candidate_id": "candidate-C", "evaluation_source": "host_independent",
                "language": "java", "case_id": "positive", "evaluation_split": "principle_revision_validation", "evaluator_id": evaluator,
                "status": "supports", "task_set_sha256": digest(task_set),
                "result_digest": digest(evaluator),
            })
        result = compare_principle_revision_candidates([candidate], evaluations)
        self.assertEqual(result["ranked_candidates"][0]["decision"], "incomparable_task_sets")

if __name__ == "__main__":
    unittest.main()
