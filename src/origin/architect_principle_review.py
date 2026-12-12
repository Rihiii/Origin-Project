"""Evidence-gated review of Architect principle challenge results."""
from __future__ import annotations
import hashlib, json, os, re
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

_HEX = re.compile(r"^[0-9a-f]{64}$")
_STATUSES = {"supports", "counterexample_found", "inconclusive"}

def _canonical(value: Mapping[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def assess_principle_evidence(challenge: Mapping[str, Any], evaluations: list[Mapping[str, Any]], *, min_independent_evaluators: int = 2) -> dict[str, Any]:
    """Finite passing cases can support a hypothesis provisionally, never prove it."""
    if isinstance(min_independent_evaluators, bool) or not isinstance(min_independent_evaluators, int) or not 2 <= min_independent_evaluators <= 10:
        raise ValueError("min_independent_evaluators must be between 2 and 10")
    languages, cases = challenge.get("target_languages"), challenge.get("challenge_cases")
    if not isinstance(languages, list) or not languages or not all(isinstance(x, str) and x for x in languages):
        raise ValueError("challenge target_languages are invalid")
    if not isinstance(cases, list) or not cases or not all(isinstance(x, Mapping) and isinstance(x.get("case_id"), str) for x in cases):
        raise ValueError("challenge_cases are invalid")
    expected = {(language, case["case_id"]) for language in languages for case in cases}
    coverage = {key: set() for key in expected}
    inconclusive, counterexamples = False, []
    for item in evaluations:
        key = (item.get("language"), item.get("case_id"))
        if key not in expected or not isinstance(item.get("evaluator_id"), str):
            continue
        if item.get("status") == "counterexample_found":
            counterexamples.append({"language": key[0], "case_id": key[1], "evaluator_id": item["evaluator_id"]})
        elif item.get("status") == "inconclusive":
            inconclusive = True
        elif item.get("status") == "supports":
            coverage[key].add(item["evaluator_id"])
    if counterexamples:
        decision = "challenged"
    elif inconclusive:
        decision = "inconclusive"
    elif all(len(coverage[key]) >= min_independent_evaluators for key in expected):
        decision = "supported_provisionally"
    else:
        decision = "insufficient_evidence"
    return {
        "challenge_id": challenge.get("challenge_id"), "hypothesis_id": challenge.get("hypothesis_id"),
        "decision": decision, "is_verified": False, "automatic_knowledge_promotion": False,
        "evaluation_count": len(evaluations),
        "required_independent_evaluators_per_language_case": min_independent_evaluators,
        "coverage": [{"language": lang, "case_id": case, "independent_evaluator_count": len(coverage[(lang, case)])} for lang, case in sorted(expected)],
        "counterexamples": counterexamples,
        "note": "有限の成功例は証明ではありません。反例が1件でも再現された場合はchallengedとして扱います。",
    }

class ArchitectPrincipleReviewStore:
    """Append-only, hash-chained review history bound to current lesson evidence."""
    def __init__(self, path: str | os.PathLike[str], lesson_store: Any):
        self.path, self.lesson_store = Path(path), lesson_store

    def _read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records, previous_hash, seen = [], "0" * 64, set()
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError as error:
            raise ValueError("principle review history is unreadable") from error
        for line in lines:
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError("principle review history contains invalid JSON") from error
            if not isinstance(record, dict):
                raise ValueError("principle review record must be an object")
            record_hash = record.pop("record_hash", None)
            if record.get("previous_hash") != previous_hash:
                raise ValueError("principle review hash chain is invalid")
            expected_hash = hashlib.sha256(_canonical(record).encode("utf-8")).hexdigest()
            if record_hash != expected_hash or record.get("record_id") in seen:
                raise ValueError("principle review record integrity check failed")
            record["record_hash"] = record_hash
            seen.add(record["record_id"])
            previous_hash, records = record_hash, records + [record]
        return records

    def record_evaluation(self, evaluation: Mapping[str, Any]) -> dict[str, Any]:
        """Accept only well-formed host-independent results for a live challenge."""
        if not isinstance(evaluation, Mapping):
            raise TypeError("evaluation must be a mapping")
        if evaluation.get("evaluation_source") != "host_independent":
            raise ValueError("only host_independent evaluator results are accepted")
        required = ("challenge_id", "hypothesis_id", "language", "case_id", "evaluator_id", "status", "task_set_sha256", "result_digest", "evaluated_at")
        if any(not isinstance(evaluation.get(key), str) or not evaluation[key].strip() for key in required):
            raise ValueError("evaluation is missing required text fields")
        if evaluation["status"] not in _STATUSES:
            raise ValueError("unsupported evaluation status")
        for field in ("task_set_sha256", "result_digest"):
            if not _HEX.fullmatch(evaluation[field]):
                raise ValueError(f"{field} must be a lowercase SHA-256 digest")
        try:
            timestamp = datetime.fromisoformat(evaluation["evaluated_at"])
        except ValueError as error:
            raise ValueError("evaluated_at must be an ISO-8601 timestamp") from error
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("evaluated_at must include a timezone")
        challenges = self.lesson_store.propose_principle_challenges()
        challenge = next((item for item in challenges if item["challenge_id"] == evaluation["challenge_id"]), None)
        if challenge is None or challenge["hypothesis_id"] != evaluation["hypothesis_id"]:
            raise ValueError("evaluation does not match a current principle challenge")
        if evaluation["language"] not in challenge["target_languages"]:
            raise ValueError("evaluation language is outside the challenge")
        if evaluation["case_id"] not in {case["case_id"] for case in challenge["challenge_cases"]}:
            raise ValueError("evaluation case is outside the challenge")
        payload = {
            "record_id": hashlib.sha256(_canonical(dict(evaluation)).encode("utf-8")).hexdigest(),
            "challenge_id": evaluation["challenge_id"], "hypothesis_id": evaluation["hypothesis_id"],
            "source_lesson_ids": list(challenge["source_lesson_ids"]), "language": evaluation["language"],
            "case_id": evaluation["case_id"], "evaluator_id": evaluation["evaluator_id"],
            "status": evaluation["status"], "task_set_sha256": evaluation["task_set_sha256"],
            "result_digest": evaluation["result_digest"], "evaluated_at": timestamp.isoformat(),
            "evaluation_source": "host_independent",
        }
        records = self._read()
        if any(item["record_id"] == payload["record_id"] for item in records):
            return self.assess(evaluation["challenge_id"])
        chained = {**payload, "previous_hash": records[-1]["record_hash"] if records else "0" * 64}
        chained["record_hash"] = hashlib.sha256(_canonical(chained).encode("utf-8")).hexdigest()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(_canonical(chained) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return self.assess(evaluation["challenge_id"])

    def assess(self, challenge_id: str, *, min_independent_evaluators: int = 2) -> dict[str, Any]:
        challenges = self.lesson_store.propose_principle_challenges()
        challenge = next((item for item in challenges if item["challenge_id"] == challenge_id), None)
        if challenge is None:
            raise ValueError("challenge is no longer current or has insufficient source evidence")
        records = self._read()
        selected = [item for item in records if item["challenge_id"] == challenge_id and item["hypothesis_id"] == challenge["hypothesis_id"] and item["source_lesson_ids"] == challenge["source_lesson_ids"]]
        return assess_principle_evidence(challenge, selected, min_independent_evaluators=min_independent_evaluators)


    def propose_principle_revisions(self, challenge_id: str) -> list[dict[str, Any]]:
        """Generate distinct, unverified revision candidates from recorded counterexamples.

        Candidate wording is deliberately conditional: evidence identifies where
        the parent claim failed, but does not establish the cause or the right fix.
        """
        if not isinstance(challenge_id, str) or not challenge_id.strip():
            raise ValueError("challenge_id must be non-empty text")
        challenges = self.lesson_store.propose_principle_challenges()
        challenge = next((item for item in challenges if item["challenge_id"] == challenge_id), None)
        if challenge is None:
            raise ValueError("challenge is no longer current or has insufficient source evidence")
        records = self._read()
        selected = [
            item for item in records
            if item["challenge_id"] == challenge_id
            and item["hypothesis_id"] == challenge["hypothesis_id"]
            and item["source_lesson_ids"] == challenge["source_lesson_ids"]
        ]
        counterexamples = [item for item in selected if item["status"] == "counterexample_found"]
        cases = {item["case_id"]: item for item in challenge["challenge_cases"]}
        strategies = (
            ("scope_narrowing", "Restrict the parent principle to a narrower, explicitly stated scope."),
            ("precondition_based", "Make an explicit precondition part of the principle; its content must be derived and tested, not assumed."),
            ("exception_boundary", "Treat the observed counterexample as a possible boundary or exception, pending independent replication."),
        )
        proposals = []
        for evidence in counterexamples:
            case = cases.get(evidence["case_id"])
            if case is None:
                continue
            for strategy, description in strategies:
                candidate_id = hashlib.sha256(
                    ("principle-revision-candidate|" + challenge_id + "|" + evidence["record_id"] + "|" + strategy).encode("utf-8")
                ).hexdigest()[:20]
                validation_cases = [
                    {
                        "case_id": f"{candidate_id}:{language}:{polarity}",
                        "language": language,
                        "polarity": polarity,
                        "evaluation_split": "principle_revision_validation",
                        "definition_status": "requires_fresh_host_test_definition",
                        "purpose": (
                            "Test a positive instance of the proposed revised scope."
                            if polarity == "positive"
                            else "Test a negative or boundary instance that could falsify the proposed revision."
                        ),
                    }
                    for language in challenge["target_languages"]
                    for polarity in ("positive", "negative")
                ]
                proposals.append({
                    "candidate_id": candidate_id,
                    "revision_strategy": strategy,
                    "strategy_description": description,
                    "parent_hypothesis_id": challenge["hypothesis_id"],
                    "challenge_id": challenge_id,
                    "source_lesson_ids": list(challenge["source_lesson_ids"]),
                    "original_principle": challenge["principle_under_test"],
                    "observed_fact": {
                        "language": evidence["language"], "case_id": evidence["case_id"],
                        "case_variation": case["variation"], "expected_property": case["expected_property"],
                        "evaluator_id": evidence["evaluator_id"], "result_digest": evidence["result_digest"],
                        "task_set_sha256": evidence["task_set_sha256"], "evaluated_at": evidence["evaluated_at"],
                    },
                    "causal_interpretation": None,
                    "revision_hypothesis": (
                        description + " The exact condition must be specified from new evidence; "
                        "the current counterexample alone does not identify it."
                    ),
                    "excluded_conditions": [case["case_id"] + ": " + case["variation"]],
                    "validation_cases": validation_cases,
                    "new_verification_requirements": [
                        "Have a trusted adapter define fresh, executable positive and negative cases.",
                        "Test every target language using independent host evaluators.",
                        "Reject a candidate if any valid counterexample is observed.",
                        "Compare candidates only on the same declared task-set digest and evaluation split.",
                        "Keep the parent hypothesis challenged and preserve its evidence unchanged.",
                    ],
                    "counterexample_confidence": "single_evaluator_observation",
                    "proposal_status": "proposed_unverified",
                    "is_verified": False,
                    "automatic_execution": False,
                    "automatic_knowledge_promotion": False,
                })
        return proposals


def compare_principle_revision_candidates(
    candidates: list[Mapping[str, Any]],
    evaluations: list[Mapping[str, Any]],
    *,
    min_independent_evaluators: int = 2,
) -> dict[str, Any]:
    """Compare candidate revisions using only bound, host-independent fresh-case results.

    This ranks evidence states, not truth. A single counterexample rejects a
    candidate; provisional support requires every declared language/polarity
    case to meet the independent-evaluator threshold on one task-set digest.
    """
    if isinstance(min_independent_evaluators, bool) or not isinstance(min_independent_evaluators, int) or not 2 <= min_independent_evaluators <= 10:
        raise ValueError("min_independent_evaluators must be between 2 and 10")
    if not isinstance(candidates, list) or not isinstance(evaluations, list):
        raise TypeError("candidates and evaluations must be lists")
    results = []
    for candidate in candidates:
        candidate_id = candidate.get("candidate_id")
        validation_cases = candidate.get("validation_cases")
        if not isinstance(candidate_id, str) or not candidate_id or not isinstance(validation_cases, list) or not validation_cases:
            raise ValueError("candidate is missing an ID or validation cases")
        expected = {
            (item.get("language"), item.get("case_id"), item.get("evaluation_split"))
            for item in validation_cases
            if isinstance(item, Mapping) and isinstance(item.get("language"), str)
            and isinstance(item.get("case_id"), str)
            and isinstance(item.get("evaluation_split"), str)
        }
        if len(expected) != len(validation_cases):
            raise ValueError("candidate validation case definitions are invalid")
        coverage = {key: set() for key in expected}
        counterexamples, inconclusive, task_digests = [], False, set()
        for item in evaluations:
            if item.get("candidate_id") != candidate_id:
                continue
            if item.get("evaluation_source") != "host_independent":
                continue
            key = (item.get("language"), item.get("case_id"), item.get("evaluation_split"))
            if key not in expected or not isinstance(item.get("evaluator_id"), str) or not item["evaluator_id"]:
                continue
            if item.get("status") not in _STATUSES:
                continue
            if not _HEX.fullmatch(str(item.get("task_set_sha256", ""))) or not _HEX.fullmatch(str(item.get("result_digest", ""))):
                continue
            task_digests.add(item["task_set_sha256"])
            if item.get("status") == "counterexample_found":
                counterexamples.append({
                    "language": key[0], "case_id": key[1], "evaluation_split": key[2],
                    "evaluator_id": item["evaluator_id"], "result_digest": item["result_digest"],
                })
            elif item.get("status") == "inconclusive":
                inconclusive = True
            elif item.get("status") == "supports":
                coverage[key].add(item["evaluator_id"])
        comparable_task_set = len(task_digests) == 1
        if counterexamples:
            decision = "rejected_counterexample"
        elif inconclusive:
            decision = "inconclusive"
        elif len(task_digests) > 1:
            decision = "incomparable_task_sets"
        elif comparable_task_set and all(len(coverage[key]) >= min_independent_evaluators for key in expected):
            decision = "supported_provisionally"
        else:
            decision = "insufficient_evidence"
        results.append({
            "candidate_id": candidate_id,
            "revision_strategy": candidate.get("revision_strategy"),
            "decision": decision,
            "independent_support_count": sum(len(value) for value in coverage.values()),
            "required_support_count": len(expected) * min_independent_evaluators,
            "counterexamples": counterexamples,
            "task_set_sha256": next(iter(task_digests)) if comparable_task_set else None,
            "is_verified": False,
            "automatic_knowledge_promotion": False,
        })
    priority = {
        "supported_provisionally": 0,
        "insufficient_evidence": 1,
        "incomparable_task_sets": 2,
        "inconclusive": 3,
        "rejected_counterexample": 4,
    }
    results.sort(key=lambda item: (
        priority[item["decision"]],
        -item["independent_support_count"],
        item["candidate_id"],
    ))
    return {
        "ranked_candidates": results,
        "selected_verified_candidate": None,
        "note": "順位は証拠状態の比較です。暫定支持でも真実の証明ではなく、自動採用・知識昇格は行いません。",
    }
