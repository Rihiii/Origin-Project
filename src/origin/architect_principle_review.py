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
        """Propose unverified, evidence-linked revisions after recorded counterexamples.

        The original hypothesis and review records are never changed. A proposal
        narrows the claim around the observed failing case; it is not a causal
        explanation and cannot execute or promote knowledge.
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
        proposals = []
        for evidence in counterexamples:
            case = cases.get(evidence["case_id"])
            if case is None:
                continue
            proposal_id = hashlib.sha256(
                ("principle-revision|" + challenge_id + "|" + evidence["record_id"]).encode("utf-8")
            ).hexdigest()[:20]
            proposals.append({
                "proposal_id": proposal_id,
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
                    "The original principle may require an explicit condition for "
                    + case["case_id"] + "; do not generalize it to this case until "
                    "a narrower condition is independently tested."
                ),
                "excluded_conditions": [case["case_id"] + ": " + case["variation"]],
                "new_verification_requirements": [
                    "State the revised condition separately from the observed counterexample.",
                    "Create fresh positive and negative cases in every target language.",
                    "Require independent host evaluators to test the revised condition.",
                    "Retain the original challenged hypothesis and all evidence unchanged.",
                ],
                "counterexample_confidence": "single_evaluator_observation",
                "proposal_status": "proposed_unverified", "is_verified": False,
                "automatic_execution": False, "automatic_knowledge_promotion": False,
            })
        return proposals
