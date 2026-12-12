"""Verified, reusable Architect repair lessons.

Only lessons backed by a passing host evaluator are persisted. Source code,
test harnesses, raw prompts, and test assertions are never stored.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

FORMAT = "origin-architect-lessons"
VERSION = 1
MAX_LESSONS = 500
MAX_TEXT = 1200


def _text(value: Any, field: str, *, required: bool = True) -> str:
    if not isinstance(value, str) or (required and not value.strip()):
        raise ValueError(f"{field} must be non-empty text")
    return value.strip()[:MAX_TEXT]


def classify_failure(diagnostic: str) -> str:
    """Classify common compiler/runtime feedback without retaining source excerpts."""
    value = diagnostic.casefold()
    if any(token in value for token in ("syntaxerror", "syntax error", "expected ';'", "parse error")):
        return "syntax"
    if any(token in value for token in ("cannot find symbol", "undefined reference", "unresolved external", "nameerror", "not defined")):
        return "missing_symbol"
    if any(token in value for token in ("typeerror", "incompatible types", "cannot convert", "invalid conversion")):
        return "type_mismatch"
    if any(token in value for token in ("assertionerror", "assertion failed", "test failed", "expected", "actual")):
        return "behavior_mismatch"
    if any(token in value for token in ("segmentation fault", "nullreferenceexception", "null pointer", "indexerror", "out of range")):
        return "runtime_error"
    if any(token in value for token in ("timeout", "timed out", "time limit")):
        return "performance_or_timeout"
    if any(token in value for token in ("javac", "dotnet build", "g++", "compiler")):
        return "build_configuration"
    return "unclassified"


_DIAGNOSIS_ROOTS = {
    "syntax": "構文またはパーサー規則との不一致が疑われます。",
    "missing_symbol": "名前解決・宣言・import・リンク定義の不足が疑われます。",
    "type_mismatch": "公開インターフェース間の型または変換の不一致が疑われます。",
    "behavior_mismatch": "仕様の解釈、境界条件、分岐処理の不一致が疑われます。",
    "runtime_error": "実行時の状態、範囲、null、安全なオブジェクト寿命の問題が疑われます。",
    "performance_or_timeout": "計算量、反復処理、または実行時間制限が原因の可能性があります。",
    "build_configuration": "言語バージョン、entry point、ファイル構成、ビルド設定の不一致が疑われます。",
    "unclassified": "診断情報だけでは原因を分類できません。追加の再現情報が必要です。",
}
_DIAGNOSIS_CHECKS = {
    "syntax": ["最初に報告された構文エラーを確認する", "最小修正後に同じビルドを再実行する"],
    "missing_symbol": ["識別子の宣言・綴り・スコープを確認する", "import・namespace・リンク対象を確認する"],
    "type_mismatch": ["入力・戻り値・中間値の型を追跡する", "仕様で許可された安全な変換だけを行う"],
    "behavior_mismatch": ["期待値と実測値の差を再現する", "境界値と各分岐を独立して検証する"],
    "runtime_error": ["失敗した操作の直前の状態を記録する", "null・index・寿命・境界条件を確認する"],
    "performance_or_timeout": ["入力規模と実行時間を測定する", "計算量と重複処理を確認する"],
    "build_configuration": ["使用言語・コンパイラのバージョンを確認する", "entry pointとビルド対象ファイルを確認する"],
    "unclassified": ["失敗を最小入力で再現する", "追加の安全な診断ログを取得して再評価する"],
}


def diagnose_failure(diagnostic: str, *, status: str | None = None) -> dict[str, Any]:
    """Return a bounded root-cause hypothesis, never a claim of proven cause."""
    if not isinstance(diagnostic, str):
        raise TypeError("diagnostic must be text")
    if status is not None and not isinstance(status, str):
        raise TypeError("status must be text or None")
    failure_class = classify_failure(diagnostic)
    infrastructure_failure = status in {"sandbox_unavailable", "evaluator_error"}
    if infrastructure_failure:
        failure_class = "infrastructure_unavailable"
    elif status in {"timeout", "resource_limit_or_timeout"}:
        failure_class = "performance_or_timeout"
    lowered = diagnostic.casefold()
    signals = []
    if not infrastructure_failure:
        signals = [
            token for token in (
                "syntaxerror", "syntax error", "cannot find symbol", "undefined reference",
                "typeerror", "incompatible types", "assertionerror", "assertion failed",
                "expected", "actual", "indexerror", "segmentation fault", "timeout",
                "timed out", "compiler", "unresolved external",
            ) if token in lowered
        ]
    if status and status not in {"passed", "unknown"}:
        signals.insert(0, "status=" + status[:80])
    confidence = "medium" if len(signals) >= 2 else "low" if signals else "insufficient"
    return {
        "failure_class": failure_class,
        "suspected_root_cause": _DIAGNOSIS_ROOTS.get(failure_class, "評価基盤の障害が疑われます。"),
        "confidence": confidence,
        "supporting_signals": signals[:8],
        "recommended_checks": _DIAGNOSIS_CHECKS.get(failure_class, _DIAGNOSIS_CHECKS["unclassified"])[:4],
        "is_proven": False,
    }



def analyze_failure_evidence(
    diagnostic: str,
    *,
    status: str | None = None,
    language: str | None = None,
    max_hypotheses: int = 3,
) -> dict[str, Any]:
    """Build a bounded, falsifiable cause analysis from evaluator observations.

    The function separates observed signals from candidate explanations.
    It never labels a root cause as proven and never emits a repair as fact.
    """
    if not isinstance(diagnostic, str):
        raise TypeError("diagnostic must be text")
    if status is not None and not isinstance(status, str):
        raise TypeError("status must be text or None")
    if language is not None and (not isinstance(language, str) or not language.strip()):
        raise ValueError("language must be non-empty text or None")
    if isinstance(max_hypotheses, bool) or not isinstance(max_hypotheses, int) or not 1 <= max_hypotheses <= 5:
        raise ValueError("max_hypotheses must be between 1 and 5")

    base = diagnose_failure(diagnostic[:6000], status=status)
    failure_class = base["failure_class"]
    observed_signals = list(base["supporting_signals"])
    if status:
        observed_signals.insert(0, "evaluator_status=" + status[:80])

    hypotheses: list[dict[str, Any]] = [{
        "hypothesis_id": hashlib.sha256(
            f"{language or 'unknown'}|{failure_class}|primary".encode("utf-8")
        ).hexdigest()[:16],
        "failure_class": failure_class,
        "explanation": base["suspected_root_cause"],
        "priority": "primary",
        "supporting_observations": observed_signals[:6],
        "discriminating_checks": base["recommended_checks"][:4],
        "disconfirming_condition": (
            "If the same failure persists after the suspected boundary is independently "
            "verified, this explanation is insufficient."
        ),
        "is_proven": False,
    }]

    alternatives = {
        "syntax": ["build_configuration", "missing_symbol"],
        "missing_symbol": ["build_configuration", "type_mismatch"],
        "type_mismatch": ["behavior_mismatch", "missing_symbol"],
        "behavior_mismatch": ["runtime_error", "type_mismatch"],
        "runtime_error": ["behavior_mismatch", "performance_or_timeout"],
        "performance_or_timeout": ["runtime_error", "build_configuration"],
        "build_configuration": ["missing_symbol", "syntax"],
        "infrastructure_unavailable": ["performance_or_timeout", "unclassified"],
        "unclassified": ["behavior_mismatch", "runtime_error"],
    }
    for alternative in alternatives.get(failure_class, ["unclassified"]):
        if len(hypotheses) >= max_hypotheses:
            break
        hypotheses.append({
            "hypothesis_id": hashlib.sha256(
                f"{language or 'unknown'}|{alternative}|alternative".encode("utf-8")
            ).hexdigest()[:16],
            "failure_class": alternative,
            "explanation": _DIAGNOSIS_ROOTS.get(
                alternative, "別の原因が存在する可能性があります。"
            ),
            "priority": "alternative",
            "supporting_observations": [],
            "discriminating_checks": _DIAGNOSIS_CHECKS.get(
                alternative, _DIAGNOSIS_CHECKS["unclassified"]
            )[:3],
            "disconfirming_condition": (
                "The hypothesis should be deprioritized if its dedicated check passes "
                "while the original failure remains unchanged."
            ),
            "is_proven": False,
        })

    return {
        "format": "origin-architect-failure-analysis",
        "version": 1,
        "failure_class": failure_class,
        "observed_facts": {
            "evaluator_status": status or "unknown",
            "language": language or "unknown",
            "diagnostic_excerpt": diagnostic[-2400:],
            "signals": observed_signals[:8],
        },
        "hypotheses": hypotheses,
        "analysis_state": "hypotheses_only",
        "cause_proven": False,
        "repair_authorized": False,
        "recommended_next_action": (
            "Run a discriminating check for the leading hypothesis before selecting "
            "a repair. Preserve the original trusted tests."
        ),
    }


def evaluate_failure_hypothesis_evidence(
    analysis: Mapping[str, Any],
    observations: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Rank existing cause hypotheses using explicitly referenced observations.

    Observation references are caller-supplied labels, not authenticated proof.
    Contradictory observations remain visible and prevent definitive conclusions.
    """
    if not isinstance(analysis, Mapping) or analysis.get("format") != "origin-architect-failure-analysis":
        raise ValueError("analysis must be an Architect failure analysis")
    hypotheses = analysis.get("hypotheses")
    if not isinstance(hypotheses, list) or not hypotheses:
        raise ValueError("analysis must contain hypotheses")
    known: dict[str, Mapping[str, Any]] = {}
    for item in hypotheses:
        if not isinstance(item, Mapping):
            raise ValueError("hypotheses must be mappings")
        hypothesis_id = item.get("hypothesis_id")
        if not isinstance(hypothesis_id, str) or not hypothesis_id or hypothesis_id in known:
            raise ValueError("hypothesis IDs must be unique non-empty strings")
        known[hypothesis_id] = item
    if not isinstance(observations, list) or len(observations) > 100:
        raise ValueError("observations must be a list of at most 100 items")

    grouped: dict[str, list[dict[str, str]]] = {key: [] for key in known}
    seen_refs: set[tuple[str, str]] = set()
    for row in observations:
        if not isinstance(row, Mapping):
            raise ValueError("each observation must be a mapping")
        hypothesis_id = row.get("hypothesis_id")
        outcome = row.get("outcome")
        evidence_ref = row.get("evidence_ref")
        if not isinstance(hypothesis_id, str) or hypothesis_id not in known:
            raise ValueError("observation references an unknown hypothesis")
        if not isinstance(outcome, str) or outcome not in {"supports", "contradicts", "inconclusive"}:
            raise ValueError("outcome must be supports, contradicts, or inconclusive")
        if not isinstance(evidence_ref, str) or not evidence_ref.strip() or len(evidence_ref) > 160:
            raise ValueError("decisive observations require a bounded evidence_ref")
        identity = (hypothesis_id, evidence_ref.strip())
        if identity in seen_refs:
            raise ValueError("duplicate evidence_ref for a hypothesis")
        seen_refs.add(identity)
        grouped[hypothesis_id].append({
            "outcome": outcome,
            "evidence_ref": evidence_ref.strip(),
        })

    ranked = []
    for hypothesis_id, item in known.items():
        rows = grouped[hypothesis_id]
        supports = sum(row["outcome"] == "supports" for row in rows)
        contradicts = sum(row["outcome"] == "contradicts" for row in rows)
        inconclusive = sum(row["outcome"] == "inconclusive" for row in rows)
        if supports and contradicts:
            state = "mixed_evidence"
        elif supports:
            state = "supported_by_observations"
        elif contradicts:
            state = "weakened_by_observations"
        else:
            state = "unresolved"
        ranked.append({
            "hypothesis_id": hypothesis_id,
            "failure_class": item.get("failure_class", "unknown"),
            "evidence_state": state,
            "support_count": supports,
            "contradiction_count": contradicts,
            "inconclusive_count": inconclusive,
            "score": supports - contradicts,
            "evidence_refs": [row["evidence_ref"] for row in rows],
            "is_proven": False,
        })
    ranked.sort(key=lambda row: (
        -row["score"], -row["support_count"], row["contradiction_count"],
        row["hypothesis_id"],
    ))
    decisive = [row for row in ranked if row["score"] > 0]
    leading_id = None
    if decisive and (len(ranked) == 1 or decisive[0]["score"] > ranked[1]["score"]):
        leading_id = decisive[0]["hypothesis_id"]
    return {
        "format": "origin-architect-hypothesis-evaluation",
        "version": 1,
        "ranked_hypotheses": ranked,
        "leading_hypothesis_id": leading_id,
        "evaluation_state": "ranked_hypotheses" if observations else "insufficient_evidence",
        "cause_proven": False,
        "repair_authorized": False,
        "evidence_authority": "caller_asserted_not_authenticated",
        "human_review_required": True,
    }


_STRATEGIES = {
    "syntax": "Check parser/compiler diagnostics first; make the smallest syntax correction, then recompile.",
    "missing_symbol": "Check declarations, spelling, imports, namespaces, and linker-visible definitions before changing the algorithm.",
    "type_mismatch": "Trace input and return types across the public interface; use explicit, safe conversions only where requirements allow.",
    "behavior_mismatch": "Re-derive the required behavior from the specification, inspect boundary conditions, and verify each branch against examples.",
    "runtime_error": "Trace state and bounds at the failing operation; validate nullability, indexing, and object lifetime before rerunning.",
    "performance_or_timeout": "Inspect algorithmic complexity and repeated work; preserve correctness and respect the execution limits.",
    "build_configuration": "Check language version, entry point, file layout, and build assumptions without weakening the sandbox.",
    "unclassified": "Read the safe diagnostic carefully, isolate the smallest likely cause, and rerun the trusted evaluator.",
}


# These are deliberately language-neutral debugging principles, not syntax recipes.
# A lesson verified in one language can only suggest a hypothesis in another.
_TRANSFER_PRINCIPLES = {
    "syntax": (
        "Check the earliest parser diagnostic and make the smallest syntax-level change; "
        "then rerun the target language's compiler."
    ),
    "missing_symbol": (
        "Trace declaration, scope, import/namespace, and linkage boundaries before "
        "changing program behavior."
    ),
    "type_mismatch": (
        "Trace values across interface boundaries and preserve explicit type invariants; "
        "use only conversions allowed by the specification."
    ),
    "behavior_mismatch": (
        "Derive expected behavior from the specification, isolate boundary cases, and "
        "test each relevant branch independently."
    ),
    "runtime_error": (
        "Inspect state immediately before the failing operation and verify bounds, "
        "nullability, and resource/object lifetime."
    ),
    "performance_or_timeout": (
        "Measure work against input size, identify repeated computation, and preserve "
        "the required behavior while reducing unnecessary work."
    ),
    "build_configuration": (
        "Verify compiler/runtime version, entry point, source-file inclusion, and build "
        "configuration independently of the algorithm."
    ),
    "unclassified": (
        "Reproduce the smallest failing case and collect a discriminating diagnostic "
        "before choosing a repair."
    ),
}


def _signature(language: str, failure_class: str, diagnostic: str) -> str:
    # Keep only stable diagnostic tokens; remove paths, line numbers, addresses and long literals.
    normalized = diagnostic.casefold()
    normalized = re.sub(r"(?:[a-z0-9_./-]+\.(?:py|java|cs|cpp|h|hpp))(?::\d+)?", "<source>", normalized)
    normalized = re.sub(r":\d+(?::\d+)?", ":<line>", normalized)
    normalized = re.sub(r"0x[0-9a-f]+", "<address>", normalized)
    normalized = re.sub(r"\b\d{3,}\b", "<number>", normalized)
    tokens = re.findall(r"[a-z_]{3,}", normalized)
    stable = " ".join(tokens[:24])
    return hashlib.sha256(f"{language}|{failure_class}|{stable}".encode()).hexdigest()


_REVALIDATION_COUNTEREXAMPLES = {
    "syntax": "A minimal valid program with the same required behavior must still compile; reject fixes that only silence one parser message.",
    "missing_symbol": "A similarly named but out-of-scope symbol must not be accepted as the required declaration or dependency.",
    "type_mismatch": "Boundary values and incompatible input types must not be silently coerced into an incorrect result.",
    "behavior_mismatch": "At least one boundary or alternate-branch case must distinguish the intended behavior from a superficially passing example.",
    "runtime_error": "Empty, null, or boundary state must not trigger an invalid access or lifetime violation.",
    "performance_or_timeout": "A larger representative input must preserve correctness without exceeding the evaluator's resource limits.",
    "build_configuration": "A clean build with only declared source files and the configured toolchain must still succeed.",
    "unclassified": "A minimal reproducer and a deliberately varied input must produce enough evidence to distinguish competing explanations.",
}


class ArchitectLessonStore:
    """Small JSON knowledge base containing only verified repair patterns."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)

    def _read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError("Architect lesson store is unreadable or invalid JSON") from error
        if not isinstance(payload, dict) or payload.get("format") != FORMAT or payload.get("version") != VERSION:
            raise ValueError("unsupported Architect lesson store format")
        lessons = payload.get("lessons")
        if not isinstance(lessons, list) or len(lessons) > MAX_LESSONS:
            raise ValueError("invalid Architect lesson collection")
        for lesson in lessons:
            if not isinstance(lesson, dict) or lesson.get("verified") is not True:
                raise ValueError("lesson store contains an unverified entry")
            # Backward-compatible defaults for lessons written before outcome
            # aggregation was introduced.
            lesson.setdefault("success_count", 1)
            lesson.setdefault("successful_approaches", [])
            lesson.setdefault("verified_at", None)
            if lesson["verified_at"] is not None:
                if not isinstance(lesson["verified_at"], str):
                    raise ValueError("invalid verification timestamp")
                try:
                    parsed_verified_at = datetime.fromisoformat(lesson["verified_at"])
                except ValueError as error:
                    raise ValueError("invalid verification timestamp") from error
                if parsed_verified_at.tzinfo is None or parsed_verified_at.utcoffset() is None:
                    raise ValueError("verification timestamp must include a timezone")
            if not isinstance(lesson.get("repair_strategy"), str) or not lesson["repair_strategy"].strip() or len(lesson["repair_strategy"]) > MAX_TEXT:
                raise ValueError("invalid repair strategy")

            if (
                isinstance(lesson["success_count"], bool)
                or not isinstance(lesson["success_count"], int)
                or not 1 <= lesson["success_count"] <= 100000
                or not isinstance(lesson["successful_approaches"], list)
                or len(lesson["successful_approaches"]) > 8
                or any(
                    not isinstance(item, str) or not item.strip() or len(item) > 160
                    for item in lesson["successful_approaches"]
                )
            ):
                raise ValueError("lesson store contains invalid success history")
        return lessons

    def add_verified_lesson(
        self,
        *,
        language: str,
        category: str,
        diagnostic: str,
        evaluator_result: Mapping[str, Any],
        approach: str = "unspecified",
    ) -> dict[str, Any]:
        if not isinstance(evaluator_result, Mapping) or evaluator_result.get("passed") is not True:
            raise ValueError("only evaluator-passing repairs can become reusable lessons")
        if evaluator_result.get("status") != "passed":
            raise ValueError("verified lesson requires evaluator status 'passed'")
        language = _text(language, "language").lower()
        category = _text(category, "category").lower()
        diagnostic = _text(diagnostic, "diagnostic")
        approach = _text(approach, "approach")[:160]
        failure_class = classify_failure(diagnostic)
        signature = _signature(language, failure_class, diagnostic)
        lesson = {
            "id": signature[:16],
            "language": language,
            "category": category,
            "failure_class": failure_class,
            "failure_signature": signature,
            "repair_strategy": _STRATEGIES[failure_class],
            "success_count": 1,
            "successful_approaches": [approach],
            "verification": {
                "status": "passed",
                "return_code": evaluator_result.get("return_code"),
            },
            "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "verified": True,
        }
        lessons = self._read()
        existing = next((
            item for item in lessons
            if item.get("failure_signature") == signature
            and item.get("language") == language
            and item.get("category") == category
        ), None)
        if existing is None:
            lessons.append(lesson)
        else:
            existing["success_count"] = min(100000, existing["success_count"] + 1)
            approaches = existing["successful_approaches"]
            if approach not in approaches:
                approaches.append(approach)
                existing["successful_approaches"] = approaches[-8:]
            existing["verification"] = lesson["verification"]
            existing["verified_at"] = lesson["verified_at"]
        lessons = lessons[-MAX_LESSONS:]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump({"format": FORMAT, "version": VERSION, "lessons": lessons}, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return lesson


    @staticmethod
    def _contradictory_ids(lessons: list[dict[str, Any]]) -> tuple[set[str], list[dict[str, Any]]]:
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for item in lessons:
            key = (item.get("language", ""), item.get("category", ""), item.get("failure_signature", ""))
            groups.setdefault(key, []).append(item)
        conflicted: set[str] = set()
        conflicts = []
        for key, entries in groups.items():
            strategies = {entry.get("repair_strategy") for entry in entries}
            if len(strategies) > 1:
                ids = sorted(str(entry.get("id", "")) for entry in entries)
                conflicted.update(ids)
                conflicts.append({
                    "language": key[0], "category": key[1],
                    "failure_signature": key[2], "lesson_ids": ids,
                    "strategies": sorted(str(value) for value in strategies),
                    "status": "quarantined_until_reverified",
                })
        return conflicted, conflicts


    @staticmethod
    def _stale_ids(
        lessons: list[dict[str, Any]], *, max_age_days: int = 90,
        now: datetime | None = None,
    ) -> set[str]:
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None or current.utcoffset() is None:
            raise ValueError("now must be a timezone-aware datetime")
        current = current.astimezone(timezone.utc)
        stale = set()
        for item in lessons:
            verified_at = item.get("verified_at")
            if verified_at is None:
                stale.add(str(item.get("id", "")))
                continue
            timestamp = datetime.fromisoformat(verified_at).astimezone(timezone.utc)
            age = current - timestamp
            if age > timedelta(days=max_age_days) or age < timedelta(0):
                stale.add(str(item.get("id", "")))
        return stale

    def audit_knowledge(self, *, max_age_days: int = 90, now: datetime | None = None) -> dict[str, Any]:
        """Report stale and contradictory lessons; never silently refresh evidence."""
        if isinstance(max_age_days, bool) or not isinstance(max_age_days, int) or not 1 <= max_age_days <= 3650:
            raise ValueError("max_age_days must be between 1 and 3650")
        current = now or datetime.now(timezone.utc)
        if not isinstance(current, datetime) or current.tzinfo is None or current.utcoffset() is None:
            raise ValueError("now must be a timezone-aware datetime")
        current = current.astimezone(timezone.utc)
        lessons = self._read()
        stale_ids = self._stale_ids(lessons, max_age_days=max_age_days, now=current)
        stale = [
            {
                "lesson_id": item.get("id", ""),
                "language": item.get("language", ""),
                "failure_class": item.get("failure_class", ""),
                "reason": "missing_verification_timestamp" if item.get("verified_at") is None else "verification_expired_or_future",
            }
            for item in lessons if str(item.get("id", "")) in stale_ids
        ]
        quarantined, conflicts = self._contradictory_ids(lessons)
        return {
            "total_lessons": len(lessons),
            "fresh_lessons": len(lessons) - len(stale),
            "stale_lessons": stale,
            "contradictions": conflicts,
            "quarantined_lesson_ids": sorted(quarantined),
            "max_age_days": max_age_days,
            "checked_at": current.isoformat(timespec="seconds"),
        }




    def propose_revalidation_tasks(
        self, *, max_tasks: int = 20, max_age_days: int = 90,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Propose bounded host-evaluator checks; proposals are never verified knowledge."""
        if isinstance(max_tasks, bool) or not isinstance(max_tasks, int) or not 1 <= max_tasks <= 50:
            raise ValueError("max_tasks must be between 1 and 50")
        if isinstance(max_age_days, bool) or not isinstance(max_age_days, int) or not 1 <= max_age_days <= 3650:
            raise ValueError("max_age_days must be between 1 and 3650")
        current = now or datetime.now(timezone.utc)
        if not isinstance(current, datetime) or current.tzinfo is None or current.utcoffset() is None:
            raise ValueError("now must be a timezone-aware datetime")
        current = current.astimezone(timezone.utc)
        lessons = self._read()
        stale_ids = self._stale_ids(lessons, max_age_days=max_age_days, now=current)
        _, conflicts = self._contradictory_ids(lessons)
        by_id = {str(item.get("id", "")): item for item in lessons}
        tasks: list[dict[str, Any]] = []

        for lesson in lessons:
            lesson_id = str(lesson.get("id", ""))
            if lesson_id not in stale_ids:
                continue
            failure_class = lesson.get("failure_class", "unclassified")
            task = {
                "task_id": hashlib.sha256(
                    f"stale|{lesson_id}|{lesson.get('language', '')}".encode()
                ).hexdigest()[:16],
                "task_type": "revalidate_stale_lesson",
                "source_lesson_ids": [lesson_id],
                "target_language": lesson.get("language", ""),
                "category": lesson.get("category", ""),
                "failure_class": failure_class,
                "principle": _TRANSFER_PRINCIPLES.get(
                    failure_class, _TRANSFER_PRINCIPLES["unclassified"]
                ),
                "counterexample_hypothesis": _REVALIDATION_COUNTEREXAMPLES.get(
                    failure_class, _REVALIDATION_COUNTEREXAMPLES["unclassified"]
                ),
                "verification_requirements": [
                    "Create or select a fresh task that exercises the same failure class.",
                    "Include the counterexample hypothesis as a negative or boundary test.",
                    "Run the trusted host evaluator for the target language.",
                    "Refresh the lesson only after an independently reported passed result.",
                ],
                "evidence_status": "stale_evidence_requires_revalidation",
                "proposal_status": "proposed_unverified",
            }
            tasks.append(task)

        for conflict in conflicts:
            ids = [item_id for item_id in conflict["lesson_ids"] if item_id in by_id]
            if not ids:
                continue
            representative = by_id[ids[0]]
            failure_class = representative.get("failure_class", "unclassified")
            language = representative.get("language", "")
            task = {
                "task_id": hashlib.sha256(
                    ("conflict|" + "|".join(sorted(ids))).encode()
                ).hexdigest()[:16],
                "task_type": "resolve_contradictory_lessons",
                "source_lesson_ids": sorted(ids),
                "target_language": language,
                "category": representative.get("category", ""),
                "failure_class": failure_class,
                "principle": _TRANSFER_PRINCIPLES.get(
                    failure_class, _TRANSFER_PRINCIPLES["unclassified"]
                ),
                "counterexample_hypothesis": _REVALIDATION_COUNTEREXAMPLES.get(
                    failure_class, _REVALIDATION_COUNTEREXAMPLES["unclassified"]
                ),
                "verification_requirements": [
                    "Do not select either conflicting repair strategy by model preference.",
                    "Construct independent tests that distinguish the competing outcomes.",
                    "Run the trusted host evaluator for the target language.",
                    "Retain only a strategy supported by fresh evaluator evidence; otherwise keep all conflicting lessons quarantined.",
                ],
                "evidence_status": "contradictory_evidence_requires_resolution",
                "proposal_status": "proposed_unverified",
            }
            tasks.append(task)

        tasks.sort(key=lambda item: (
            0 if item["task_type"] == "resolve_contradictory_lessons" else 1,
            item["target_language"], item["category"], item["task_id"],
        ))
        return tasks[:max_tasks]


    def propose_principle_hypotheses(
        self, *, min_distinct_languages: int = 2, min_successes: int = 3,
        max_hypotheses: int = 20,
    ) -> list[dict[str, Any]]:
        """Aggregate fresh, non-conflicting evidence into unverified principles."""
        for name, value, minimum, maximum in (
            ("min_distinct_languages", min_distinct_languages, 2, 10),
            ("min_successes", min_successes, 2, 100000),
            ("max_hypotheses", max_hypotheses, 1, 50),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
                raise ValueError(f"{name} is outside the supported range")
        lessons = self._read()
        quarantined, _ = self._contradictory_ids(lessons)
        stale = self._stale_ids(lessons)
        groups: dict[str, list[dict[str, Any]]] = {}
        for item in lessons:
            failure_class = item.get("failure_class", "unclassified")
            if (item.get("verified") is True and item.get("id", "") not in quarantined
                    and item.get("id", "") not in stale and failure_class in _TRANSFER_PRINCIPLES):
                groups.setdefault(failure_class, []).append(item)
        hypotheses = []
        for failure_class, evidence in groups.items():
            languages = sorted({item.get("language", "") for item in evidence if item.get("language")})
            success_count = sum(item.get("success_count", 1) for item in evidence)
            if len(languages) < min_distinct_languages or success_count < min_successes:
                continue
            lesson_ids = sorted({str(item.get("id", "")) for item in evidence})
            categories = sorted({item.get("category", "") for item in evidence if item.get("category")})
            hypothesis_id = hashlib.sha256(
                (failure_class + "|" + "|".join(languages) + "|" + "|".join(lesson_ids)).encode()
            ).hexdigest()[:16]
            hypotheses.append({
                "hypothesis_id": hypothesis_id, "failure_class": failure_class,
                "principle": _TRANSFER_PRINCIPLES[failure_class],
                "source_languages": languages, "categories": categories,
                "source_lesson_ids": lesson_ids, "distinct_lesson_count": len(lesson_ids),
                "successful_evaluation_count": success_count,
                "counterexample_hypothesis": _REVALIDATION_COUNTEREXAMPLES.get(
                    failure_class, _REVALIDATION_COUNTEREXAMPLES["unclassified"]),
                "verification_requirements": [
                    "Generate fresh tasks that exercise this principle in each target language.",
                    "Include a counterexample or boundary case that could falsify the principle.",
                    "Evaluate each target-language task with its trusted host evaluator.",
                    "Keep this candidate unverified unless independent evaluator evidence supports it.",
                ],
                "evidence_status": "source_lessons_host_verified",
                "hypothesis_status": "proposed_unverified", "is_verified_principle": False,
            })
        hypotheses.sort(key=lambda item: (
            -item["successful_evaluation_count"], -item["distinct_lesson_count"], item["failure_class"]))
        return hypotheses[:max_hypotheses]

    def propose_principle_challenges(
        self, *, max_tasks: int = 20, min_distinct_languages: int = 2,
        min_successes: int = 3,
    ) -> list[dict[str, Any]]:
        """Turn evidence-backed principle hypotheses into falsifiable test proposals.

        These are specifications for fresh host-evaluated tasks, not executable
        tests and never verified knowledge.
        """
        if isinstance(max_tasks, bool) or not isinstance(max_tasks, int) or not 1 <= max_tasks <= 50:
            raise ValueError("max_tasks must be between 1 and 50")
        hypotheses = self.propose_principle_hypotheses(
            min_distinct_languages=min_distinct_languages,
            min_successes=min_successes,
            max_hypotheses=max_tasks,
        )
        challenge_templates = {
            "syntax": [
                ("minimal_valid_program", "Keep the required behavior but remove unrelated syntax.", "The smallest valid form compiles without unrelated edits."),
                ("nearby_invalid_variant", "Introduce one controlled syntax violation.", "The evaluator distinguishes the invalid variant from the valid program."),
            ],
            "missing_symbol": [
                ("scope_boundary", "Place a similarly named symbol outside the required scope.", "Only the correctly scoped declaration resolves."),
                ("dependency_boundary", "Remove or rename one declared dependency.", "The build identifies the missing dependency without accepting an unrelated symbol."),
            ],
            "type_mismatch": [
                ("boundary_type", "Use a boundary value at the public interface.", "The implementation preserves the declared type contract."),
                ("invalid_conversion", "Use an incompatible type that must not be silently coerced.", "The evaluator rejects or safely handles the incompatible value as specified."),
            ],
            "behavior_mismatch": [
                ("boundary_behavior", "Exercise empty, minimum, maximum, or boundary input.", "The output follows the specification at the boundary."),
                ("alternate_branch", "Choose an input that exercises a different conditional branch.", "The alternate branch follows the same stated contract."),
                ("near_miss_counterexample", "Use a superficially similar input with a meaningfully different expected result.", "The implementation does not overgeneralize from the original passing example."),
            ],
            "runtime_error": [
                ("empty_or_null_state", "Exercise empty or nullable state where the contract permits it.", "No invalid access or lifetime violation occurs."),
                ("range_boundary", "Exercise the first and last valid index and one invalid boundary.", "Valid boundaries work and invalid access is handled according to contract."),
            ],
            "performance_or_timeout": [
                ("scaled_input", "Increase input size while preserving the same semantic requirements.", "Correctness is preserved within declared resource limits."),
                ("repeated_work", "Use data that exposes repeated computation.", "The implementation avoids pathological repeated work without changing results."),
            ],
            "build_configuration": [
                ("clean_build", "Build using only declared files and the configured toolchain.", "A clean isolated build succeeds."),
                ("entry_point_boundary", "Verify the declared entry point and file inclusion independently.", "The build uses the intended entry point and source set."),
            ],
            "unclassified": [
                ("minimal_reproducer", "Reduce the case to the smallest input that still reproduces the issue.", "The result is stable and produces a discriminating diagnostic."),
                ("controlled_variation", "Change one input factor at a time.", "The observed outcome distinguishes competing explanations."),
            ],
        }
        tasks = []
        for hypothesis in hypotheses:
            failure_class = hypothesis["failure_class"]
            cases = challenge_templates.get(failure_class, challenge_templates["unclassified"])
            tasks.append({
                "challenge_id": hashlib.sha256(
                    ("challenge|" + hypothesis["hypothesis_id"]).encode()
                ).hexdigest()[:16],
                "task_type": "falsify_principle_hypothesis",
                "hypothesis_id": hypothesis["hypothesis_id"],
                "source_lesson_ids": list(hypothesis["source_lesson_ids"]),
                "target_languages": list(hypothesis["source_languages"]),
                "failure_class": failure_class,
                "principle_under_test": hypothesis["principle"],
                "challenge_cases": [
                    {
                        "case_id": case_id,
                        "variation": variation,
                        "expected_property": expected,
                    }
                    for case_id, variation, expected in cases
                ],
                "required_evaluation": [
                    "Generate fresh target-language tasks from each challenge case.",
                    "Keep the trusted test harness separate from model-generated source code.",
                    "Run every case through the independent host evaluator.",
                    "Treat any reproducible counterexample as evidence against the proposed generalization.",
                    "Do not promote or rewrite verified lessons from this proposal alone.",
                ],
                "proposal_status": "proposed_unverified",
                "hypothesis_status": "proposed_unverified",
                "is_verified": False,
                "automatic_execution": False,
            })
        return tasks[:max_tasks]

    def retrieve_for_task(
        self, *, language: str, category: str, limit: int = 5
    ) -> list[dict[str, Any]]:
        """Retrieve verified repair strategies relevant to a task before diagnosis.

        Exact-category lessons rank first; other lessons for the same language
        remain available as general guidance. No unverified records are returned.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10:
            raise ValueError("limit must be between 1 and 10")
        language = _text(language, "language").lower()
        category = _text(category, "category").lower()
        all_lessons = self._read()
        quarantined, _ = self._contradictory_ids(all_lessons)
        stale = self._stale_ids(all_lessons)
        lessons = [
            item for item in all_lessons
            if item.get("verified") is True
            and item.get("language") == language
            and item.get("id", "") not in quarantined
            and item.get("id", "") not in stale
        ]
        lessons.sort(key=lambda item: (
            item.get("category") != category,
            item.get("failure_class", ""),
            item.get("id", ""),
        ))
        return [
            {
                "failure_class": item["failure_class"],
                "repair_strategy": item["repair_strategy"],
                "success_count": item.get("success_count", 1),
                "successful_approaches": list(item.get("successful_approaches", [])),
                "verification": dict(item["verification"]),
                "category_match": item["category"] == category,
            }
            for item in lessons[:limit]
        ]


    def retrieve_transfer_hints_for_task(
        self, *, language: str, category: str, limit: int = 5
    ) -> list[dict[str, Any]]:
        """Return cross-language principles as explicitly unverified target hints.

        A passing evaluation proves only that the source-language task passed.
        This method therefore emits deterministic general principles, never the
        source lesson's verified repair claim or approach labels.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10:
            raise ValueError("limit must be between 1 and 10")
        language = _text(language, "language").lower()
        category = _text(category, "category").lower()
        all_lessons = self._read()
        quarantined, _ = self._contradictory_ids(all_lessons)
        stale = self._stale_ids(all_lessons)
        source_lessons = [
            item for item in all_lessons
            if item.get("verified") is True
            and item.get("language") != language
            and item.get("failure_class") in _TRANSFER_PRINCIPLES
            and item.get("id", "") not in quarantined
            and item.get("id", "") not in stale
        ]
        source_lessons.sort(key=lambda item: (
            item.get("category") != category,
            -item.get("success_count", 1),
            item.get("language", ""),
            item.get("failure_class", ""),
        ))
        grouped: dict[str, dict[str, Any]] = {}
        for item in source_lessons:
            failure_class = item["failure_class"]
            hint = grouped.setdefault(failure_class, {
                "failure_class": failure_class,
                "principle": _TRANSFER_PRINCIPLES[failure_class],
                "source_languages": [],
                "source_evidence_count": 0,
                "category_match": False,
            })
            source_language = item["language"]
            if source_language not in hint["source_languages"]:
                hint["source_languages"].append(source_language)
            hint["source_evidence_count"] = min(
                1000000, hint["source_evidence_count"] + item.get("success_count", 1)
            )
            hint["category_match"] = hint["category_match"] or item.get("category") == category
        return [
            {
                **hint,
                "target_language": language,
                "evidence_status": "verified_in_source_language_only",
                "target_language_verified": False,
                "use_as": "hypothesis_only_retest_with_target_language_host_evaluator",
            }
            for hint in sorted(
                grouped.values(),
                key=lambda item: (not item["category_match"], item["failure_class"]),
            )[:limit]
        ]

    def retrieve(self, *, language: str, category: str, diagnostic: str, limit: int = 3) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10:
            raise ValueError("limit must be between 1 and 10")
        lessons = self._read()
        failure_class = classify_failure(diagnostic)
        quarantined, _ = self._contradictory_ids(lessons)
        stale = self._stale_ids(lessons)
        matches = [
            item for item in lessons
            if item.get("verified") is True
            and item.get("language") == language.lower()
            and item.get("failure_class") == failure_class
            and item.get("id", "") not in quarantined
            and item.get("id", "") not in stale
        ]
        matches.sort(key=lambda item: (item.get("category") != category.lower(), item.get("id", "")))
        return [
            {
                "failure_class": item["failure_class"],
                "repair_strategy": item["repair_strategy"],
                "success_count": item.get("success_count", 1),
                "successful_approaches": list(item.get("successful_approaches", [])),
                "verification": dict(item["verification"]),
            }
            for item in matches[:limit]
        ]
