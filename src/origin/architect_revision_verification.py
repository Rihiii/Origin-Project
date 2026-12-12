"""Explicit, adapter-driven verification for Architect principle revisions.

This module never executes candidate source code itself. Trusted host adapters
own test materialization, sandboxing, timeouts, and independent-evaluator
identity. The coordinator binds adapter output to the candidate and case.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from typing import Any

from .architect_principle_review import compare_principle_revision_candidates
from .polyglot_runner import evaluate_polyglot_project_sandboxed, normalize_language, validate_polyglot_project

_HEX = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_STATUSES = {"supports", "counterexample_found", "inconclusive"}
_REQUIRED_SPLIT = "principle_revision_validation"
_MAX_REVISION_CANDIDATES = 32
_MAX_VALIDATION_CASES_PER_CANDIDATE = 20
_MAX_CONFIGURED_EVALUATORS = 10


def _validate_candidates(candidates: list[Mapping[str, Any]]) -> None:
    if not isinstance(candidates, list):
        raise TypeError("candidates must be a list")
    if len(candidates) > _MAX_REVISION_CANDIDATES:
        raise ValueError(f"candidate count must not exceed {_MAX_REVISION_CANDIDATES}")
    seen: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise TypeError("each candidate must be a mapping")
        candidate_id = candidate.get("candidate_id")
        cases = candidate.get("validation_cases")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id must be non-empty text")
        if candidate_id in seen:
            raise ValueError("candidate IDs must be unique")
        seen.add(candidate_id)
        if candidate.get("is_verified") is not False:
            raise ValueError("only explicitly unverified candidates may be evaluated")
        if candidate.get("automatic_execution") is not False:
            raise ValueError("automatic execution must remain disabled")
        if candidate.get("automatic_knowledge_promotion") is not False:
            raise ValueError("automatic knowledge promotion must remain disabled")
        if candidate.get("proposal_status", "proposed_unverified") != "proposed_unverified":
            raise ValueError("candidate is not a proposed_unverified revision")
        if not isinstance(cases, list) or not cases:
            raise ValueError("candidate must define validation cases")
        if len(cases) > _MAX_VALIDATION_CASES_PER_CANDIDATE:
            raise ValueError(
                f"validation cases per candidate must not exceed {_MAX_VALIDATION_CASES_PER_CANDIDATE}"
            )
        case_keys: set[tuple[str, str, str]] = set()
        for case in cases:
            if not isinstance(case, Mapping):
                raise ValueError("validation case must be a mapping")
            language, case_id = case.get("language"), case.get("case_id")
            split = case.get("evaluation_split")
            if not all(isinstance(value, str) and value.strip() for value in (language, case_id, split)):
                raise ValueError("validation case requires language, case_id, and evaluation_split")
            if split != _REQUIRED_SPLIT:
                raise ValueError("revision cases must use principle_revision_validation")
            key = (language, case_id, split)
            if key in case_keys:
                raise ValueError("candidate validation cases must be unique")
            case_keys.add(key)


def create_principle_revision_candidate_provider(
    lesson_store: Any,
    principle_review_store: Any,
    *,
    max_challenges: int = 8,
    max_candidates: int = 8,
) -> Callable[[Mapping[str, Any], Mapping[str, Any]], list[dict[str, Any]]]:
    """Discover bounded revision candidates from challenged, evidence-backed principles.

    Only challenges whose review decision is exactly challenged can produce
    candidates. The provider forwards conditional, unverified proposals and
    never infers a correction from the counterexample.
    """
    if not callable(getattr(lesson_store, "propose_principle_challenges", None)):
        raise TypeError("lesson_store must provide propose_principle_challenges")
    if not callable(getattr(principle_review_store, "assess", None)):
        raise TypeError("principle_review_store must provide assess")
    if not callable(getattr(principle_review_store, "propose_principle_revisions", None)):
        raise TypeError("principle_review_store must provide propose_principle_revisions")
    for name, value, upper in (
        ("max_challenges", max_challenges, 50),
        ("max_candidates", max_candidates, 8),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= upper:
            raise ValueError(f"{name} must be between 1 and {upper}")

    def provide(
        task: Mapping[str, Any], reasoning_result: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        if not isinstance(task, Mapping) or not isinstance(reasoning_result, Mapping):
            raise TypeError("task and reasoning_result must be mappings")
        challenges = lesson_store.propose_principle_challenges(max_tasks=max_challenges)
        if not isinstance(challenges, list):
            raise TypeError("lesson_store challenge provider must return a list")
        candidates: list[dict[str, Any]] = []
        seen: set[str] = set()
        for challenge in challenges[:max_challenges]:
            if not isinstance(challenge, Mapping):
                raise ValueError("principle challenge must be a mapping")
            challenge_id = challenge.get("challenge_id")
            if not isinstance(challenge_id, str) or not challenge_id.strip():
                raise ValueError("principle challenge requires a non-empty challenge_id")
            assessment = principle_review_store.assess(challenge_id)
            if not isinstance(assessment, Mapping):
                raise ValueError("principle review assessment must be a mapping")
            if assessment.get("decision") != "challenged":
                continue
            proposals = principle_review_store.propose_principle_revisions(challenge_id)
            if not isinstance(proposals, list):
                raise ValueError("revision proposal store must return a list")
            for proposal in proposals:
                if not isinstance(proposal, Mapping):
                    raise ValueError("revision proposal must be a mapping")
                candidate = dict(proposal)
                candidate_id = candidate.get("candidate_id")
                if not isinstance(candidate_id, str) or not candidate_id.strip():
                    raise ValueError("revision proposal requires a candidate_id")
                if candidate_id in seen:
                    continue
                _validate_candidates([candidate])
                seen.add(candidate_id)
                candidates.append(candidate)
                if len(candidates) >= max_candidates:
                    return candidates
        return candidates

    return provide


def run_principle_revision_verification(
    candidates: list[Mapping[str, Any]],
    evaluators: Mapping[str, Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]]],
    *,
    min_independent_evaluators: int = 2,
    max_evaluations: int = 400,
) -> dict[str, Any]:
    """Run explicitly requested candidate cases through configured host adapters.

    Each adapter receives a candidate and one structured case definition. It
    must materialize fresh executable tests and enforce its own sandbox and
    timeout. The adapter returns only status, task_set_sha256, and result_digest.
    Evaluator IDs are assigned by this coordinator from the configured mapping
    key; adapters cannot self-assign another evaluator identity.
    """
    if not isinstance(evaluators, Mapping):
        raise TypeError("evaluators must map trusted evaluator IDs to adapter callables")
    _validate_candidates(candidates)
    if isinstance(min_independent_evaluators, bool) or not isinstance(min_independent_evaluators, int) or not 2 <= min_independent_evaluators <= 10:
        raise ValueError("min_independent_evaluators must be between 2 and 10")
    if isinstance(max_evaluations, bool) or not isinstance(max_evaluations, int) or not 1 <= max_evaluations <= 10_000:
        raise ValueError("max_evaluations must be between 1 and 10000")

    configured: list[tuple[str, Callable[..., Any]]] = []
    for evaluator_id, adapter in evaluators.items():
        if not isinstance(evaluator_id, str) or not evaluator_id.strip():
            raise ValueError("evaluator IDs must be non-empty strings")
        if not callable(adapter):
            raise TypeError(f"adapter for {evaluator_id!r} must be callable")
        configured.append((evaluator_id, adapter))
    if len(configured) > _MAX_CONFIGURED_EVALUATORS:
        raise ValueError(f"configured evaluators must not exceed {_MAX_CONFIGURED_EVALUATORS}")
    planned_evaluations = sum(len(item["validation_cases"]) for item in candidates) * len(configured)
    if planned_evaluations > max_evaluations:
        raise ValueError("planned evaluation count exceeds max_evaluations")

    evaluations: list[dict[str, Any]] = []
    adapter_errors: list[dict[str, str]] = []
    for candidate in candidates:
        for case in candidate["validation_cases"]:
            for evaluator_id, adapter in configured:
                context = {
                    "candidate_id": candidate["candidate_id"],
                    "evaluator_id": evaluator_id,
                    "language": case["language"],
                    "case_id": case["case_id"],
                }
                try:
                    raw = adapter(candidate, case)
                except TimeoutError:
                    adapter_errors.append(context | {"error": "adapter_timeout"})
                    continue
                except Exception as error:
                    adapter_errors.append(context | {"error": "adapter_error", "detail": type(error).__name__})
                    continue
                if not isinstance(raw, Mapping):
                    adapter_errors.append(context | {"error": "invalid_adapter_result"})
                    continue
                status = raw.get("status")
                task_digest = raw.get("task_set_sha256")
                result_digest = raw.get("result_digest")
                if not isinstance(status, str) or status not in _ALLOWED_STATUSES:
                    adapter_errors.append(context | {"error": "invalid_status"})
                    continue
                if not isinstance(task_digest, str) or not _HEX.fullmatch(task_digest):
                    adapter_errors.append(context | {"error": "invalid_task_set_digest"})
                    continue
                if not isinstance(result_digest, str) or not _HEX.fullmatch(result_digest):
                    adapter_errors.append(context | {"error": "invalid_result_digest"})
                    continue
                evaluations.append({
                    "candidate_id": candidate["candidate_id"],
                    "evaluation_source": "host_independent",
                    "evaluator_id": evaluator_id,
                    "language": case["language"],
                    "case_id": case["case_id"],
                    "evaluation_split": case["evaluation_split"],
                    "status": status,
                    "task_set_sha256": task_digest,
                    "result_digest": result_digest,
                })

    comparison = compare_principle_revision_candidates(
        candidates, evaluations,
        min_independent_evaluators=min_independent_evaluators,
    )
    return {
        "format": "origin-architect-principle-revision-verification",
        "version": 1,
        "execution_mode": "explicit_adapter_invocation",
        "candidate_count": len(candidates),
        "configured_evaluator_count": len(configured),
        "planned_evaluation_count": planned_evaluations,
        "max_evaluations": max_evaluations,
        "evaluation_count": len(evaluations),
        "adapter_error_count": len(adapter_errors),
        "evaluations": evaluations,
        "adapter_errors": adapter_errors,
        "comparison": comparison,
        "is_verified": False,
        "automatic_execution": False,
        "automatic_knowledge_promotion": False,
        "security_boundary": (
            "The coordinator does not execute source code or authenticate evaluator identities. "
            "Configured adapter IDs are trusted labels; adapter owners must enforce evaluator "
            "independence, fresh test definitions, sandbox isolation, and execution timeouts."
        ),
    }


def create_revision_specification_builder(
    specification_generator: Callable[[Mapping[str, Any], str], Mapping[str, Any]],
) -> Callable[[Mapping[str, Any], str], dict[str, Any]]:
    """Build a structured, unverified implementation specification for a revision.

    The injected backend must return explicit requirements. This boundary checks
    completeness and candidate/case binding; it does not establish correctness.
    """
    required_text_lists = (
        "objective", "affected_files", "target_symbols", "preconditions",
        "postconditions", "constraints",
    )

    if not callable(specification_generator):
        raise TypeError("specification_generator must be callable")

    def build(candidate: Mapping[str, Any], raw_language: str) -> dict[str, Any]:
        if not isinstance(candidate, Mapping):
            raise TypeError("candidate must be a mapping")
        candidate_id = candidate.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id must be non-empty text")
        if candidate.get("is_verified") is not False:
            raise ValueError("only explicitly unverified proposals may be specified")
        if candidate.get("automatic_execution") is not False:
            raise ValueError("automatic execution must remain disabled")
        language = normalize_language(raw_language)
        validation_cases = candidate.get("validation_cases")
        if not isinstance(validation_cases, list) or not validation_cases:
            raise ValueError("candidate must declare validation cases")
        matching_cases = [
            item for item in validation_cases
            if isinstance(item, Mapping) and item.get("language") == language
        ]
        if not matching_cases:
            raise ValueError("candidate has no validation cases for the requested language")
        case_ids = [item.get("case_id") for item in matching_cases]
        if any(not isinstance(item, str) or not item.strip() for item in case_ids):
            raise ValueError("candidate validation case IDs are invalid")
        if len(set(case_ids)) != len(case_ids):
            raise ValueError("candidate validation case IDs must be unique")

        raw_spec = specification_generator(candidate, language)
        if not isinstance(raw_spec, Mapping):
            raise ValueError("specification generator must return a mapping")
        if raw_spec.get("candidate_id") != candidate_id:
            raise ValueError("specification candidate_id does not match the proposal")
        if normalize_language(raw_spec.get("language")) != language:
            raise ValueError("specification language does not match the requested language")

        normalized: dict[str, Any] = {
            "candidate_id": candidate_id,
            "language": language,
        }
        for field in required_text_lists:
            value = raw_spec.get(field)
            if isinstance(value, str):
                values = [value]
            elif isinstance(value, list):
                values = value
            else:
                raise ValueError(f"specification {field} must be non-empty text or a text list")
            if not values or any(not isinstance(item, str) or not item.strip() for item in values):
                raise ValueError(f"specification {field} must contain non-empty text")
            normalized[field] = list(dict.fromkeys(item.strip() for item in values))

        declared_case_ids = raw_spec.get("validation_case_ids")
        if not isinstance(declared_case_ids, list) or not declared_case_ids:
            raise ValueError("specification validation_case_ids must be a non-empty list")
        if any(not isinstance(item, str) or not item for item in declared_case_ids):
            raise ValueError("specification validation_case_ids are invalid")
        if len(set(declared_case_ids)) != len(declared_case_ids):
            raise ValueError("specification validation_case_ids must be unique")
        if set(declared_case_ids) != set(case_ids):
            raise ValueError("specification validation cases do not match the candidate")
        normalized["validation_case_ids"] = sorted(declared_case_ids)

        assumptions = raw_spec.get("unresolved_assumptions", [])
        if not isinstance(assumptions, list) or any(
            not isinstance(item, str) or not item.strip() for item in assumptions
        ):
            raise ValueError("specification unresolved_assumptions must be a text list")
        normalized["unresolved_assumptions"] = list(dict.fromkeys(
            item.strip() for item in assumptions
        ))
        canonical = json.dumps(
            normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        return {
            **normalized,
            "specification_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "specification_status": "proposed_unverified",
            "execution_authorized": False,
            "automatic_knowledge_promotion": False,
        }

    return build


def create_revision_artifact_builder(
    artifact_generator: Callable[[Mapping[str, Any], str], Mapping[str, str]],
    *,
    max_files: int = 40,
    max_bytes: int = 256_000,
) -> Callable[[Mapping[str, Any], str], dict[str, Any]]:
    """Wrap a trusted generation backend with strict artifact validation.

    The backend receives an unverified proposal and one canonical language.
    It must return explicit path-to-source implementation files. This wrapper
    does not execute code, invent tests, or infer code from proposal prose.
    """
    from pathlib import PurePosixPath

    if not callable(artifact_generator):
        raise TypeError("artifact_generator must be callable")
    if isinstance(max_files, bool) or not isinstance(max_files, int) or not 1 <= max_files <= 100:
        raise ValueError("max_files must be between 1 and 100")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or not 1 <= max_bytes <= 1_000_000:
        raise ValueError("max_bytes must be between 1 and 1000000")

    extensions = {
        "python": {".py"},
        "java": {".java"},
        "csharp": {".cs"},
        "cpp": {".h", ".hpp", ".hh", ".c", ".cc", ".cpp"},
    }

    def build(candidate: Mapping[str, Any], raw_language: str) -> dict[str, Any]:
        if not isinstance(candidate, Mapping):
            raise TypeError("candidate must be a mapping")
        candidate_id = candidate.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id must be non-empty text")
        if candidate.get("is_verified") is not False:
            raise ValueError("only explicitly unverified proposals may be materialized")
        if candidate.get("automatic_execution") is not False:
            raise ValueError("automatic execution must remain disabled")
        language = normalize_language(raw_language)
        generated = artifact_generator(candidate, language)
        if not isinstance(generated, Mapping) or not generated:
            raise ValueError("artifact generator must return a non-empty file mapping")
        if len(generated) > max_files:
            raise ValueError("generated artifact exceeds max_files")
        normalized: dict[str, str] = {}
        total_bytes = 0
        for raw_path, content in generated.items():
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError("generated paths must be non-empty strings")
            if "\\" in raw_path or "\x00" in raw_path:
                raise ValueError("generated path contains an unsafe character")
            path = PurePosixPath(raw_path)
            if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
                raise ValueError("generated path must stay inside the project root")
            canonical = path.as_posix()
            if canonical.startswith("__origin_tests__/"):
                raise ValueError("generated implementation cannot contain reserved test files")
            if path.suffix.lower() not in extensions[language]:
                raise ValueError(f"unsupported {language} source extension: {canonical}")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("generated source files must contain non-empty text")
            if canonical in normalized:
                raise ValueError("generated artifact contains duplicate canonical paths")
            normalized[canonical] = content
            total_bytes += len(content.encode("utf-8"))
            if total_bytes > max_bytes:
                raise ValueError("generated artifact exceeds max_bytes")
        normalized = dict(sorted(normalized.items()))
        manifest = {
            "format": "origin-architect-revision-implementation",
            "version": 1,
            "candidate_id": candidate_id,
            "language": language,
            "files": normalized,
        }
        artifact_digest = hashlib.sha256(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return {
            "candidate_id": candidate_id,
            "language": language,
            "implementation_files": normalized,
            "artifact_sha256": artifact_digest,
            "artifact_status": "generated_unverified",
            "execution_authorized": False,
        }

    return build



def create_revision_generation_pipeline(
    specification_builder: Callable[[Mapping[str, Any], str], Mapping[str, Any]],
    artifact_builder: Callable[[Mapping[str, Any], str], Mapping[str, Any]],
) -> Callable[[Mapping[str, Any], str], dict[str, Any]]:
    """Connect specification validation to guarded source-artifact generation.

    Both builders must be independently configured. The artifact backend
    receives the candidate augmented with the validated specification. This
    pipeline does not execute, test, verify, or promote generated source.
    """
    if not callable(specification_builder) or not callable(artifact_builder):
        raise TypeError("specification_builder and artifact_builder must be callable")

    def generate(candidate: Mapping[str, Any], raw_language: str) -> dict[str, Any]:
        if not isinstance(candidate, Mapping):
            raise TypeError("candidate must be a mapping")
        candidate_id = candidate.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id must be non-empty text")
        language = normalize_language(raw_language)
        specification = specification_builder(candidate, language)
        if not isinstance(specification, Mapping):
            raise ValueError("specification builder must return a mapping")
        if specification.get("candidate_id") != candidate_id:
            raise ValueError("specification candidate_id does not match the proposal")
        if specification.get("language") != language:
            raise ValueError("specification language does not match the requested language")
        if specification.get("specification_status") != "proposed_unverified":
            raise ValueError("specification must remain proposed_unverified")
        if specification.get("execution_authorized") is not False:
            raise ValueError("specification must not authorize execution")
        if not _HEX.fullmatch(str(specification.get("specification_sha256", ""))):
            raise ValueError("specification must include a valid SHA-256 digest")
        enriched_candidate = dict(candidate)
        enriched_candidate["implementation_specification"] = dict(specification)
        artifact = artifact_builder(enriched_candidate, language)
        if not isinstance(artifact, Mapping):
            raise ValueError("artifact builder must return a mapping")
        if artifact.get("candidate_id") != candidate_id or artifact.get("language") != language:
            raise ValueError("generated artifact identity does not match the proposal")
        if artifact.get("artifact_status") != "generated_unverified":
            raise ValueError("generated artifact must remain generated_unverified")
        if artifact.get("execution_authorized") is not False:
            raise ValueError("generated artifact must not authorize execution")
        if not _HEX.fullmatch(str(artifact.get("artifact_sha256", ""))):
            raise ValueError("generated artifact must include a valid SHA-256 digest")
        implementation_files = artifact.get("implementation_files")
        if not isinstance(implementation_files, Mapping) or not implementation_files:
            raise ValueError("generated artifact must include implementation files")
        return {
            "candidate_id": candidate_id,
            "language": language,
            "specification": dict(specification),
            "artifact": dict(artifact),
            "pipeline_status": "generated_unverified",
            "execution_authorized": False,
            "automatic_knowledge_promotion": False,
        }

    return generate



def create_manifest_revision_task_materializer(
    trusted_test_catalog: Mapping[str, Mapping[str, Mapping[str, str]]],
) -> Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]]:
    """Create a fail-closed materializer from explicit code artifacts and trusted tests.

    The candidate must provide implementation_files[canonical_language]. Test
    harnesses come only from the separately supplied trusted catalog, keyed by
    case_id and canonical language. Candidate-supplied test files are rejected.
    This deliberately does not infer executable code from a prose revision
    hypothesis or generate assertions from the candidate's own claims.
    """
    if not isinstance(trusted_test_catalog, Mapping) or not trusted_test_catalog:
        raise ValueError("trusted_test_catalog must be a non-empty mapping")
    catalog: dict[str, dict[str, dict[str, str]]] = {}
    allowed_test_paths = {
        "python": "__origin_tests__/test_project.py",
        "java": "__origin_tests__/OriginTests.java",
        "csharp": "__origin_tests__/OriginTests.cs",
        "cpp": "__origin_tests__/origin_tests.cpp",
    }
    for case_id, language_catalog in trusted_test_catalog.items():
        if not isinstance(case_id, str) or not case_id.strip() or not isinstance(language_catalog, Mapping):
            raise ValueError("test catalog entries require a case ID and language mapping")
        normalized_catalog: dict[str, dict[str, str]] = {}
        for raw_language, test_files in language_catalog.items():
            language = normalize_language(raw_language)
            if language in normalized_catalog:
                raise ValueError("test catalog contains duplicate normalized languages")
            if not isinstance(test_files, Mapping) or set(test_files) != {allowed_test_paths[language]}:
                raise ValueError("each catalog entry must contain exactly its language's trusted test harness")
            path = allowed_test_paths[language]
            source = test_files[path]
            if not isinstance(source, str) or not source.strip():
                raise ValueError("trusted test harness must be non-empty source text")
            normalized_catalog[language] = {path: source}
        if not normalized_catalog:
            raise ValueError("each test case must define at least one language harness")
        catalog[case_id] = normalized_catalog

    def materialize(candidate: Mapping[str, Any], case: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(candidate, Mapping) or not isinstance(case, Mapping):
            raise TypeError("candidate and case must be mappings")
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or case_id not in catalog:
            raise ValueError("case_id has no trusted test definition")
        language = normalize_language(case.get("language"))
        trusted_files = catalog[case_id].get(language)
        if trusted_files is None:
            raise ValueError("trusted test definition is unavailable for this language")
        artifacts = candidate.get("implementation_files")
        if not isinstance(artifacts, Mapping):
            raise ValueError("candidate must provide explicit implementation_files")
        implementation = artifacts.get(language)
        if not isinstance(implementation, Mapping) or not implementation:
            raise ValueError("candidate has no explicit implementation files for this language")
        files: dict[str, str] = {}
        for path, source in implementation.items():
            if not isinstance(path, str) or path.startswith("__origin_tests__/"):
                raise ValueError("candidate implementation cannot supply or override test harness files")
            if path in files:
                raise ValueError("candidate implementation contains duplicate paths")
            files[path] = source
        for path, source in trusted_files.items():
            if path in files:
                raise ValueError("candidate implementation conflicts with trusted test harness")
            files[path] = source
        return {"files": files}

    return materialize


def create_polyglot_revision_adapter(
    task_materializer: Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]],
    *,
    evaluator: Callable[..., Mapping[str, Any]] = evaluate_polyglot_project_sandboxed,
    result_classifier: Callable[[Mapping[str, Any]], str] | None = None,
    timeout_seconds: float = 20.0,
) -> Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]]:
    """Build an adapter using the existing Docker-backed four-language runner.

    The trusted materializer returns {"files": {path: source}} containing the
    candidate project and its language-specific test harness. The task digest
    covers the case and test harness, not candidate implementation source.
    Build/test failures default to inconclusive, never to a claimed counterexample.
    """
    if not callable(task_materializer) or not callable(evaluator):
        raise TypeError("task_materializer and evaluator must be callable")
    if result_classifier is not None and not callable(result_classifier):
        raise TypeError("result_classifier must be callable")
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not 0 < timeout_seconds <= 30:
        raise ValueError("timeout_seconds must be between 0 and 30 seconds")

    test_paths = {
        "python": "__origin_tests__/test_project.py",
        "java": "__origin_tests__/OriginTests.java",
        "csharp": "__origin_tests__/OriginTests.cs",
        "cpp": "__origin_tests__/origin_tests.cpp",
    }

    def adapter(candidate: Mapping[str, Any], case: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(candidate, Mapping):
            raise TypeError("candidate must be a mapping")
        if not isinstance(case, Mapping):
            raise TypeError("case must be a mapping")
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("case_id must be non-empty text")
        if case.get("evaluation_split") != _REQUIRED_SPLIT:
            raise ValueError("case must use principle_revision_validation")
        if case.get("polarity") not in {"positive", "negative"}:
            raise ValueError("case polarity must be positive or negative")
        language = normalize_language(case.get("language"))
        materialized = task_materializer(candidate, case)
        if not isinstance(materialized, Mapping) or not isinstance(materialized.get("files"), Mapping):
            raise ValueError("task materializer must return a files mapping")
        files = validate_polyglot_project(language, materialized["files"])
        test_path = test_paths[language]
        manifest = {
            "format": "origin-architect-revision-test-set",
            "version": 1,
            "language": language,
            "case_id": case.get("case_id"),
            "evaluation_split": case.get("evaluation_split"),
            "polarity": case.get("polarity"),
            "test_path": test_path,
            "test_source": files[test_path],
        }
        canonical = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        task_digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        execution = evaluator(language, files, timeout_seconds=timeout_seconds)
        if not isinstance(execution, Mapping):
            raise ValueError("polyglot evaluator must return a mapping")
        if result_classifier is None:
            status = "supports" if execution.get("status") == "passed" and execution.get("passed") is True else "inconclusive"
        else:
            status = result_classifier(execution)
        if not isinstance(status, str) or status not in _ALLOWED_STATUSES:
            raise ValueError("result classifier returned an unsupported status")
        result_payload = {
            "language": language,
            "status": execution.get("status"),
            "passed": execution.get("passed"),
            "return_code": execution.get("return_code"),
            "stdout": execution.get("stdout", ""),
            "stderr": execution.get("stderr", ""),
            "classified_status": status,
        }
        result_digest = hashlib.sha256(
            json.dumps(result_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return {"status": status, "task_set_sha256": task_digest, "result_digest": result_digest}

    return adapter


def run_architect_revision_feedback_loop(
    candidates: list[Mapping[str, Any]],
    generation_pipeline: Callable[[Mapping[str, Any], str], Mapping[str, Any]],
    evaluators: Mapping[str, Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]]],
    *,
    min_independent_evaluators: int = 2,
) -> dict[str, Any]:
    """Generate each candidate/language artifact, then explicitly evaluate it.

    Generation is performed once per candidate and declared language. Only
    candidates with complete, correctly bound, unverified artifacts proceed
    to the evaluator coordinator. Evaluators receive those artifacts attached
    to a copy of the candidate. This function itself never executes source.
    """
    if not callable(generation_pipeline):
        raise TypeError("generation_pipeline must be callable")
    _validate_candidates(candidates)

    generated: dict[str, dict[str, Mapping[str, Any]]] = {}
    generation_errors: list[dict[str, str]] = []
    candidate_status: dict[str, str] = {}

    for candidate in candidates:
        candidate_id = candidate["candidate_id"]
        language_list = sorted({
            normalize_language(case["language"])
            for case in candidate["validation_cases"]
        })
        artifacts: dict[str, Mapping[str, Any]] = {}
        failed = False
        for language in language_list:
            try:
                artifact = generation_pipeline(candidate, language)
                if not isinstance(artifact, Mapping):
                    raise ValueError("generation pipeline must return a mapping")
                if artifact.get("candidate_id") != candidate_id:
                    raise ValueError("generated candidate identity mismatch")
                if artifact.get("language") != language:
                    raise ValueError("generated language mismatch")
                if artifact.get("pipeline_status") != "generated_unverified":
                    raise ValueError("generated artifact must remain generated_unverified")
                if artifact.get("execution_authorized") is not False:
                    raise ValueError("generated artifact must not authorize execution")
                if artifact.get("automatic_knowledge_promotion") is not False:
                    raise ValueError("automatic knowledge promotion must remain disabled")
                generated_payload = artifact.get("artifact")
                if not isinstance(generated_payload, Mapping):
                    raise ValueError("generation pipeline artifact payload is missing")
                if generated_payload.get("candidate_id") != candidate_id:
                    raise ValueError("generated artifact candidate identity mismatch")
                if generated_payload.get("language") != language:
                    raise ValueError("generated artifact language mismatch")
                if generated_payload.get("artifact_status") != "generated_unverified":
                    raise ValueError("artifact must remain generated_unverified")
                artifact_digest = generated_payload.get("artifact_sha256")
                if not isinstance(artifact_digest, str) or not _HEX.fullmatch(artifact_digest):
                    raise ValueError("generated artifact must include a valid SHA-256 digest")
                implementation = generated_payload.get("implementation_files")
                if not isinstance(implementation, Mapping) or not implementation:
                    raise ValueError("generated implementation files are missing")
                if any(not isinstance(path, str) or not isinstance(code, str) for path, code in implementation.items()):
                    raise ValueError("generated implementation files are invalid")
                normalized_artifact = dict(artifact)
                normalized_artifact["implementation_files"] = dict(implementation)
                normalized_artifact["artifact_sha256"] = artifact_digest
                artifacts[language] = normalized_artifact
            except Exception as error:
                failed = True
                generation_errors.append({
                    "candidate_id": candidate_id,
                    "language": language,
                    "error": "generation_failed",
                    "detail": type(error).__name__,
                })
        if failed or len(artifacts) != len(language_list):
            candidate_status[candidate_id] = "generation_failed"
        else:
            generated[candidate_id] = artifacts
            candidate_status[candidate_id] = "generated_unverified"

    evaluable_candidates = [
        candidate for candidate in candidates
        if candidate["candidate_id"] in generated
    ]
    bound_evaluators: dict[str, Callable[..., Any]] = {}
    for evaluator_id, adapter in evaluators.items():
        def bound(candidate: Mapping[str, Any], case: Mapping[str, Any], *,
                  _adapter: Callable[..., Any] = adapter) -> Mapping[str, Any]:
            candidate_id = candidate["candidate_id"]
            language = normalize_language(case["language"])
            enriched = dict(candidate)
            enriched["generated_artifacts"] = dict(generated[candidate_id])
            enriched["implementation_files"] = dict(
                generated[candidate_id][language]["implementation_files"]
            )
            enriched["generation_status"] = "generated_unverified"
            enriched["execution_authorized"] = False
            enriched["automatic_knowledge_promotion"] = False
            return _adapter(enriched, case)
        bound_evaluators[evaluator_id] = bound

    verification = run_principle_revision_verification(
        evaluable_candidates,
        bound_evaluators,
        min_independent_evaluators=min_independent_evaluators,
    )
    decisions = {
        item["candidate_id"]: item["decision"]
        for item in verification["comparison"].get("ranked_candidates", [])
    }
    for candidate_id in candidate_status:
        if candidate_status[candidate_id] == "generated_unverified":
            candidate_status[candidate_id] = decisions.get(candidate_id, "insufficient_evidence")

    return {
        "format": "origin-architect-revision-feedback-loop",
        "version": 1,
        "candidate_count": len(candidates),
        "generated_candidate_count": len(generated),
        "generation_errors": generation_errors,
        "candidate_status": candidate_status,
        "generated_artifacts": generated,
        "verification": verification,
        "is_verified": False,
        "automatic_execution": False,
        "automatic_knowledge_promotion": False,
        "next_step": (
            "Human review and separately authorized follow-up are required. "
            "Provisional support is not proof and never promotes knowledge automatically."
        ),
    }


def run_architect_revision_feedback_iterations(
    candidates: list[Mapping[str, Any]],
    generation_pipeline: Callable[[Mapping[str, Any], str], Mapping[str, Any]],
    evaluators: Mapping[str, Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]]],
    revision_proposer: Callable[[Mapping[str, Any], list[Mapping[str, Any]]], list[Mapping[str, Any]]],
    *,
    max_revision_rounds: int = 1,
    max_followups_per_candidate: int = 2,
    min_independent_evaluators: int = 2,
    max_total_candidates: int = 32,
) -> dict[str, Any]:
    """Run bounded generate/evaluate/revise cycles from observed counterexamples.

    Follow-up proposals are requested only for rejected candidates with
    recorded counterexamples. They must keep the exact same validation cases;
    the coordinator binds their parent and evidence digests. No proposal is
    executed or promoted by this function.
    """
    if not callable(revision_proposer):
        raise TypeError("revision_proposer must be callable")
    if isinstance(max_revision_rounds, bool) or not isinstance(max_revision_rounds, int) or not 0 <= max_revision_rounds <= 3:
        raise ValueError("max_revision_rounds must be between 0 and 3")
    if isinstance(max_followups_per_candidate, bool) or not isinstance(max_followups_per_candidate, int) or not 1 <= max_followups_per_candidate <= 3:
        raise ValueError("max_followups_per_candidate must be between 1 and 3")
    if isinstance(max_total_candidates, bool) or not isinstance(max_total_candidates, int) or not 1 <= max_total_candidates <= _MAX_REVISION_CANDIDATES:
        raise ValueError(f"max_total_candidates must be between 1 and {_MAX_REVISION_CANDIDATES}")
    _validate_candidates(candidates)
    if len(candidates) > max_total_candidates:
        raise ValueError("initial candidates exceed max_total_candidates")

    import copy

    known_ids = {item["candidate_id"] for item in candidates}
    current = [copy.deepcopy(dict(item)) for item in candidates]
    rounds: list[dict[str, Any]] = []
    lineage: list[dict[str, Any]] = []
    proposer_errors: list[dict[str, str]] = []
    all_statuses: dict[str, str] = {}

    for round_number in range(max_revision_rounds + 1):
        report = run_architect_revision_feedback_loop(
            current,
            generation_pipeline,
            evaluators,
            min_independent_evaluators=min_independent_evaluators,
        )
        rounds.append(report)
        all_statuses.update(report["candidate_status"])
        if round_number >= max_revision_rounds:
            break

        ranked = report["verification"]["comparison"].get("ranked_candidates", [])
        parents = {item["candidate_id"]: item for item in current}
        followups: list[dict[str, Any]] = []
        for result in ranked:
            if result.get("decision") != "rejected_counterexample":
                continue
            parent_id = result.get("candidate_id")
            parent = parents.get(parent_id)
            evidence = result.get("counterexamples")
            if parent is None or not isinstance(evidence, list) or not evidence:
                continue
            try:
                proposed = revision_proposer(copy.deepcopy(parent), copy.deepcopy(evidence))
                if not isinstance(proposed, list):
                    raise ValueError("revision proposer must return a list")
                if len(proposed) > max_followups_per_candidate:
                    raise ValueError("revision proposer exceeded the follow-up limit")
                parent_cases = parent["validation_cases"]
                evidence_digests = sorted({
                    item["result_digest"] for item in evidence
                    if isinstance(item.get("result_digest"), str)
                    and _HEX.fullmatch(item["result_digest"])
                })
                if not evidence_digests:
                    raise ValueError("counterexample evidence has no valid result digest")
                staged: list[dict[str, Any]] = []
                for item in proposed:
                    if not isinstance(item, Mapping):
                        raise TypeError("each follow-up proposal must be a mapping")
                    child = copy.deepcopy(dict(item))
                    _validate_candidates([child])
                    child_id = child["candidate_id"]
                    if child_id in known_ids:
                        raise ValueError("follow-up candidate IDs must be globally unique")
                    if child["validation_cases"] != parent_cases:
                        raise ValueError("follow-up candidates must preserve the parent's validation cases")
                    child["parent_candidate_id"] = parent_id
                    child["revision_round"] = round_number + 1
                    child["revision_evidence_digests"] = evidence_digests
                    staged.append(child)
                if len(known_ids) + len(staged) > max_total_candidates:
                    raise ValueError("global revision candidate budget exceeded")
                for child in staged:
                    known_ids.add(child["candidate_id"])
                    followups.append(child)
                    lineage.append({
                        "candidate_id": child["candidate_id"],
                        "parent_candidate_id": parent_id,
                        "revision_round": round_number + 1,
                        "revision_evidence_digests": evidence_digests,
                    })
            except Exception as error:
                proposer_errors.append({
                    "parent_candidate_id": str(parent_id),
                    "error": "revision_proposal_failed",
                    "detail": type(error).__name__,
                })
        if not followups:
            break
        current = followups

    return {
        "format": "origin-architect-revision-feedback-iterations",
        "version": 1,
        "round_count": len(rounds),
        "max_total_candidates": max_total_candidates,
        "candidate_count_total": len(known_ids),
        "rounds": rounds,
        "candidate_status": all_statuses,
        "candidate_lineage": lineage,
        "revision_proposer_errors": proposer_errors,
        "is_verified": False,
        "automatic_execution": False,
        "automatic_knowledge_promotion": False,
        "human_review_required": True,
    }
