"""Model-backed Architect integration for ORIGIN's reasoning engine.

The host supplies trusted task metadata and tests. Candidate source is always
validated and evaluated by the configured evaluator; model-written tests are
never treated as independent evidence.
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from typing import Any

from .generation import generate_text
from .reasoning import ReasoningEngine
from .architect_languages import format_architect_language_guidance
from .architect_plan_validation import validate_architect_reasoning_plan
from .architect_project_analysis import analyze_architect_project, analyze_architect_symbols


def _format_execution_feedback(result: Mapping[str, Any]) -> dict[str, Any]:
    """Turn trusted compiler/test output into bounded, actionable repair feedback."""
    from .architect_lessons import analyze_failure_evidence, diagnose_failure

    status = str(result.get("status", "unknown"))
    stdout = result.get("stdout", "")
    stderr = result.get("stderr", "")
    stdout = stdout.strip() if isinstance(stdout, str) else ""
    stderr = stderr.strip() if isinstance(stderr, str) else ""
    stdout_tail = stdout[-1800:]
    stderr_tail = stderr[-2200:]
    diagnostic = "\n".join(part for part in (
        f"status={status}",
        f"return_code={result.get('return_code')}",
        "stdout:\n" + stdout_tail if stdout_tail else "",
        "stderr:\n" + stderr_tail if stderr_tail else "",
    ) if part)[:4200]
    analysis = analyze_failure_evidence(
        diagnostic, status=status, language=str(result.get("language", "unknown"))
    )
    diagnosis = diagnose_failure(diagnostic, status=status)
    failure_class = diagnosis["failure_class"]
    hypothesis_lines = [
        f"- {item['priority']}: {item['failure_class']} — {item['explanation']} "
        f"確認: {'; '.join(item['discriminating_checks'])}"
        for item in analysis["hypotheses"]
    ]
    feedback = (
        "Trusted evaluator feedback (diagnostic output only; not test source):\n"
        + diagnostic
        + "\nObserved facts and signals: " + "; ".join(analysis["observed_facts"]["signals"])
        + "\nCause status: hypotheses only; no cause is proven."
        + "\nCompeting cause hypotheses:\n" + "\n".join(hypothesis_lines)
        + "\nNext action: run a discriminating check before choosing a repair."
        + "\nRepair instructions: identify the first actionable compiler/runtime/test failure, "
          "trace it to the relevant code, preserve the specified public interface, make the "
          "smallest justified correction, and do not weaken or replace the evaluator tests."
    )
    return {
        "failure_class": failure_class,
        "diagnosis": diagnosis,
        "diagnostic": diagnostic,
        "feedback": feedback[:4600],
        "issues": [diagnostic] if status != "passed" else [],
    }


def create_reasoning_architect_handler(
    model,
    tokenizer,
    *,
    task_provider: Callable[..., Mapping[str, Any]],
    max_new_tokens: int = 2048,
    temperature: float = 0.2,
    top_k: int | None = 1,
    seed: int | None = 42,
    max_attempts: int = 2,
    candidate_count: int = 2,
    minimum_score: float = 0.7,
    timeout_seconds: float = 20.0,
    generator: Callable[..., str] = generate_text,
    evaluator: Callable[..., Mapping[str, Any]] | None = None,
    lesson_store: Any = None,
    memory_store: Any = None,
    principle_review_store: Any = None,
    revision_generation_pipeline: Callable[[Mapping[str, Any], str], Mapping[str, Any]] | None = None,
    revision_candidate_provider: Callable[[Mapping[str, Any], Mapping[str, Any]], list[Mapping[str, Any]]] | None = None,
) -> Callable[..., dict[str, Any]]:
    """Create an Architect handler that plans, compares, tests, and revises.

    task_provider(message, language=..., history=...) must return a task record
    with trusted tests. The default evaluator is the Docker-isolated polyglot
    runner. An injected evaluator is intended for tests or controlled hosts.
    """
    from pathlib import Path
    from .architect_lessons import ArchitectLessonStore
    from .architect_principle_review import ArchitectPrincipleReviewStore
    from .architect_revision_verification import create_principle_revision_candidate_provider
    from .code_tasks import validate_code_tasks
    from .polyglot_runner import (
        TEST_PREFIX,
        evaluate_polyglot_project_sandboxed,
        validate_polyglot_project,
    )

    if not callable(task_provider) or not callable(generator):
        raise TypeError("task_provider and generator must be callable")
    if evaluator is None:
        evaluator = evaluate_polyglot_project_sandboxed
    if not callable(evaluator):
        raise TypeError("evaluator must be callable")
    if isinstance(lesson_store, (str, Path)):
        lesson_store = ArchitectLessonStore(lesson_store)
    elif lesson_store is not None and not isinstance(lesson_store, ArchitectLessonStore):
        raise TypeError("lesson_store must be an ArchitectLessonStore, path, or None")
    if isinstance(principle_review_store, (str, Path)):
        if lesson_store is None:
            raise ValueError("principle_review_store requires lesson_store")
        principle_review_store = ArchitectPrincipleReviewStore(principle_review_store, lesson_store)
    elif principle_review_store is not None:
        if not isinstance(principle_review_store, ArchitectPrincipleReviewStore):
            raise TypeError("principle_review_store must be an ArchitectPrincipleReviewStore, path, or None")
        if lesson_store is None or principle_review_store.lesson_store is not lesson_store:
            raise ValueError("principle_review_store must use the same lesson_store instance")
    if revision_generation_pipeline is None and revision_candidate_provider is not None:
        raise ValueError("revision_candidate_provider requires revision_generation_pipeline")
    if revision_generation_pipeline is not None and revision_candidate_provider is None:
        if principle_review_store is None or lesson_store is None:
            raise ValueError(
                "automatic revision discovery requires lesson_store and principle_review_store"
            )
        revision_candidate_provider = create_principle_revision_candidate_provider(
            lesson_store, principle_review_store, max_challenges=8, max_candidates=8
        )
    if revision_generation_pipeline is not None and not callable(revision_generation_pipeline):
        raise TypeError("revision_generation_pipeline must be callable")
    if revision_candidate_provider is not None and not callable(revision_candidate_provider):
        raise TypeError("revision_candidate_provider must be callable")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 8192:
        raise ValueError("max_new_tokens must be between 1 and 8192")
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or temperature < 0):
        raise ValueError("temperature must be finite and non-negative")
    if top_k is not None and (
        isinstance(top_k, bool) or not isinstance(top_k, int)
        or top_k < 1 or top_k > model.vocabulary_size
    ):
        raise ValueError("top_k must be between 1 and model vocabulary size")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an integer or None")
    if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
        raise ValueError("timeout_seconds must be finite and positive")

    harness_names = {
        "python": TEST_PREFIX + "test_project.py",
        "java": TEST_PREFIX + "OriginTests.java",
        "csharp": TEST_PREFIX + "OriginTests.cs",
        "cpp": TEST_PREFIX + "origin_tests.cpp",
    }

    def complete(prompt: str) -> str:
        if len(tokenizer.encode(prompt)) > model.context_size:
            raise ValueError(
                "Reasoning prompt exceeds the model context window; shorten the task or increase context_size."
            )
        generated = generator(
            model, tokenizer, prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=seed,
        )
        if not isinstance(generated, str):
            raise TypeError("Architect generator must return text")
        return generated[len(prompt):].strip() if generated.startswith(prompt) else generated.strip()

    def parse_json_object(raw: str, label: str) -> dict[str, Any]:
        candidate = raw.strip()
        fence = chr(96) * 3
        if candidate.startswith(fence) and candidate.endswith(fence):
            newline = candidate.find("\n")
            if newline < 0:
                raise ValueError(f"{label} returned an empty code fence")
            candidate = candidate[newline + 1:-len(fence)].strip()
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError as error:
            raise ValueError(f"{label} must return a JSON object") from error
        if not isinstance(value, dict):
            raise ValueError(f"{label} must return a JSON object")
        return value

    def handle(message: str, *, language: str | None, history: list[dict[str, str]]):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string")
        if language not in {None, "python", "java", "csharp", "cpp"}:
            raise ValueError("unsupported Architect language")
        if not isinstance(history, list):
            raise TypeError("history must be a list")

        supplied = task_provider(message, language=language, history=list(history))
        if not isinstance(supplied, Mapping):
            raise TypeError("task_provider must return a task mapping")
        task = dict(supplied)
        if language is not None and task.get("language", language) != language:
            raise ValueError("task_provider language does not match requested language")
        task.setdefault("id", "interactive-reasoning-architect")
        task.setdefault("language", language or "python")
        task.setdefault("prompt", message.strip())
        normalized = validate_code_tasks([task])[0]
        language_id = normalized["language"]
        harness_path = harness_names[language_id]
        language_guidance = format_architect_language_guidance(language_id)
        last_failure_diagnostic = ""

        prior_lessons = (
            lesson_store.retrieve_for_task(
                language=language_id, category=normalized["category"], limit=5
            )
            if lesson_store is not None else []
        )
        lesson_guidance = "\n".join(
            (
                f"- [{item['failure_class']}] {item['repair_strategy']} "
                f"(verified successes: {item['success_count']}; "
                f"successful approaches observed: {', '.join(item['successful_approaches']) or 'unspecified'})"
            )
            for item in prior_lessons
        ) or "No verified repair lessons are stored for this task yet."
        transfer_hints = (
            lesson_store.retrieve_transfer_hints_for_task(
                language=language_id, category=normalized["category"], limit=5
            )
            if lesson_store is not None
            and callable(getattr(lesson_store, "retrieve_transfer_hints_for_task", None))
            else []
        )
        principle_hypotheses = (
            lesson_store.propose_principle_hypotheses(max_hypotheses=8)
            if lesson_store is not None
            and callable(getattr(lesson_store, "propose_principle_hypotheses", None))
            else []
        )
        principle_review_summaries = []
        if principle_review_store is not None and principle_hypotheses:
            challenges = lesson_store.propose_principle_challenges(max_tasks=50)
            challenge_by_hypothesis = {}
            for challenge in challenges:
                challenge_by_hypothesis.setdefault(challenge["hypothesis_id"], []).append(challenge)
            eligible_hypotheses = []
            for hypothesis in principle_hypotheses:
                linked = challenge_by_hypothesis.get(hypothesis["hypothesis_id"], [])
                if not linked:
                    principle_review_summaries.append({"hypothesis_id": hypothesis["hypothesis_id"], "decision": "insufficient_challenge_binding"})
                    continue
                decisions, review_error = [], None
                for challenge in linked:
                    try:
                        decisions.append(principle_review_store.assess(challenge["challenge_id"])["decision"])
                    except (OSError, TypeError, ValueError) as error:
                        review_error = type(error).__name__
                        break
                if review_error is not None:
                    principle_review_summaries.append({"hypothesis_id": hypothesis["hypothesis_id"], "decision": "review_unavailable", "error": review_error})
                    continue
                if "challenged" in decisions:
                    principle_review_summaries.append({"hypothesis_id": hypothesis["hypothesis_id"], "decision": "challenged"})
                    continue
                if "inconclusive" in decisions:
                    review_status = "inconclusive"
                elif decisions and all(item == "supported_provisionally" for item in decisions):
                    review_status = "supported_provisionally"
                else:
                    review_status = "insufficient_evidence"
                reviewed = dict(hypothesis)
                reviewed["review_status"] = review_status
                reviewed["is_verified_principle"] = False
                eligible_hypotheses.append(reviewed)
                principle_review_summaries.append({"hypothesis_id": hypothesis["hypothesis_id"], "decision": review_status})
            principle_hypotheses = eligible_hypotheses
        principle_guidance = "\\n".join(
            "- [{}] {} (evidence languages: {}; successes: {}; counterexample: {}; REVIEW: {}; STATUS: PROPOSED HYPOTHESIS ONLY)".format(
                item["failure_class"], item["principle"],
                ", ".join(item["source_languages"]),
                item["successful_evaluation_count"],
                item["counterexample_hypothesis"],
                item.get("review_status", "not_reviewed"),
            )
            for item in principle_hypotheses
        ) or "No eligible multi-language principle hypotheses remain after evidence and review gates."

        transfer_guidance = "\n".join(
            (
                f"- [{item['failure_class']}] {item['principle']} "
                f"(source languages: {', '.join(item['source_languages'])}; "
                f"source successes: {item['source_evidence_count']}; "
                "verified in source language only; NOT verified for target language)"
            )
            for item in transfer_hints
        ) or "No cross-language principle hints are available."


        def planner(problem: str, context: Mapping[str, Any]) -> Mapping[str, Any]:
            experiences = context.get("verified_experiences", [])
            if not isinstance(experiences, list):
                experiences = []
            memory_guidance = "\n".join(
                f"- {str(item.get('content', ''))[:1600]}"
                for item in experiences if isinstance(item, Mapping)
            ) or "No verified reasoning experiences were retrieved."
            prompt = (
                "You are ORIGIN Reasoning Planner. Analyze the programming task before coding.\n"
                "Return ONLY JSON with keys: objective, constraints (array), unknowns (array), "
                "acceptance_criteria (array), steps (array), hypotheses (array), "
                "counterexamples (array), verification_steps (array). Do not write source code.\n"
                "For each important hypothesis, state a plausible counterexample and a concrete check. "
                "If none applies, use an empty array; never invent evidence.\n"
                f"{language_guidance}\nTask: {problem}\n"
                f"Starter code:\n{normalized['starter_code']}\n"
                f"Trusted test harness summary: {len(normalized['tests'])} characters; "
                "the harness is host-supplied and must not be modified.\n"
                "Verified historical repair lessons for this language (guidance only; re-test every suggestion):\n"
                f"{lesson_guidance}\n"
                "Cross-language principles (hypotheses only; source-language success does NOT verify this target language):\n"
                f"{transfer_guidance}\n"
                "Multi-language principle candidates are hypotheses only; challenge them with counterexamples, never assume universal truth. Challenged hypotheses and hypotheses with missing/corrupt review history are excluded. Provisional support is not proof and never authorizes automatic knowledge promotion:\n"
                f"{principle_guidance}\n"
                f"Principle review decisions (diagnostic only): {json.dumps(principle_review_summaries, ensure_ascii=False)}\n"
                "Previously verified reasoning experiences (use only when relevant; independently re-check):\n"
                f"{memory_guidance}\n"
            )
            plan = parse_json_object(complete(prompt), "Reasoning Planner")
            return validate_architect_reasoning_plan(plan)

        def solver(
            problem: str,
            plan: Mapping[str, Any],
            approach_index: int,
            attempt: int,
            feedback: str,
        ) -> Mapping[str, Any]:
            approaches = (
                "direct minimal implementation: use the simplest correct structure and avoid unnecessary abstractions",
                "modular implementation: separate responsibilities and make validation and edge cases explicit",
                "algorithmic alternative: consider a different data structure or algorithm and state its complexity",
                "edge-case-first implementation: structure the solution around boundary conditions and invalid inputs",
                "iterative or state-based formulation: avoid unnecessary recursion and make state transitions explicit where appropriate",
            )
            approach = approaches[approach_index % len(approaches)]
            prompt = (
                "You are ORIGIN Architect. Produce a complete candidate project.\n"
                f"Task: {problem}\n{language_guidance}\n"
                f"Plan:\n{json.dumps(dict(plan), ensure_ascii=False)}\n"
                f"Attempt: {attempt}; candidate: {approach_index + 1}\n"
                f"Approach to explore: {approach}\n"
                "Treat this as a genuinely distinct candidate, not a cosmetic rewrite.\n"
                "Counterexample-driven checks: explicitly address the plan's counterexamples and verification_steps. "
                "If a listed counterexample is irrelevant, explain internally why the task contract excludes it; "
                "do not silently ignore it.\n"
                "Failure-causality discipline: when prior diagnostics exist, separate observed facts from hypotheses. "
                "Trace a possible chain as initiating condition -> intermediate failure -> visible symptom, "
                "but never infer causation from log order alone. Identify the earliest actionable failure and "
                "one discriminating check that could disprove your leading hypothesis.\n"
                f"Previous evaluator feedback (if any):\n{feedback or 'None'}\n"
                f"Starter code:\n{normalized['starter_code']}\n"
                "Return ONLY a JSON object mapping relative source file paths to complete source text. "
                "Do not include markdown, explanations, commands, or any file under "
                f"{TEST_PREFIX}. Preserve the requirements and public interfaces.\n"
            )
            raw = complete(prompt)
            return {
                "approach": approach,
                "answer": raw,
            }

        def review_candidate(
            problem: str, plan: Mapping[str, Any], candidate: Mapping[str, Any]
        ) -> Mapping[str, Any]:
            try:
                candidate_files = parse_json_object(candidate["answer"], "Architect candidate")
                project_architecture = analyze_architect_project(language_id, candidate_files)
                symbol_context = analyze_architect_symbols(language_id, candidate_files)
                architecture_context = json.dumps({"files": project_architecture, "symbols": symbol_context}, ensure_ascii=False)[:7000]
            except (KeyError, ValueError, TypeError):
                architecture_context = "Static dependency analysis unavailable for this candidate."
            prompt = (
                "You are ORIGIN Adversarial Reviewer. Critically inspect this candidate.\n"
                "Do not rewrite code and do not claim tests passed. Identify concrete risks, "
                "hidden assumptions, edge cases, and additional checks. Be specific and concise.\n"
                "Return ONLY JSON with string-array keys: strengths, concerns, assumptions, "
                "suggested_checks. Empty arrays are allowed.\n"
                f"Task: {problem}\nPlan: {json.dumps(dict(plan), ensure_ascii=False)}\n"
                f"Static dependency analysis (heuristic; verify through compiler/tests): {architecture_context}\n"
                f"Candidate project JSON: {candidate['answer']}\n"
            )
            return parse_json_object(complete(prompt), "Architect Adversarial Reviewer")

        def assess(problem: str, plan: Mapping[str, Any], candidate: Mapping[str, Any]) -> Mapping[str, Any]:
            nonlocal last_failure_diagnostic
            try:
                source_files = parse_json_object(candidate["answer"], "Architect")
                if not source_files or not all(
                    isinstance(path, str) and isinstance(source, str)
                    for path, source in source_files.items()
                ):
                    raise ValueError("project must map relative paths to source strings")
                if any(path.startswith(TEST_PREFIX) for path in source_files):
                    raise ValueError("candidate must not include or replace trusted test files")
                files = dict(source_files)
                files[harness_path] = normalized["tests"]
                checked = validate_polyglot_project(language_id, files)
            except (ValueError, TypeError) as error:
                last_failure_diagnostic = f"invalid_candidate: {error}"[:1200]
                return {
                    "passed": False, "score": 0.0,
                    "issues": [last_failure_diagnostic],
                    "status": "invalid_candidate", "retryable": True,
                }

            try:
                result = evaluator(language_id, checked, timeout_seconds=timeout_seconds)
            except (OSError, RuntimeError, TimeoutError) as error:
                result = {
                    "passed": False, "status": "evaluator_error",
                    "return_code": None, "stdout": "",
                    "stderr": f"{type(error).__name__}: {error}",
                }
            if not isinstance(result, Mapping):
                raise TypeError("evaluator must return a mapping")
            status = str(result.get("status", "unknown"))
            passed = result.get("passed") is True
            feedback_data = _format_execution_feedback(result)
            evidence = [
                f"evaluator_status={status}",
                f"return_code={result.get('return_code')}",
                f"failure_class={feedback_data['failure_class']}" if not passed else "failure_class=none",
                f"root_cause_confidence={feedback_data['diagnosis']['confidence']}" if not passed else "root_cause_confidence=not_applicable",
            ]
            if result.get("duration_seconds") is not None:
                evidence.append(f"duration_seconds={result.get('duration_seconds')}")
            if not passed:
                last_failure_diagnostic = feedback_data["diagnostic"][:1200]
            retryable = status not in {
                "sandbox_unavailable", "resource_limit_or_timeout", "timeout",
                "evaluator_error",
            }
            repair_guidance = (
                " ".join(
                    (
                        item["repair_strategy"]
                        + (
                            " Previously successful approaches (not guaranteed): "
                            + ", ".join(item.get("successful_approaches", []))
                            if item.get("successful_approaches") else ""
                        )
                    )
                    for item in lesson_store.retrieve(
                        language=language_id,
                        category=normalized["category"],
                        diagnostic=last_failure_diagnostic,
                        limit=3,
                    )
                )
                if lesson_store is not None and last_failure_diagnostic else ""
            )
            feedback = "" if passed else feedback_data["feedback"]
            if repair_guidance:
                feedback += "\nPreviously verified repair guidance (must be re-tested): " + repair_guidance
            return {
                "passed": passed, "score": 1.0 if passed else 0.0,
                "evidence": evidence, "issues": feedback_data["issues"],
                "feedback": feedback,
                "failure_class": feedback_data["failure_class"],
                "diagnosis": feedback_data["diagnosis"] if not passed else None,
                "status": status, "retryable": retryable,
            }

        engine = ReasoningEngine(
            planner, solver, assess,
            reviewer=review_candidate,
            max_attempts=max_attempts,
            candidate_count=candidate_count,
            minimum_score=minimum_score,
            memory_store=memory_store,
        )
        result = engine.solve(
            normalized["prompt"],
            context={"history": history[-8:], "language": language_id},
        )
        revision_generation = {
            "status": "disabled",
            "candidate_count": 0,
            "artifacts": [],
            "errors": [],
            "execution_authorized": False,
            "automatic_knowledge_promotion": False,
        }
        if revision_generation_pipeline is not None:
            revision_generation["status"] = "no_candidates"
            try:
                revision_candidates = revision_candidate_provider(normalized, result)
                if not isinstance(revision_candidates, list):
                    raise TypeError("revision_candidate_provider must return a list")
                if len(revision_candidates) > 8:
                    raise ValueError("revision_candidate_provider returned more than 8 candidates")
                revision_generation["candidate_count"] = len(revision_candidates)
                for candidate in revision_candidates:
                    if not isinstance(candidate, Mapping):
                        raise TypeError("revision candidates must be mappings")
                    cases = candidate.get("validation_cases")
                    if not isinstance(cases, list) or not cases:
                        raise ValueError("revision candidate must define validation_cases")
                    languages = sorted({
                        str(case.get("language", "")).strip().lower()
                        for case in cases if isinstance(case, Mapping)
                    } - {""})
                    if not languages or len(languages) > 4:
                        raise ValueError("revision candidate must target between 1 and 4 languages")
                    for target_language in languages:
                        artifact = revision_generation_pipeline(candidate, target_language)
                        if not isinstance(artifact, Mapping):
                            raise TypeError("revision pipeline must return a mapping")
                        if (
                            artifact.get("pipeline_status") != "generated_unverified"
                            or artifact.get("execution_authorized") is not False
                            or artifact.get("automatic_knowledge_promotion") is not False
                        ):
                            raise ValueError("revision pipeline returned an unsafe status")
                        revision_generation["artifacts"].append(dict(artifact))
                revision_generation["status"] = (
                    "generated_unverified" if revision_generation["artifacts"] else "no_candidates"
                )
            except Exception as error:
                revision_generation["status"] = "generation_failed"
                revision_generation["errors"].append(type(error).__name__)
                revision_generation["artifacts"] = []

        # Persist the selected passing approach only after the full candidate
        # comparison has chosen the accepted result. This also handles the case
        # where a failing candidate appears after a passing candidate.
        if (
            lesson_store is not None
            and result["status"] == "accepted"
            and result["evaluation"].get("status") == "passed"
            and last_failure_diagnostic
        ):
            lesson_store.add_verified_lesson(
                language=language_id,
                category=normalized["category"],
                diagnostic=last_failure_diagnostic,
                evaluator_result={
                    "passed": True,
                    "status": "passed",
                    "return_code": result["evaluation"].get("return_code"),
                },
                approach=result["selected_candidate"]["approach"],
            )
        try:
            source_files = parse_json_object(result["answer"], "selected Architect candidate")
            final_files = validate_polyglot_project(
                language_id, {**source_files, harness_path: normalized["tests"]}
            )
            visible_files = {
                path: source for path, source in final_files.items()
                if not path.startswith(TEST_PREFIX)
            }
        except (ValueError, TypeError):
            visible_files = {}

        project_analysis = analyze_architect_project(language_id, visible_files) if visible_files else None
        symbol_analysis = analyze_architect_symbols(language_id, visible_files) if visible_files else None
        accepted = result["status"] == "accepted"
        status = result["evaluation"].get("status", "unknown")
        answer = (
            "Reasoning Engineが候補を比較し、ホスト提供テストに合格しました。"
            if accepted else
            "Reasoning Engineは候補を比較しましたが、検証合格には至りませんでした。"
        )
        if visible_files:
            answer += "\n\n生成ファイル:\n" + "\n".join(f"- {p}" for p in visible_files)
        return {
            "answer": answer,
            "engine": "origin_architect_reasoning",
            "language": language_id,
            "language_profile": language_guidance,
            "verified": accepted,
            "execution_status": status,
            "reasoning": result,
            "project_files": visible_files,
            "revision_generation": revision_generation,
            "project_analysis": project_analysis,
            "symbol_analysis": symbol_analysis,
            "verification_note": (
                "ホスト提供テストに対する結果です。テスト範囲外の正しさや安全性を保証しません。"
            ),
        }

    return handle
