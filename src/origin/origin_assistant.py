"""Top-level ORIGIN dispatcher for conversation and Architect requests.

Architect execution is injected by the host application. This keeps model
loading, project policy, and sandbox configuration outside the conversation
router while sharing one persistent transcript.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from typing import Any

from .conversation import ConversationSession
from .generation import generate_text
from .instruction_tuning import format_instruction_prompt
from .request_router import route_request



def create_architect_handler(
    model,
    tokenizer,
    *,
    max_new_tokens: int = 512,
    temperature: float = 0.2,
    top_k: int | None = 1,
    seed: int | None = 42,
    generator: Callable[..., str] = generate_text,
) -> Callable[..., dict[str, Any]]:
    """Create a real model-backed Architect handler for single-response coding.

    This generates source text only. It does not compile, execute, or repair code;
    callers needing verification should connect the polyglot sandbox/repair loop.
    The generator argument is injectable for tests and custom inference backends.
    """
    if not callable(generator):
        raise TypeError("generator must be callable")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 1 <= max_new_tokens <= 8192:
        raise ValueError("max_new_tokens must be an integer between 1 and 8192")
    if (not isinstance(temperature, (int, float)) or isinstance(temperature, bool)
            or not math.isfinite(temperature) or temperature < 0):
        raise ValueError("temperature must be a finite non-negative number")
    if top_k is not None and (
        not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0
        or top_k > model.vocabulary_size
    ):
        raise ValueError("top_k must be between 1 and model vocabulary size")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise TypeError("seed must be an integer or None")

    def handle(message: str, *, language: str | None, history: list[dict[str, str]]):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string")
        if language not in {None, "python", "java", "csharp", "cpp"}:
            raise ValueError("unsupported Architect language")
        if not isinstance(history, list):
            raise TypeError("history must be a list")
        display_language = {
            "python": "Python", "java": "Java", "csharp": "C#", "cpp": "C++",
        }.get(language, "要件に最適な言語。指定が必要なら先に質問")
        system = (
            "You are ORIGIN Architect, a careful programming assistant. "
            "Write correct, maintainable code and preserve existing interfaces. "
            "Use the requested language exactly. If the language or requirements are "
            "ambiguous, ask a concise clarification instead of inventing requirements. "
            "Do not claim that code was compiled, executed, tested, or verified. "
            "When returning code, include complete source and any necessary imports."
        )
        instruction = (
            f"プログラミング依頼に対応してください。指定言語: {display_language}。"
            "共有会話履歴と最新の依頼を確認し、必要な場合は確認質問をしてください。"
        )
        recent = history[-8:]
        def compose(turns):
            transcript = []
            for turn in turns:
                role = "ユーザー" if turn.get("role") == "user" else "ORIGIN"
                transcript.append(f"### {role}:\n{turn.get('content', '')}")
            context = "### システム指示:\n" + system
            if transcript:
                context += "\n### 共有履歴:\n" + "\n".join(transcript)
            return format_instruction_prompt(instruction, context) + (
                f"### 最新の依頼:\n{message.strip()}\n### ORIGIN Architect:\n"
            )
        prompt = compose(recent)
        trimmed = False
        while recent and len(tokenizer.encode(prompt)) > model.context_size:
            recent = recent[2:] if len(recent) >= 2 else []
            trimmed = True
            prompt = compose(recent)
        generated = generator(
            model, tokenizer, prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=seed,
        )
        if not isinstance(generated, str):
            raise TypeError("Architect generator must return text")
        answer = generated[len(prompt):].strip() if generated.startswith(prompt) else generated.strip()
        if not answer:
            answer = "コードを生成できませんでした。要件をもう少し詳しく教えてください。"
        return {
            "answer": answer,
            "engine": "origin_architect_model",
            "language": language,
            "execution_status": "not_run",
            "prompt_was_truncated": trimmed or len(tokenizer.encode(prompt)) > model.context_size,
            "verification_note": "この回答のコードは自動コンパイル・実行・テストされていません。",
        }

    return handle


def create_verified_architect_handler(
    model,
    tokenizer,
    *,
    task_provider: Callable[..., Mapping[str, Any]],
    max_new_tokens: int = 1024,
    temperature: float = 0.2,
    top_k: int | None = 1,
    seed: int | None = 42,
    max_repair_attempts: int = 2,
    timeout_seconds: float = 20.0,
    generator: Callable[..., str] = generate_text,
    evaluator: Callable[..., Mapping[str, Any]] | None = None,
    improvement_candidates: int = 0,
    lesson_store=None,
) -> Callable[..., dict[str, Any]]:
    """Create an Architect handler that generates, improves, compiles, tests, and repairs projects.

    The host must provide a trusted task_provider returning task metadata and a
    language-specific test harness. Model-generated tests are deliberately not
    accepted as proof of correctness. All project execution is delegated to the
    Docker-isolated polyglot runner unless an evaluator is explicitly injected.
    """
    import json
    from .architect_repair import repair_architect_project
    from .architect_improvement import run_architect_improvement_cycle
    from .code_tasks import validate_code_tasks
    from .polyglot_runner import (
        TEST_PREFIX,
        evaluate_polyglot_project_sandboxed,
        validate_polyglot_project,
    )

    if not callable(task_provider):
        raise TypeError("task_provider must be callable")
    if not callable(generator):
        raise TypeError("generator must be callable")
    if evaluator is None:
        evaluator = evaluate_polyglot_project_sandboxed
    if not callable(evaluator):
        raise TypeError("evaluator must be callable")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 8192:
        raise ValueError("max_new_tokens must be an integer between 1 and 8192")
    if (not isinstance(temperature, (int, float)) or isinstance(temperature, bool)
            or not math.isfinite(temperature) or temperature < 0):
        raise ValueError("temperature must be a finite non-negative number")
    if (not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool)
            or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
        raise ValueError("timeout_seconds must be a finite positive number")
    if top_k is not None and (
        isinstance(top_k, bool) or not isinstance(top_k, int)
        or top_k <= 0 or top_k > model.vocabulary_size
    ):
        raise ValueError("top_k must be between 1 and model vocabulary size")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an integer or None")

    harness_names = {
        "python": TEST_PREFIX + "test_project.py",
        "java": TEST_PREFIX + "OriginTests.java",
        "csharp": TEST_PREFIX + "OriginTests.cs",
        "cpp": TEST_PREFIX + "origin_tests.cpp",
    }

    def run_generation(prompt: str) -> str:
        result = generator(
            model, tokenizer, prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=seed,
        )
        if not isinstance(result, str):
            raise TypeError("Architect generator must return text")
        return result[len(prompt):].strip() if result.startswith(prompt) else result.strip()

    def parse_project(response: str) -> dict[str, str]:
        candidate = response.strip()
        fence = chr(96) * 3
        if candidate.startswith(fence) and candidate.endswith(fence):
            newline = candidate.find("\n")
            if newline < 0:
                raise ValueError("Architect project response contains an empty code fence")
            candidate = candidate[newline + 1:-len(fence)].strip()
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError as strict_error:
            # Character-level generation can occasionally emit literal control
            # characters (especially newlines) inside a JSON source string.
            # Accept those only through the standard decoder's tolerant mode;
            # malformed JSON structure is still rejected below.
            try:
                value = json.loads(candidate, strict=False)
            except json.JSONDecodeError as error:
                raise ValueError(
                    "Architect must return a JSON object mapping relative paths to source text"
                ) from strict_error
        if not isinstance(value, dict) or not value:
            raise ValueError("Architect project must contain at least one source file")
        if not all(isinstance(path, str) and isinstance(source, str) for path, source in value.items()):
            raise ValueError("Architect project must map string paths to string source")
        if any(path.startswith(TEST_PREFIX) for path in value):
            raise ValueError("Architect must not generate or replace trusted test harness files")
        return value

    def handle(message: str, *, language: str | None, history: list[dict[str, str]]):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string")
        if language not in {None, "python", "java", "csharp", "cpp"}:
            raise ValueError("unsupported Architect language")
        if not isinstance(history, list):
            raise TypeError("history must be a list")

        task = task_provider(message, language=language, history=list(history))
        if not isinstance(task, Mapping):
            raise TypeError("task_provider must return a task mapping")
        task_record = dict(task)
        if language is not None and task_record.get("language", language) != language:
            raise ValueError("task_provider language does not match the requested language")
        task_record.setdefault("language", language or "python")
        task_record.setdefault("id", "interactive-architect")
        task_record.setdefault("prompt", message.strip())
        # This validation requires host-supplied tests. A generated self-test is not
        # an independent correctness check and is therefore never accepted here.
        normalized_task = validate_code_tasks([task_record])[0]
        language_id = normalized_task["language"]
        harness_path = harness_names[language_id]
        harness_source = normalized_task["tests"]

        context_lines = []
        for turn in history[-8:]:
            role = "ユーザー" if turn.get("role") == "user" else "ORIGIN"
            context_lines.append(f"### {role}:\n{turn.get('content', '')}")
        prompt = (
            "You are ORIGIN Architect, producing a complete multi-file software project.\n"
            f"Language: {language_id}\nRequirements:\n{normalized_task['prompt']}\n"
            + ("\nShared conversation:\n" + "\n".join(context_lines) if context_lines else "")
            + "\nReturn ONLY a JSON object mapping every relative source file path to its complete source text. "
            "Do not include markdown fences, explanations, shell commands, or test files. "
            "Use multiple source files when appropriate. Preserve public interfaces and satisfy all requirements."
        )
        project_files = parse_project(run_generation(prompt))
        project_files[harness_path] = harness_source
        project_files = validate_polyglot_project(language_id, project_files)

        improvement_report = None
        improvement_memory_warning = None
        if improvement_candidates:
            def improvement_planner(improvement_task, baseline_result):
                nonlocal improvement_memory_warning
                lessons = []
                if lesson_store is not None:
                    try:
                        lessons = lesson_store.retrieve(
                            language=language_id,
                            category=normalized_task.get("category", "general"),
                            diagnostic=str(baseline_result.get("diagnostic", "")),
                            limit=3,
                        )
                    except Exception as error:
                        improvement_memory_warning = f"{type(error).__name__}: {error}"[:1000]
                planner_prompt = (
                    "You are ORIGIN Architect Improvement Planner. Analyze the existing project and "
                    "propose distinct, testable improvements. Do not write code or claim success.\n"
                    f"Language: {language_id}\nRequirements: {normalized_task['prompt']}\n"
                    f"Baseline evaluation: {json.dumps(dict(baseline_result), ensure_ascii=False)}\n"
                    f"Prior verified lessons (advisory only): {json.dumps(lessons, ensure_ascii=False)}\n"
                    f"Conversation context: {json.dumps(history[-8:], ensure_ascii=False)}\n"
                    f"Source files: {json.dumps({k:v for k,v in project_files.items() if not k.startswith(TEST_PREFIX)}, ensure_ascii=False)}\n"
                    f"Return ONLY a JSON array of 1 to {improvement_candidates} plans. Each plan must contain "
                    "title, hypothesis, change, expected_benefit, risk, validation_focus. "
                    "Use materially different approaches and preserve required interfaces."
                )
                raw = run_generation(planner_prompt)
                try:
                    return json.loads(raw)
                except json.JSONDecodeError as error:
                    raise ValueError("Improvement Planner must return a JSON array") from error

            def improvement_implementer(plan, baseline_files, baseline_result, index):
                source_files = {
                    path: source for path, source in baseline_files.items()
                    if not path.startswith(TEST_PREFIX)
                }
                implementation_prompt = (
                    "You are ORIGIN Architect Improvement Implementer. Implement exactly this plan.\n"
                    f"Language: {language_id}\nRequirements: {normalized_task['prompt']}\n"
                    f"Plan: {json.dumps(dict(plan), ensure_ascii=False)}\n"
                    f"Baseline diagnostics: {json.dumps(dict(baseline_result), ensure_ascii=False)}\n"
                    f"Current source files: {json.dumps(source_files, ensure_ascii=False)}\n"
                    "Return ONLY a JSON object mapping relative source paths to complete source text. "
                    "Do not include tests, test harnesses, shell commands, markdown, or explanations. "
                    "Preserve required public interfaces."
                )
                return parse_project(run_generation(implementation_prompt))

            improvement_report = run_architect_improvement_cycle(
                normalized_task,
                project_files,
                planner=improvement_planner,
                implementer=improvement_implementer,
                evaluator=evaluator,
                max_candidates=improvement_candidates,
                timeout_seconds=timeout_seconds,
            )
            if improvement_memory_warning:
                improvement_report["lesson_memory_warning"] = improvement_memory_warning
            if improvement_report["accepted"]:
                project_files = dict(improvement_report["project_files"])
                if lesson_store is not None and not improvement_report["baseline"]["passed"]:
                    try:
                        selected = improvement_report["selected_candidate"]["evaluation"]
                        lesson_store.add_verified_lesson(
                            language=language_id,
                            category=normalized_task.get("category", "general"),
                            diagnostic=improvement_report["baseline"].get("diagnostic", ""),
                            evaluator_result={
                                "passed": selected["passed"],
                                "status": selected["status"],
                                "return_code": selected.get("return_code"),
                            },
                        )
                    except Exception as error:
                        improvement_report["lesson_memory_warning"] = f"{type(error).__name__}: {error}"[:1000]

        report = repair_architect_project(
            normalized_task,
            project_files,
            generate=run_generation,
            evaluate=evaluator,
            max_attempts=max_repair_attempts,
            timeout_seconds=timeout_seconds,
            lesson_store=lesson_store,
        )
        final_files = report["project_files"]
        status = report["attempts"][-1]["result"]["status"]
        if report["passed"]:
            answer = "プロジェクトを生成し、指定されたテストに合格しました。\n\n" + "\n".join(
                f"- {path}" for path in final_files if not path.startswith(TEST_PREFIX)
            )
        else:
            answer = (
                "プロジェクトは生成しましたが、検証を完了できませんでした。"
                f" 状態: {status}\n\n"
                + "\n".join(f"- {path}" for path in final_files if not path.startswith(TEST_PREFIX))
            )
        return {
            "answer": answer,
            "engine": "origin_architect_verified",
            "language": language_id,
            "execution_status": status,
            "verified": bool(report["passed"]),
            "repair_attempts": report["repair_attempts"],
            "verification_report": report,
            "improvement_report": improvement_report,
            "improvement_enabled": bool(improvement_candidates),
            "project_files": {
                path: source for path, source in final_files.items()
                if not path.startswith(TEST_PREFIX)
            },
            "verification_note": (
                "検証はホスト側が提供したテストハーネスで行いました。"
                "テストの範囲外の正しさやセキュリティを保証するものではありません。"
            ),
        }

    return handle


def create_improving_verified_architect_handler(
    model,
    tokenizer,
    *,
    task_provider: Callable[..., Mapping[str, Any]],
    max_candidates: int = 3,
    lesson_store=None,
    **options,
) -> Callable[..., dict[str, Any]]:
    """Create the recommended Architect handler with multi-candidate improvement enabled.

    The returned callable follows the OriginAssistant architect_handler contract,
    so it can be injected directly into OriginAssistant.
    """
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or not 1 <= max_candidates <= 5:
        raise ValueError("max_candidates must be between 1 and 5")
    return create_verified_architect_handler(
        model,
        tokenizer,
        task_provider=task_provider,
        improvement_candidates=max_candidates,
        lesson_store=lesson_store,
        **options,
    )


class OriginAssistant:
    """Route messages to a conversation model or an injected Architect handler.

    The Architect handler contract is:
        handler(message, *, language, history) -> str | mapping with an "answer"

    The history passed to Architect is a snapshot from the same ConversationSession
    used by normal chat. Successful Architect replies are written back to that
    session so subsequent conversation turns retain the shared context.
    """

    def __init__(
        self,
        conversation: ConversationSession,
        *,
        architect_handler: Callable[..., str | Mapping[str, Any]] | None = None,
        memory_store=None,
        memory_limit: int = 2,
    ) -> None:
        if not isinstance(conversation, ConversationSession):
            raise TypeError("conversation must be a ConversationSession")
        if architect_handler is not None and not callable(architect_handler):
            raise TypeError("architect_handler must be callable")
        if memory_store is not None and not callable(getattr(memory_store, "search", None)):
            raise TypeError("memory_store must provide a search method")
        if not isinstance(memory_limit, int) or isinstance(memory_limit, bool) or memory_limit < 0:
            raise ValueError("memory_limit must be a non-negative integer")
        self.conversation = conversation
        self.architect_handler = architect_handler
        self.memory_store = memory_store
        self.memory_limit = memory_limit

    def handle(self, message: str, **conversation_options: Any) -> dict[str, Any]:
        """Handle one user message and return routing plus execution metadata."""
        route = route_request(message)
        if route["target"] == "conversation":
            if self.memory_store is not None:
                conversation_options.setdefault("memory_store", self.memory_store)
                conversation_options.setdefault("memory_limit", self.memory_limit)
            result = self.conversation.reply(message, **conversation_options)
            return {
                "status": "completed",
                "mode": "conversation",
                "route": route,
                **result,
            }

        if self.architect_handler is None:
            return {
                "status": "architect_unavailable",
                "mode": "architect",
                "route": route,
                "answer": None,
                "message": (
                    "Architectの実行ハンドラーが接続されていません。"
                    "モデルと安全な実行環境を設定してください。"
                ),
            }

        # A code request must never accidentally consume chat-only generation options.
        if conversation_options:
            unexpected = ", ".join(sorted(conversation_options))
            raise TypeError(
                "conversation options cannot be passed to Architect requests: "
                + unexpected
            )

        generated = self.architect_handler(
            message,
            language=route["language"],
            history=self.conversation.export_history(),
        )
        if isinstance(generated, str):
            answer = generated
            details: dict[str, Any] = {}
        elif isinstance(generated, Mapping):
            answer = generated.get("answer")
            details = dict(generated)
        else:
            raise TypeError("architect_handler must return text or a mapping")

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("architect_handler must return a non-empty answer")

        self.conversation.record_exchange(message, answer)
        return {
            "status": "completed",
            "mode": "architect",
            "route": route,
            **details,
            "answer": answer.strip(),
            "shared_history_turns": len(self.conversation.turns) // 2,
        }

    def clear_history(self) -> None:
        """Clear the shared transcript used by both conversation and Architect."""
        self.conversation.clear()
