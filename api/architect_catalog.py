"""Host-managed catalog of trusted Architect tasks and test harnesses."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from src.origin.code_tasks import validate_code_tasks


class TrustedArchitectTaskCatalog:
    """Load immutable-by-policy host tasks; never accept tests from API callers."""

    def __init__(self, path: str | Path, *, max_tasks: int = 1000,
                 max_file_bytes: int = 32 * 1024 * 1024):
        self.path = Path(path).expanduser()
        if not isinstance(max_tasks, int) or isinstance(max_tasks, bool) or not 1 <= max_tasks <= 10000:
            raise ValueError("max_tasks must be between 1 and 10000")
        if not isinstance(max_file_bytes, int) or isinstance(max_file_bytes, bool) or max_file_bytes < 1:
            raise ValueError("max_file_bytes must be positive")
        if not self.path.is_file():
            raise FileNotFoundError(f"trusted Architect task catalog not found: {self.path}")
        if self.path.stat().st_size > max_file_bytes:
            raise ValueError("trusted Architect task catalog exceeds the size limit")

        records: list[Mapping[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                if len(line.encode("utf-8")) > 2 * 1024 * 1024:
                    raise ValueError(f"task record on line {line_number} exceeds 2 MiB")
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid task JSON on line {line_number}") from error
                if not isinstance(record, Mapping):
                    raise ValueError(f"task on line {line_number} must be a JSON object")
                records.append(record)
                if len(records) > max_tasks:
                    raise ValueError(f"catalog exceeds the {max_tasks}-task limit")

        normalized = validate_code_tasks(records)
        self._tasks = {item["id"]: item for item in normalized}

    def get(self, task_id: str) -> dict[str, Any]:
        """Return a copy of a trusted task, including its host-owned tests."""
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be non-empty text")
        try:
            return dict(self._tasks[task_id.strip()])
        except KeyError as error:
            raise KeyError(task_id) from error

    def list_public(self) -> list[dict[str, str]]:
        """List task metadata without exposing trusted test source."""
        return [
            {
                "id": item["id"],
                "language": item["language"],
                "category": item["category"],
                "difficulty": item["difficulty"],
                "task_type": item["task_type"],
                "prompt": item["prompt"],
            }
            for item in self._tasks.values()
        ]

    def provider(self, task_id: str):
        """Create the handler-compatible provider bound to exactly one task."""
        trusted = self.get(task_id)

        def provide(message: str, *, language: str | None, history: list[dict]):
            if language is not None and language != trusted["language"]:
                raise ValueError("requested language does not match the trusted task")
            result = dict(trusted)
            if message.strip():
                result["prompt"] = (
                    trusted["prompt"]
                    + "\n\nAdditional user instruction (does not replace trusted tests):\n"
                    + message.strip()
                )
            return result

        return provide
