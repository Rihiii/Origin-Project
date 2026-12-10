"""Build local Docker images required by the multilingual Architect evaluator."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

from .polyglot_runner import LANGUAGE_IMAGES, normalize_language


def build_polyglot_images(
    languages: Iterable[str] = ("python", "java", "csharp", "cpp"),
    *,
    docker_executable: str = "docker",
    dockerfile: str | Path = "docker/architect-polyglot.Dockerfile",
    context: str | Path = ".",
    timeout_seconds: float = 900.0,
) -> dict:
    """Build the fixed compiler images; no user-supplied Docker commands are accepted."""
    if not isinstance(docker_executable, str) or not docker_executable.strip():
        raise ValueError("docker_executable must be a non-empty executable name")
    normalized = list(dict.fromkeys(normalize_language(item) for item in languages))
    if not normalized:
        raise ValueError("at least one language image must be selected")
    if shutil.which(docker_executable) is None:
        return {
            "complete": False,
            "built": [],
            "failed": normalized,
            "results": [
                {"language": language, "status": "docker_unavailable",
                 "image": LANGUAGE_IMAGES[language],
                 "stderr": "Docker CLI was not found or is not available on PATH."}
                for language in normalized
            ],
        }

    dockerfile_path = Path(dockerfile)
    context_path = Path(context)
    if not dockerfile_path.is_file():
        raise FileNotFoundError(f"Dockerfile does not exist: {dockerfile_path}")
    if not context_path.is_dir():
        raise NotADirectoryError(f"Docker build context does not exist: {context_path}")

    results = []
    for language in normalized:
        command = [
            docker_executable, "build",
            "--target", language,
            "--tag", LANGUAGE_IMAGES[language],
            "--file", str(dockerfile_path),
            str(context_path),
        ]
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=timeout_seconds, check=False,
            )
            results.append({
                "language": language,
                "image": LANGUAGE_IMAGES[language],
                "status": "built" if completed.returncode == 0 else "build_failed",
                "return_code": completed.returncode,
                "stdout": completed.stdout[-6000:],
                "stderr": completed.stderr[-6000:],
            })
        except subprocess.TimeoutExpired:
            results.append({
                "language": language, "image": LANGUAGE_IMAGES[language],
                "status": "timeout", "return_code": None,
                "stdout": "", "stderr": "Docker image build exceeded its time limit.",
            })
    built = [item["language"] for item in results if item["status"] == "built"]
    failed = [item["language"] for item in results if item["status"] != "built"]
    return {
        "format": "origin-architect-polyglot-image-build",
        "version": 1,
        "complete": not failed,
        "built": built,
        "failed": failed,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build ORIGIN Architect compiler images.")
    parser.add_argument("--languages", nargs="+", default=["python", "java", "csharp", "cpp"])
    parser.add_argument("--docker", default="docker")
    parser.add_argument("--dockerfile", default="docker/architect-polyglot.Dockerfile")
    parser.add_argument("--context", default=".")
    parser.add_argument("--output", default="-")
    args = parser.parse_args(argv)
    report = build_polyglot_images(
        args.languages,
        docker_executable=args.docker,
        dockerfile=args.dockerfile,
        context=args.context,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output == "-":
        print(rendered)
    else:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
