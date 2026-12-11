"""Language-specific engineering guidance for the Architect specialist."""
from __future__ import annotations

from typing import Any

LANGUAGE_PROFILES: dict[str, dict[str, Any]] = {
    "python": {
        "display_name": "Python",
        "extensions": [".py"],
        "project_guidance": (
            "Use clear modules and functions, type hints where useful, explicit input validation, "
            "standard-library solutions unless dependencies are requested, and deterministic behavior. "
            "Avoid mutable default arguments and broad exception swallowing."
        ),
        "build_contract": (
            "The host runs the trusted Python test harness with Python unittest. "
            "Keep source files as .py and do not create or replace __origin_tests__ files."
        ),
        "edge_cases": "empty inputs, None where relevant, boundary values, invalid types, and Unicode text",
    },
    "java": {
        "display_name": "Java",
        "extensions": [".java"],
        "project_guidance": (
            "Use standard Java source files with public class names matching filenames, "
            "explicit access modifiers, appropriate types, and small cohesive methods. "
            "Avoid preview language features and external dependencies unless requested."
        ),
        "build_contract": (
            "The host compiles all .java files using javac with UTF-8 encoding, then runs the trusted "
            "OriginTests harness. Provide a compilable project; do not replace __origin_tests__/OriginTests.java."
        ),
        "edge_cases": "null handling, integer overflow, empty collections, Unicode, and collection boundaries",
    },
    "csharp": {
        "display_name": "C#",
        "extensions": [".cs"],
        "project_guidance": (
            "Use idiomatic modern C#, nullable-aware APIs where practical, clear namespaces, "
            "appropriate access modifiers, and explicit resource disposal. Keep the project self-contained."
        ),
        "build_contract": (
            "The host uses dotnet build on the supplied .csproj and then executes the built assembly. "
            "The host creates Origin.csproj automatically. Do not provide a .csproj or replace __origin_tests__/OriginTests.cs."
        ),
        "edge_cases": "nullability, integer overflow, empty enumerables, disposal, and culture-sensitive parsing",
    },
    "cpp": {
        "display_name": "C++",
        "extensions": [".cpp", ".hpp", ".h", ".cc", ".c"],
        "project_guidance": (
            "Target C++20. Prefer RAII, value semantics, const-correctness, standard containers, "
            "and explicit ownership. Avoid raw owning pointers, undefined behavior, and non-standard extensions."
        ),
        "build_contract": (
            "The host compiles source with g++ -std=c++20 and runs the trusted origin_tests.cpp harness. "
            "Keep headers and implementation files self-contained; do not replace __origin_tests__/origin_tests.cpp."
        ),
        "edge_cases": "empty containers, iterator validity, signed/unsigned conversions, overflow, and object lifetime",
    },
}


def get_architect_language_profile(language: str) -> dict[str, Any]:
    """Return a defensive copy of the supported language engineering profile."""
    if not isinstance(language, str):
        raise ValueError("language must be text")
    key = language.strip().lower()
    if key not in LANGUAGE_PROFILES:
        raise ValueError(f"unsupported Architect language: {language}")
    return {"language": key, **{
        field: list(value) if isinstance(value, list) else value
        for field, value in LANGUAGE_PROFILES[key].items()
    }}


def format_architect_language_guidance(language: str) -> str:
    """Format the selected language contract for Architect planning and coding prompts."""
    profile = get_architect_language_profile(language)
    return (
        f"Language profile: {profile['display_name']} ({profile['language']})\n"
        f"Allowed source extensions: {', '.join(profile['extensions'])}\n"
        f"Engineering conventions: {profile['project_guidance']}\n"
        f"Build and test contract: {profile['build_contract']}\n"
        f"Mandatory edge-case review: {profile['edge_cases']}\n"
    )
