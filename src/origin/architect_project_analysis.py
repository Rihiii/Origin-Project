"""Deterministic project dependency and change-impact analysis for Architect.

This is a lightweight source-text heuristic, not a compiler or proof of runtime
behavior. It deliberately reports unresolved external references separately.
"""
from __future__ import annotations

import re
from collections import defaultdict, deque
from pathlib import PurePosixPath
from typing import Mapping

from .polyglot_runner import TEST_PREFIX, normalize_language

MAX_FILES = 64
MAX_SOURCE_BYTES = 48_000


def _module_path(module: str) -> tuple[str, ...]:
    return tuple(part for part in module.strip().split(".") if part)


def _python_dependencies(path: str, source: str, paths: set[str]) -> tuple[set[str], set[str]]:
    internal, external = set(), set()
    current_parts = list(PurePosixPath(path).parts[:-1])
    for match in re.finditer(r"(?m)^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", source):
        module = match.group(1) or match.group(2)
        parts = _module_path(module)
        candidates = [
            "/".join((*parts, "__init__.py")),
            "/".join((*parts,)) + ".py",
        ]
        if match.group(1) and match.group(1).startswith("."):
            dots = len(match.group(1)) - len(match.group(1).lstrip("."))
            relative = current_parts[:max(0, len(current_parts) - dots + 1)]
            suffix = _module_path(match.group(1)[dots:])
            candidates = ["/".join((*relative, *suffix, "__init__.py")),
                          "/".join((*relative, *suffix)) + ".py"]
        found = next((candidate for candidate in candidates if candidate in paths and candidate != path), None)
        if found:
            internal.add(found)
        elif module.split(".")[0] not in {"os", "sys", "re", "json", "math", "typing", "pathlib", "collections", "dataclasses", "itertools", "functools", "unittest", "asyncio", "subprocess", "time", "random", "hashlib", "logging"}:
            external.add(module)
    return internal, external


def _analyze(language: str, files: Mapping[str, str]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    paths = set(files)
    graph: dict[str, set[str]] = {path: set() for path in paths}
    unresolved: dict[str, set[str]] = {path: set() for path in paths}
    class_index: dict[str, str] = {}
    namespace_index: dict[str, str] = {}
    if language in {"java", "csharp"}:
        for path, source in files.items():
            classes = re.findall(r"\b(?:class|interface|struct|record|enum)\s+(\w+)", source)
            for name in classes:
                class_index[name] = path
            ns = re.search(r"(?m)^\s*namespace\s+([\w.]+)", source)
            if ns:
                namespace_index[ns.group(1)] = path
            if language == "java":
                package = re.search(r"(?m)^\s*package\s+([\w.]+)\s*;", source)
                if package:
                    namespace_index[package.group(1)] = path
    for path, source in files.items():
        if language == "python":
            internal, external = _python_dependencies(path, source, paths)
            graph[path].update(internal)
            unresolved[path].update(external)
        elif language == "cpp":
            for include in re.findall(r'(?m)^\s*#\s*include\s*"([^"]+)"', source):
                normalized = PurePosixPath(path).parent.joinpath(include).as_posix()
                normalized = str(PurePosixPath(normalized))
                if normalized in paths:
                    graph[path].add(normalized)
                elif include in paths:
                    graph[path].add(include)
                else:
                    unresolved[path].add(include)
        elif language == "java":
            for imported in re.findall(r"(?m)^\s*import\s+(?:static\s+)?([\w.]+)\s*;", source):
                symbol = imported.rsplit(".", 1)[-1]
                if symbol in class_index and class_index[symbol] != path:
                    graph[path].add(class_index[symbol])
                elif len([
                    candidate for candidate in paths
                    if PurePosixPath(candidate).stem == symbol and candidate != path
                    and PurePosixPath(candidate).parent.as_posix().endswith(imported.rsplit(".", 1)[0].replace(".", "/"))
                ]) == 1:
                    graph[path].add(next(
                        candidate for candidate in paths
                        if PurePosixPath(candidate).stem == symbol and candidate != path
                        and PurePosixPath(candidate).parent.as_posix().endswith(imported.rsplit(".", 1)[0].replace(".", "/"))
                    ))
                elif imported.rsplit(".", 1)[0] in namespace_index:
                    target = namespace_index[imported.rsplit(".", 1)[0]]
                    if target != path:
                        graph[path].add(target)
                elif not imported.startswith(("java.", "javax.", "org.junit.")):
                    unresolved[path].add(imported)
        elif language == "csharp":
            for imported in re.findall(r"(?m)^\s*using\s+([\w.]+)\s*;", source):
                if imported in namespace_index and namespace_index[imported] != path:
                    graph[path].add(namespace_index[imported])
                elif imported not in {"System", "System.IO", "System.Linq", "System.Collections.Generic", "System.Threading", "System.Threading.Tasks"}:
                    unresolved[path].add(imported)
            for symbol in re.findall(r"\bnew\s+(\w+)\s*\(", source):
                if symbol in class_index and class_index[symbol] != path:
                    graph[path].add(class_index[symbol])
        else:
            raise ValueError("unsupported language")
    return graph, unresolved


def _cycles(graph: Mapping[str, set[str]]) -> list[list[str]]:
    visiting: list[str] = []
    active: set[str] = set()
    done: set[str] = set()
    found: set[tuple[str, ...]] = set()

    def visit(node: str) -> None:
        if node in active:
            start = visiting.index(node)
            cycle = tuple(visiting[start:] + [node])
            found.add(cycle)
            return
        if node in done:
            return
        active.add(node)
        visiting.append(node)
        for target in sorted(graph.get(node, ())):
            visit(target)
        visiting.pop()
        active.remove(node)
        done.add(node)

    for node in sorted(graph):
        visit(node)
    return [list(item) for item in sorted(found)]


def analyze_architect_project(language: str, files: Mapping[str, str]) -> dict:
    """Build a bounded file dependency graph, unresolved references and cycle list."""
    language = normalize_language(language)
    if not isinstance(files, Mapping) or not files:
        raise ValueError("files must be a non-empty source mapping")
    if len(files) > MAX_FILES:
        raise ValueError(f"project may contain at most {MAX_FILES} files")
    sources = {}
    total = 0
    for path, source in files.items():
        if not isinstance(path, str) or not isinstance(source, str):
            raise TypeError("project paths and source must be strings")
        if path.startswith(TEST_PREFIX):
            continue
        pure = PurePosixPath(path)
        if not path or pure.is_absolute() or "\\" in path or "\x00" in path or any(part in {"", ".", ".."} for part in path.split("/")):
            raise ValueError(f"unsafe project path: {path!r}")
        if pure.suffix.lower() not in {
            "python": {".py"}, "java": {".java"}, "csharp": {".cs"},
            "cpp": {".h", ".hpp", ".hh", ".c", ".cc", ".cpp"},
        }[language]:
            raise ValueError(f"unsupported source extension: {path}")
        total += len(source.encode("utf-8"))
        sources[pure.as_posix()] = source
    if not sources:
        raise ValueError("project contains no source files")
    if total > MAX_SOURCE_BYTES:
        raise ValueError(f"project exceeds {MAX_SOURCE_BYTES} source bytes")
    graph, unresolved = _analyze(language, sources)
    dependents: dict[str, set[str]] = defaultdict(set)
    for source, targets in graph.items():
        for target in targets:
            dependents[target].add(source)
    return {
        "language": language,
        "files": sorted(sources),
        "dependency_graph": {path: sorted(graph[path]) for path in sorted(graph)},
        "dependents": {path: sorted(dependents.get(path, set())) for path in sorted(graph)},
        "unresolved_external_references": {path: sorted(values) for path, values in sorted(unresolved.items()) if values},
        "dependency_cycles": _cycles(graph),
        "analysis_limits": "Static text heuristics only; dynamic imports, reflection, macros, generated code and semantic references may be missed.",
    }


def analyze_architect_change_impact(language: str, before: Mapping[str, str], after: Mapping[str, str]) -> dict:
    """Compare two project snapshots and find transitive dependents of changed files."""
    old = analyze_architect_project(language, before)
    new = analyze_architect_project(language, after)
    old_files, new_files = set(old["files"]), set(new["files"])
    added = new_files - old_files
    removed = old_files - new_files
    modified = {path for path in old_files & new_files if before[path] != after[path]}
    changed = added | removed | modified
    reverse: dict[str, set[str]] = defaultdict(set)
    # Include both snapshots: a removed module still affects files that imported
    # it before deletion, even though those imports are unresolved in the new graph.
    for snapshot in (old, new):
        for source, dependencies in snapshot["dependency_graph"].items():
            for dependency in dependencies:
                reverse[dependency].add(source)
    affected = set()
    queue = deque(sorted(changed))
    while queue:
        item = queue.popleft()
        for dependent in reverse.get(item, ()):
            if dependent not in affected and dependent not in changed:
                affected.add(dependent)
                queue.append(dependent)
    return {
        "added_files": sorted(added),
        "modified_files": sorted(modified),
        "removed_files": sorted(removed),
        "affected_dependents": sorted(affected),
        "requires_regression_tests": sorted(changed | affected),
        "before_dependency_graph": old["dependency_graph"],
        "after_dependency_graph": new["dependency_graph"],
        "new_dependency_cycles": new["dependency_cycles"],
        "analysis_limits": new["analysis_limits"],
    }
