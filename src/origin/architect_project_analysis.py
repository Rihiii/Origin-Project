"""Deterministic project dependency and change-impact analysis for Architect.

This is a lightweight source-text heuristic, not a compiler or proof of runtime
behavior. It deliberately reports unresolved external references separately.
"""
from __future__ import annotations

import posixpath
import re
from collections import defaultdict, deque
from pathlib import PurePosixPath
from typing import Any, Mapping

from .polyglot_runner import TEST_PREFIX, normalize_language
from .polyglot_symbol_analysis import analyze_polyglot_symbols

MAX_FILES = 64
MAX_SOURCE_BYTES = 48_000


def _identifier_tokens(value: str) -> set[str]:
    """Split snake_case, kebab-case, dotted and CamelCase identifiers safely."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    spaced = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", spaced)
    return {token.lower() for token in re.findall(r"[A-Za-z]+|[0-9]+", spaced)}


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
                normalized = posixpath.normpath(normalized)
                if normalized in paths:
                    graph[path].add(normalized)
                elif include in paths:
                    graph[path].add(include)
                else:
                    unresolved[path].add(include)
        elif language == "java":
            for imported in re.findall(r"\bimport\s+(?:static\s+)?([\w.]+)\s*;", source):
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
    symbol_analysis = (
        _python_symbol_analysis(sources)
        if language == "python"
        else analyze_polyglot_symbols(language, sources)
    )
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
        "symbol_analysis": symbol_analysis,
        "analysis_limits": "File dependencies use static heuristics; Python symbols use AST and explicit imports; Java/C#/C++ symbols use lexical declaration and identifier matching, not compiler semantic analysis. Dynamic imports, reflection, macros, generated code and semantic references may be missed.",
    }


def analyze_architect_change_impact(
    language: str,
    before: Mapping[str, str],
    after: Mapping[str, str],
    *,
    test_source: str | None = None,
) -> dict:
    """Compare project snapshots and optionally prioritize (never omit) trusted tests."""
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
    symbol_impact = analyze_architect_symbol_impact(language, before, after)
    symbol_affected_files = set(symbol_impact.get("affected_files", []))
    affected.update(symbol_affected_files)
    test_prioritization = (
        select_architect_regression_tests(
            language,
            test_source,
            symbol_impact=symbol_impact,
            changed_files=sorted(changed | affected),
        )
        if test_source is not None
        else {
            "status": "not_provided",
            "priority_tests": [],
            "all_tests": [],
            "must_run_full_suite": True,
            "reason": "No trusted test source was supplied; run the full suite.",
        }
    )
    return {
        "added_files": sorted(added),
        "modified_files": sorted(modified),
        "removed_files": sorted(removed),
        "affected_dependents": sorted(affected),
        "requires_regression_tests": sorted(changed | affected),
        "symbol_impact": symbol_impact,
        "test_prioritization": test_prioritization,
        "before_dependency_graph": old["dependency_graph"],
        "after_dependency_graph": new["dependency_graph"],
        "new_dependency_cycles": new["dependency_cycles"],
        "analysis_limits": new["analysis_limits"],
    }


def _python_symbol_analysis(files: Mapping[str, str]) -> dict:
    """Extract Python definitions and explicit import-based symbol references with AST."""
    import ast
    import hashlib

    module_paths = set(files)
    definitions: list[dict] = []
    dependencies: list[dict] = []
    unresolved: list[dict] = []

    def resolve_module(path: str, module: str | None, level: int = 0) -> str | None:
        parts = list(PurePosixPath(path).parts[:-1])
        if level:
            package_parts = parts[:max(0, len(parts) - level + 1)]
            parts = package_parts
        if module:
            parts.extend(part for part in module.split(".") if part)
        candidates = ["/".join(parts) + ".py", "/".join((*parts, "__init__.py"))]
        return next((candidate for candidate in candidates if candidate in module_paths and candidate != path), None)

    for path, source in sorted(files.items()):
        try:
            tree = ast.parse(source, filename=path)
        except SyntaxError as error:
            unresolved.append({
                "file": path, "kind": "syntax_error",
                "line": error.lineno, "message": (error.msg or "invalid Python syntax")[:180],
            })
            continue

        import_aliases: dict[tuple[str, ...], dict[str, tuple[str, str | None, str]]] = {}
        scope: list[str] = []

        def resolve_import_alias(name: str):
            for depth in range(len(scope), -1, -1):
                aliases = import_aliases.get(tuple(scope[:depth]), {})
                if name in aliases:
                    return aliases[name]
            return None

        class Collector(ast.NodeVisitor):
            def visit_FunctionDef(self, node):
                name = ".".join((*scope, node.name)) if scope else node.name
                segment = ast.get_source_segment(source, node) or node.name
                definitions.append({
                    "file": path, "name": name, "kind": "function",
                    "line": node.lineno, "end_line": getattr(node, "end_lineno", node.lineno),
                    "fingerprint": hashlib.sha256(segment.encode("utf-8")).hexdigest(),
                })
                scope.append(node.name)
                self.generic_visit(node)
                scope.pop()

            visit_AsyncFunctionDef = visit_FunctionDef

            def visit_ClassDef(self, node):
                name = ".".join((*scope, node.name)) if scope else node.name
                segment = ast.get_source_segment(source, node) or node.name
                definitions.append({
                    "file": path, "name": name, "kind": "class",
                    "line": node.lineno, "end_line": getattr(node, "end_lineno", node.lineno),
                    "fingerprint": hashlib.sha256(segment.encode("utf-8")).hexdigest(),
                })
                scope.append(node.name)
                self.generic_visit(node)
                scope.pop()

            def visit_ImportFrom(self, node):
                target = resolve_module(path, node.module, node.level)
                for alias in node.names:
                    if alias.name == "*":
                        unresolved.append({
                            "file": path, "kind": "wildcard_import",
                            "module": node.module or "", "line": node.lineno,
                        })
                        continue
                    local_name = alias.asname or alias.name
                    import_aliases.setdefault(tuple(scope), {})[local_name] = (target or "", alias.name, "from_import")
                    if target is None:
                        unresolved.append({
                            "file": path, "kind": "unresolved_import",
                            "module": node.module or "", "symbol": alias.name,
                            "line": node.lineno,
                        })
                self.generic_visit(node)

            def visit_Import(self, node):
                for alias in node.names:
                    target = resolve_module(path, alias.name)
                    local_name = alias.asname or alias.name.split(".")[0]
                    import_aliases.setdefault(tuple(scope), {})[local_name] = (target or "", None, "module_import")
                    if target is None:
                        unresolved.append({
                            "file": path, "kind": "unresolved_import",
                            "module": alias.name, "line": node.lineno,
                        })
                self.generic_visit(node)

            def visit_Name(self, node):
                binding = resolve_import_alias(node.id)
                if isinstance(node.ctx, ast.Load) and binding is not None:
                    target, symbol, import_kind = binding
                    if target and import_kind != "module_import":
                        dependencies.append({
                            "source_file": path,
                            "source_symbol": ".".join(scope) if scope else "<module>",
                            "target_file": target,
                            "target_symbol": symbol or node.id,
                            "kind": "imported_symbol_reference",
                            "line": node.lineno,
                            "import_kind": import_kind,
                        })
                self.generic_visit(node)

            def visit_Attribute(self, node):
                binding = (
                    resolve_import_alias(node.value.id)
                    if isinstance(node.value, ast.Name) else None
                )
                if binding is not None:
                    target, symbol, import_kind = binding
                    if target:
                        dependencies.append({
                            "source_file": path,
                            "source_symbol": ".".join(scope) if scope else "<module>",
                            "target_file": target,
                            "target_symbol": node.attr if symbol is None else symbol,
                            "kind": "module_attribute_reference",
                            "line": node.lineno,
                            "import_kind": import_kind,
                        })
                self.generic_visit(node)

        Collector().visit(tree)

    unique = {
        (
            item["source_file"], item["source_symbol"], item["target_file"],
            item["target_symbol"], item["kind"], item["line"],
        ): item
        for item in dependencies
    }
    return {
        "language": "python",
        "definitions": sorted(definitions, key=lambda item: (item["file"], item["line"], item["name"])),
        "dependencies": sorted(unique.values(), key=lambda item: (
            item["source_file"], item["line"], item["target_file"], item["target_symbol"]
        )),
        "unresolved": unresolved,
        "analysis_method": "Python AST plus explicit imports; inferred references are not proof of runtime call behavior.",
    }



def _transitive_symbol_impact(
    changed_keys: set[tuple[str, str, str]],
    reports: tuple[dict, ...],
    *,
    max_depth: int = 12,
    max_nodes: int = 500,
) -> dict:
    """Trace reverse symbol-reference edges with bounded, cycle-safe BFS.

    Edges are heuristic references. The returned chains explain why a symbol
    may be affected; they do not prove runtime execution or semantic binding.
    """
    reverse: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    for report in reports:
        for dependency in report.get("dependencies", []):
            source = (
                dependency.get("source_file", ""),
                dependency.get("source_symbol", "<file_scope>"),
            )
            target = (
                dependency.get("target_file", ""),
                dependency.get("target_symbol", ""),
            )
            if all(source) and all(target) and source != target:
                reverse[target].add(source)

    seeds = sorted({(file, name) for file, name, _kind in changed_keys})
    best_depth: dict[tuple[str, str], int] = {}
    chains: dict[tuple[tuple[str, str], ...], dict] = {}
    truncated = False
    for seed in seeds:
        queue = deque([(seed, (seed,))])
        visited_depth = {seed: 0}
        visited_nodes = 0
        while queue:
            target, path = queue.popleft()
            depth = len(path) - 1
            if depth >= max_depth:
                if reverse.get(target):
                    truncated = True
                continue
            for source in sorted(reverse.get(target, ())):
                if source in path:
                    continue
                next_path = (*path, source)
                next_depth = depth + 1
                visited_nodes += 1
                if visited_nodes > max_nodes:
                    truncated = True
                    queue.clear()
                    break
                previous = visited_depth.get(source)
                if previous is not None and previous <= next_depth:
                    continue
                visited_depth[source] = next_depth
                best_depth[source] = min(best_depth.get(source, next_depth), next_depth)
                chains[next_path] = {
                    "changed_symbol": {"file": seed[0], "symbol": seed[1]},
                    "affected_symbol": {"file": source[0], "symbol": source[1]},
                    "depth": next_depth,
                    "chain": [
                        {"file": file, "symbol": symbol}
                        for file, symbol in next_path
                    ],
                }
                queue.append((source, next_path))

    ordered_chains = sorted(
        chains.values(),
        key=lambda item: (
            item["depth"], item["changed_symbol"]["file"],
            item["changed_symbol"]["symbol"],
            item["affected_symbol"]["file"], item["affected_symbol"]["symbol"],
            tuple((node["file"], node["symbol"]) for node in item["chain"]),
        ),
    )
    affected = sorted(best_depth)
    return {
        "transitive_affected_symbols": [
            {"file": file, "symbol": symbol, "minimum_depth": best_depth[(file, symbol)]}
            for file, symbol in affected
        ],
        "transitive_affected_files": sorted({file for file, _symbol in affected}),
        "impact_chains": ordered_chains,
        "impact_analysis_limits": {
            "max_depth": max_depth,
            "max_nodes_per_changed_symbol": max_nodes,
            "truncated": truncated,
            "method": "bounded reverse-reference BFS; lexical/import references are candidates, not semantic proof",
        },
    }

def analyze_architect_symbol_impact(
    language: str,
    before: Mapping[str, str],
    after: Mapping[str, str],
) -> dict:
    """Compare symbol definitions and report likely dependents of changed symbols.

    Python uses AST and explicit imports. Java, C# and C++ use bounded lexical
    declarations and identifier occurrences; these are candidates, not semantic proof.
    """
    language = normalize_language(language)
    old_project = analyze_architect_project(language, before)
    new_project = analyze_architect_project(language, after)
    if language != "python":
        old_sources = {path: before[path] for path in old_project["files"]}
        new_sources = {path: after[path] for path in new_project["files"]}
        old_report = analyze_polyglot_symbols(language, old_sources)
        new_report = analyze_polyglot_symbols(language, new_sources)
        if old_report["status"] != "analyzed" or new_report["status"] != "analyzed":
            return {
                "language": language, "status": "not_supported",
                "changed_symbols": [], "affected_symbols": [],
                "affected_files": [],
                "analysis_method": new_report.get("analysis_method", "解析未対応"),
            }
        def poly_index(report):
            return {
                (item["file"], item["name"], item["kind"]): item["fingerprint"]
                for item in report["definitions"]
            }
        old_index, new_index = poly_index(old_report), poly_index(new_report)
        changed_keys = {
            key for key in set(old_index) | set(new_index)
            if old_index.get(key) != new_index.get(key)
        }
        changed = [
            {"file": file, "name": name, "kind": kind,
             "change": "added" if key not in old_index else
                       "removed" if key not in new_index else "modified"}
            for key in sorted(changed_keys)
            for file, name, kind in [key]
        ]
        affected = set()
        for report in (old_report, new_report):
            for dependency in report["dependencies"]:
                target = (dependency["target_file"], dependency["target_symbol"])
                if any((file, name) == target for file, name, _kind in changed_keys):
                    affected.add((
                        dependency["source_file"], dependency["source_symbol"],
                        dependency.get("source_symbol_kind", "unknown"),
                        dependency["target_file"], dependency["target_symbol"],
                        dependency["kind"], dependency["line"],
                        dependency.get("column", 0),
                    ))
        affected_symbols = [
            {
                "file": source_file, "symbol": source_symbol,
                "symbol_kind": source_symbol_kind,
                "depends_on_file": target_file, "depends_on_symbol": target_symbol,
                "reference_kind": reference_kind, "line": line, "column": column,
            }
            for (
                source_file, source_symbol, source_symbol_kind,
                target_file, target_symbol, reference_kind, line, column,
            ) in sorted(affected)
        ]
        transitive = _transitive_symbol_impact(
            changed_keys, (old_report, new_report)
        )
        return {
            "language": language, "status": "analyzed",
            "changed_symbols": changed,
            "affected_symbols": affected_symbols,
            "affected_files": sorted({item["file"] for item in affected_symbols}),
            **transitive,
            "analysis_method": new_report["analysis_method"],
            "unresolved_imports": new_report["unresolved"],
        }
    old_sources = {path: before[path] for path in old_project["files"]}
    new_sources = {path: after[path] for path in new_project["files"]}
    old_report = _python_symbol_analysis(old_sources)
    new_report = _python_symbol_analysis(new_sources)

    def index(report: dict) -> dict[tuple[str, str, str], str]:
        return {
            (item["file"], item["name"], item["kind"]): item["fingerprint"]
            for item in report["definitions"]
        }

    old, new = index(old_report), index(new_report)
    changed_keys = {
        key for key in set(old) | set(new)
        if old.get(key) != new.get(key)
    }
    changed = [
        {"file": file, "name": name, "kind": kind,
         "change": "added" if key not in old else "removed" if key not in new else "modified"}
        for key in sorted(changed_keys)
        for file, name, kind in [key]
    ]
    # Dependents are resolved by explicit imported symbols. Module-level imports
    # conservatively affect all imported symbols from the changed module.
    affected = set()
    for report in (old_report, new_report):
        for dependency in report["dependencies"]:
            target_key = (
                dependency["target_file"], dependency["target_symbol"],
            )
            exact_symbol_changed = any(
                (file, name) == target_key for file, name, _kind in changed_keys
            )
            imported_module_changed = (
                dependency["import_kind"] == "module_import"
                and any(file == dependency["target_file"] for file, _name, _kind in changed_keys)
            )
            if exact_symbol_changed or imported_module_changed:
                affected.add((
                    dependency["source_file"], dependency["source_symbol"],
                    dependency["target_file"], dependency["target_symbol"],
                ))
    affected_symbols = [
        {"file": source_file, "symbol": source_symbol,
         "depends_on_file": target_file, "depends_on_symbol": target_symbol}
        for source_file, source_symbol, target_file, target_symbol in sorted(affected)
    ]
    transitive = _transitive_symbol_impact(
        changed_keys, (old_report, new_report)
    )
    return {
        "language": language,
        "status": "analyzed",
        "changed_symbols": changed,
        "affected_symbols": affected_symbols,
        "affected_files": sorted({item["file"] for item in affected_symbols}),
        **transitive,
        "analysis_method": new_report["analysis_method"],
        "unresolved_imports": new_report["unresolved"],
    }

def analyze_architect_symbols(language: str, files: Mapping[str, str]) -> dict:
    """Return bounded symbol definitions and explicit cross-file references."""
    language = normalize_language(language)
    if language != "python":
        project = analyze_architect_project(language, files)
        report = analyze_polyglot_symbols(
            language, {path: source for path, source in files.items()
                       if not path.startswith(TEST_PREFIX)}
        )
        report["project_file_count"] = len(project["files"])
        return report
    project = analyze_architect_project(language, files)
    source_files = {
        path: source for path, source in files.items()
        if not path.startswith(TEST_PREFIX)
    }
    report = _python_symbol_analysis(source_files)
    report["status"] = "analyzed"
    report["project_file_count"] = len(project["files"])
    return report



def select_architect_regression_tests(
    language: str,
    test_source: str,
    *,
    symbol_impact: Mapping[str, Any] | None = None,
    changed_files: list[str] | None = None,
) -> dict:
    """Prioritize likely relevant Python tests without ever authorizing test omission.

    The returned order is a convenience for fast feedback. Callers must still run
    the complete trusted test suite before accepting a project.
    """
    language = normalize_language(language)
    if not isinstance(test_source, str):
        raise TypeError("test_source must be a string")
    if len(test_source.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError("test source exceeds the analysis size limit")
    if language != "python":
        return {
            "status": "not_supported",
            "language": language,
            "priority_tests": [],
            "all_tests": [],
            "must_run_full_suite": True,
            "reason": "Automatic test prioritization is currently implemented for Python only.",
        }

    import ast

    try:
        tree = ast.parse(test_source, filename="trusted_test_harness.py")
    except SyntaxError as error:
        return {
            "status": "parse_error",
            "language": language,
            "priority_tests": [],
            "all_tests": [],
            "must_run_full_suite": True,
            "reason": f"Test source could not be parsed at line {error.lineno}; run the full trusted suite.",
        }

    module_aliases: dict[str, str] = {}
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom):
            for alias in statement.names:
                module_aliases[alias.asname or alias.name] = alias.name
        elif isinstance(statement, ast.Import):
            for alias in statement.names:
                module_aliases[alias.asname or alias.name.split(".")[0]] = alias.name

    tests = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            # Test function names are useful labels too (e.g. test_calculate_boundary).
            # Treat their suffix tokens as weak hints, never as execution evidence.
            names = _identifier_tokens(node.name.removeprefix("test_"))
            for child in ast.walk(node):
                if isinstance(child, ast.Name):
                    names.update(_identifier_tokens(child.id))
                elif isinstance(child, ast.Attribute):
                    names.update(_identifier_tokens(child.attr))
            aliases = dict(module_aliases)
            for child in ast.walk(node):
                if isinstance(child, ast.ImportFrom):
                    for alias in child.names:
                        aliases[alias.asname or alias.name] = alias.name
                elif isinstance(child, ast.Import):
                    for alias in child.names:
                        aliases[alias.asname or alias.name.split(".")[0]] = alias.name
            for local_name, imported_name in aliases.items():
                if local_name in names:
                    names.update(_identifier_tokens(imported_name))
            tests.append({
                "name": node.name,
                "line": node.lineno,
                "names": names,
            })
    all_tests = sorted(
        ({"name": item["name"], "line": item["line"]} for item in tests),
        key=lambda item: (item["line"], item["name"]),
    )
    if not tests:
        return {
            "status": "no_tests_found",
            "language": language,
            "priority_tests": [],
            "all_tests": [],
            "must_run_full_suite": True,
            "reason": "No test_* functions were found; run the full trusted suite.",
        }

    relevant = set()
    impact = symbol_impact or {}
    for item in impact.get("changed_symbols", []):
        if isinstance(item, Mapping) and isinstance(item.get("name"), str):
            relevant.update(_identifier_tokens(item["name"]))
    for item in impact.get("affected_symbols", []):
        if isinstance(item, Mapping) and isinstance(item.get("symbol"), str):
            relevant.update(_identifier_tokens(item["symbol"]))
        if isinstance(item, Mapping) and isinstance(item.get("depends_on_symbol"), str):
            relevant.update(_identifier_tokens(item["depends_on_symbol"]))
    file_tokens = set()
    for path in changed_files or []:
        if isinstance(path, str):
            stem = PurePosixPath(path).stem
            if stem and stem != "__init__":
                file_tokens.update(_identifier_tokens(stem))
    relevant.update(file_tokens)

    ranked = []
    for item in tests:
        matched = sorted(item["names"] & relevant)
        score = len(matched)
        ranked.append({
            "name": item["name"],
            "line": item["line"],
            "score": score,
            "matched_symbols": matched,
        })
    ranked.sort(key=lambda item: (-item["score"], item["line"], item["name"]))
    matched_tests = [item for item in ranked if item["score"] > 0]
    status = "prioritized" if matched_tests else "fallback_full_suite"
    return {
        "status": status,
        "language": language,
        "priority_tests": [
            {key: item[key] for key in ("name", "line", "score", "matched_symbols")}
            for item in matched_tests
        ],
        "all_tests": all_tests,
        "must_run_full_suite": True,
        "reason": (
            "Name-based AST matching prioritizes likely relevant tests; all trusted tests remain mandatory."
            if matched_tests else
            "No reliable name match was found; run the full trusted suite without filtering."
        ),
    }
