"""Java・C#・C++向けの限定的な字句ベースシンボル解析。

コンパイラや完全な構文解析器ではありません。文字列・コメントを除外した
ソースから型・メソッド・関数の宣言候補と、他ファイルでの識別子出現を抽出します。
"""
from __future__ import annotations

import hashlib
import re
from typing import Mapping

_SUPPORTED = {"java", "csharp", "cpp"}
_CONTROL_NAMES = {
    "if", "for", "while", "switch", "catch", "return", "throw",
    "sizeof", "alignof", "decltype", "new", "delete", "using",
}


def _mask_non_code(source: str) -> str:
    """コメントと通常の文字列リテラルを空白化し、行番号を保持する。"""
    chars = list(source)
    i = 0
    state = "code"
    quote = ""
    while i < len(chars):
        ch = chars[i]
        nxt = chars[i + 1] if i + 1 < len(chars) else ""
        if state == "code":
            if ch == "/" and nxt == "/":
                chars[i] = chars[i + 1] = " "
                i += 2
                state = "line_comment"
                continue
            if ch == "/" and nxt == "*":
                chars[i] = chars[i + 1] = " "
                i += 2
                state = "block_comment"
                continue
            if ch in {"'", '"'}:
                quote = ch
                chars[i] = " "
                state = "string"
        elif state == "line_comment":
            if ch == "\n":
                state = "code"
            else:
                chars[i] = " "
        elif state == "block_comment":
            if ch == "*" and nxt == "/":
                chars[i] = chars[i + 1] = " "
                i += 2
                state = "code"
                continue
            if ch != "\n":
                chars[i] = " "
        elif state == "string":
            if ch == "\\":
                chars[i] = " "
                if i + 1 < len(chars):
                    if chars[i + 1] != "\n":
                        chars[i + 1] = " "
                    i += 2
                    continue
            elif ch == quote:
                chars[i] = " "
                state = "code"
            elif ch != "\n":
                chars[i] = " "
        i += 1
    return "".join(chars)


def _end_line_for_body(masked: str, opening_brace: int) -> tuple[int, bool]:
    depth = 0
    for index in range(opening_brace, len(masked)):
        if masked[index] == "{":
            depth += 1
        elif masked[index] == "}":
            depth -= 1
            if depth == 0:
                return masked.count("\n", 0, index) + 1, True
    return masked.count("\n") + 1, False


def analyze_polyglot_symbols(language: str, files: Mapping[str, str]) -> dict:
    """型・関数・メソッド候補と字句上のファイル間参照を抽出する。"""
    if language not in _SUPPORTED:
        return {
            "language": language, "status": "not_supported",
            "definitions": [], "dependencies": [], "unresolved": [],
            "analysis_method": "この言語の字句解析は未対応です。",
        }

    definitions: list[dict] = []
    unresolved: list[dict] = []
    masked_by_file: dict[str, str] = {}

    for path, source in sorted(files.items()):
        masked = _mask_non_code(source)
        masked_by_file[path] = masked
        candidates: list[tuple[int, int, str, str]] = []

        type_pattern = re.compile(
            r"\b(class|interface|struct|enum|record|union)\s+([A-Za-z_][A-Za-z0-9_]*)"
        )
        for match in type_pattern.finditer(masked):
            candidates.append((match.start(), match.end(), match.group(2), match.group(1)))

        function_pattern = re.compile(
            r"(?m)^[ \t]*(?:(?:public|private|protected|internal|static|"
            r"virtual|override|abstract|final|inline|constexpr|extern|friend|"
            r"async|synchronized|native|default|explicit|inline|constexpr)\s+)*"
            r"(?:<[A-Za-z0-9_, \s:?<>]+>\s*)?"
            r"(?:[A-Za-z_~][A-Za-z0-9_:<>.?\[\]&*]*\s+)+"
            r"(~?[A-Za-z_][A-Za-z0-9_]*)\s*"
            r"\([^;{}\n]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{"
        )
        for match in function_pattern.finditer(masked):
            name = match.group(1)
            if name not in _CONTROL_NAMES:
                candidates.append((match.start(1), match.end(1), name, "function"))

        # C# / Java constructors have no return type; recognize only access-modified forms.
        if language in {"java", "csharp"}:
            constructor_pattern = re.compile(
                r"(?m)^[ \t]*(?:public|protected|internal|private)\s+"
                r"([A-Z][A-Za-z0-9_]*)\s*\([^;{}\n]*\)\s*\{"
            )
            for match in constructor_pattern.finditer(masked):
                candidates.append((match.start(1), match.end(1), match.group(1), "constructor"))

        seen = set()
        for start, end, name, kind in sorted(candidates):
            identity = (start, name, kind)
            if identity in seen:
                continue
            seen.add(identity)
            opening = masked.find("{", end)
            if opening < 0:
                line = masked.count("\n", 0, start) + 1
                end_line, balanced = line, True
                segment = masked[start:end]
            else:
                line = masked.count("\n", 0, start) + 1
                end_line, balanced = _end_line_for_body(masked, opening)
                # Fingerprint declaration and balanced body without comments or strings.
                depth = 0
                close = opening
                for close in range(opening, len(masked)):
                    if masked[close] == "{":
                        depth += 1
                    elif masked[close] == "}":
                        depth -= 1
                        if depth == 0:
                            break
                segment = masked[start:close + 1] if depth == 0 else masked[start:]
            definitions.append({
                "file": path, "name": name, "kind": kind,
                "line": line, "end_line": end_line,
                "fingerprint": hashlib.sha256(segment.encode("utf-8")).hexdigest(),
                "body_balanced": balanced if opening >= 0 else True,
            })
            if opening >= 0 and not balanced:
                unresolved.append({
                    "file": path, "kind": "unbalanced_body",
                    "symbol": name, "line": line,
                })

    dependencies = []
    by_name: dict[str, list[dict]] = {}
    for definition in definitions:
        by_name.setdefault(definition["name"], []).append(definition)
    for source_path, masked in sorted(masked_by_file.items()):
        for name, targets in sorted(by_name.items()):
            occurrences = list(re.finditer(r"\b" + re.escape(name) + r"\b", masked))
            if not occurrences:
                continue
            for target in targets:
                if target["file"] == source_path:
                    continue
                for occurrence in occurrences:
                    line = masked.count("\n", 0, occurrence.start()) + 1
                    enclosing = [
                        item for item in definitions
                        if item["file"] == source_path
                        and item["line"] <= line <= item["end_line"]
                    ]
                    owner = min(
                        enclosing,
                        key=lambda item: (item["end_line"] - item["line"], -item["line"]),
                        default=None,
                    )
                    cursor = occurrence.end()
                    while cursor < len(masked) and masked[cursor].isspace():
                        cursor += 1
                    is_call_candidate = cursor < len(masked) and masked[cursor] == "("
                    dependencies.append({
                        "source_file": source_path,
                        "source_symbol": owner["name"] if owner else "<file_scope>",
                        "source_symbol_kind": owner["kind"] if owner else "file",
                        "target_file": target["file"],
                        "target_symbol": name,
                        "kind": (
                            "lexical_call_candidate"
                            if is_call_candidate else "lexical_identifier_reference"
                        ),
                        "line": line,
                        "column": occurrence.start() - masked.rfind("\n", 0, occurrence.start()),
                    })

    unique = {
        (
            item["source_file"], item["source_symbol"], item["target_file"],
            item["target_symbol"], item["line"], item["column"], item["kind"],
        ): item
        for item in dependencies
    }
    return {
        "language": language,
        "status": "analyzed",
        "definitions": sorted(definitions, key=lambda item: (item["file"], item["line"], item["name"])),
        "dependencies": sorted(unique.values(), key=lambda item: (
            item["source_file"], item["line"], item["target_file"], item["target_symbol"]
        )),
        "unresolved": unresolved,
        "analysis_method": (
            "字句ベースの宣言候補抽出と識別子参照照合。コンパイラASTではなく、"
            "オーバーロード解決・名前空間解決・マクロ・リフレクション等は保証しません。"
        ),
    }
