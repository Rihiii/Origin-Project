"""READ.ed sidecar documentation coverage auditor for ORIGIN.

The auditor checks tracked project files and expects a Japanese sidecar at
docs/READ.ed/<original-path>.READ.ed. It reports missing documentation without
modifying source files. Use --strict in CI once the repository has full coverage.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Iterable

SIDECAR_ROOT = Path("docs") / "READ.ed"
IGNORED_PREFIXES = (".git/",)


def _tracked_files(root: Path) -> list[str]:
    """Return Git-tracked files; fall back to a safe filesystem walk."""
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=root,
            check=True,
            capture_output=True,
        )
        paths = [item.decode("utf-8") for item in result.stdout.split(b"\0") if item]
    except (FileNotFoundError, subprocess.CalledProcessError):
        paths = [
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file() and ".git" not in path.parts
        ]
    return sorted(
        path for path in paths
        if not path.startswith(IGNORED_PREFIXES)
        and not path.startswith(SIDECAR_ROOT.as_posix() + "/")
    )


def expected_sidecar(source_path: str) -> Path:
    """Map a repository-relative source path to its Japanese READ.ed sidecar."""
    return SIDECAR_ROOT / (source_path + ".READ.ed")


def audit(root: Path, paths: Iterable[str] | None = None) -> dict:
    """Return a stable coverage report for the selected repository files."""
    root = root.resolve()
    selected = sorted(paths if paths is not None else _tracked_files(root))
    documented: list[str] = []
    missing: list[str] = []
    for source in selected:
        sidecar = root / expected_sidecar(source)
        (documented if sidecar.is_file() else missing).append(source)
    total = len(selected)
    return {
        "total_files": total,
        "documented_files": len(documented),
        "missing_files": len(missing),
        "coverage_percent": round((len(documented) / total * 100), 2) if total else 100.0,
        "documented": documented,
        "missing": missing,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ORIGINのREAD.ed整備状況を監査します")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="リポジトリのルート")
    parser.add_argument("--json", action="store_true", help="JSON形式で出力")
    parser.add_argument("--strict", action="store_true", help="不足があれば終了コード1")
    args = parser.parse_args()
    report = audit(args.root)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("ORIGIN READ.ed 監査")
        print(f"対象ファイル: {report['total_files']}")
        print(f"説明書あり: {report['documented_files']}")
        print(f"説明書なし: {report['missing_files']}")
        print(f"整備率: {report['coverage_percent']:.2f}%")
        for path in report["missing"]:
            print(f"未整備: {path}")
    return 1 if args.strict and report["missing_files"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
