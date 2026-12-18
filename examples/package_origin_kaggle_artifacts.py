"""Create a portable, checksummed ORIGIN Kaggle artifact bundle.

All include paths must live under /kaggle/working (or the supplied working dir).
The bundle contains the primary checkpoint, requested files/directories, and a
manifest with SHA-256 hashes. The ZIP is verified before it is exposed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path is outside working directory: {path}") from exc


def create_package(
    working_dir: str | Path,
    output_dir: str | Path,
    zip_path: str | Path,
    include_paths: list[str | Path],
    primary_checkpoint: str | Path,
) -> dict:
    working = Path(working_dir).resolve()
    output = Path(output_dir).resolve()
    archive = Path(zip_path).resolve()
    if not working.is_dir():
        raise FileNotFoundError(working)
    output_rel = _relative(output, working)
    archive_rel = _relative(archive, working)
    if output_rel == archive_rel or output_rel in archive_rel.parents:
        raise ValueError("ZIP archive must be outside the output directory")

    primary = Path(primary_checkpoint).resolve()
    primary_rel = _relative(primary, working)
    stage = working / ".origin-artifact-staging"
    archive_tmp = archive.with_name(archive.name + ".tmp")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    if archive_tmp.exists():
        archive_tmp.unlink()

    copied: set[str] = set()
    try:
        for raw in include_paths:
            source = Path(raw).resolve()
            relative = _relative(source, working)
            if not source.exists():
                raise FileNotFoundError(source)
            destination = stage / relative
            if source.is_dir():
                shutil.copytree(source, destination, dirs_exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)

        primary_in_stage = stage / primary_rel
        if not primary_in_stage.is_file() or primary_in_stage.stat().st_size == 0:
            raise FileNotFoundError(
                f"Primary checkpoint was not included or is empty: {primary_in_stage}"
            )

        records = []
        for item in sorted(stage.rglob("*")):
            if item.is_file():
                rel = item.relative_to(stage).as_posix()
                if rel == "origin-artifact-manifest.json":
                    continue
                records.append({
                    "path": rel,
                    "bytes": item.stat().st_size,
                    "sha256": sha256(item),
                })
        manifest = {
            "format": "origin-kaggle-artifact-bundle",
            "version": 1,
            "primary_checkpoint": primary_rel.as_posix(),
            "files": records,
        }
        (stage / "origin-artifact-manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        archive.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(stage.rglob("*")):
                if item.is_file():
                    zf.write(item, item.relative_to(stage).as_posix())

        with zipfile.ZipFile(archive_tmp, "r") as zf:
            corrupt = zf.testzip()
            if corrupt is not None:
                raise RuntimeError(f"ZIP verification failed at {corrupt}")
            names = set(zf.namelist())
            if primary_rel.as_posix() not in names:
                raise RuntimeError("Primary checkpoint missing from verified ZIP")

        if output.exists():
            shutil.rmtree(output)
        shutil.move(str(stage), str(output))
        archive_tmp.replace(archive)

        return {
            "output_dir": str(output),
            "zip_path": str(archive),
            "primary_checkpoint": primary_rel.as_posix(),
            "file_count": len(records),
            "zip_bytes": archive.stat().st_size,
            "zip_verified": True,
        }
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        if archive_tmp.exists():
            archive_tmp.unlink()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--working-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--zip-path", required=True)
    parser.add_argument("--primary-checkpoint", required=True)
    parser.add_argument("--include", action="append", required=True)
    args = parser.parse_args()
    result = create_package(
        args.working_dir, args.output_dir, args.zip_path,
        args.include, args.primary_checkpoint,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
