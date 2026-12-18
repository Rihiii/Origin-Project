from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from examples.package_origin_kaggle_artifacts import create_package


class KaggleArtifactPackageTests(unittest.TestCase):
    def test_creates_verified_zip_with_manifest_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "work" / "artifacts"
            artifacts.mkdir(parents=True)
            checkpoint = artifacts / "origin-test.pt"
            checkpoint.write_bytes(b"checkpoint-bytes")
            (artifacts / "report.json").write_text('{"accepted": true}', encoding="utf-8")
            output = root / "work" / "ORIGIN_OUTPUT"
            archive = root / "work" / "ORIGIN_OUTPUT.zip"

            result = create_package(
                root / "work", output, archive, [artifacts], checkpoint
            )

            self.assertTrue(result["zip_verified"])
            self.assertTrue((output / "artifacts" / "origin-test.pt").is_file())
            manifest = json.loads((output / "origin-artifact-manifest.json").read_text())
            self.assertEqual(manifest["primary_checkpoint"], "artifacts/origin-test.pt")
            with zipfile.ZipFile(archive) as zf:
                self.assertIsNone(zf.testzip())
                self.assertIn("artifacts/origin-test.pt", zf.namelist())

    def test_fails_when_primary_checkpoint_is_not_included(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            work.mkdir()
            hidden = work / "hidden.pt"
            hidden.write_bytes(b"not included")
            included = work / "some-report.json"
            included.write_text("{}", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                create_package(
                    work, work / "OUT", work / "OUT.zip", [included], hidden
                )


if __name__ == "__main__":
    unittest.main()
