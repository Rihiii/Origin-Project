"""READ.ed監査ツールの単体テスト。"""
from pathlib import Path
import tempfile
import unittest

from tools.audit_read_ed import audit, expected_sidecar


class ReadEdAuditTests(unittest.TestCase):
    def test_expected_sidecar_preserves_original_path(self):
        self.assertEqual(
            expected_sidecar("src/origin/attention.py").as_posix(),
            "docs/READ.ed/src/origin/attention.py.READ.ed",
        )

    def test_reports_documented_and_missing_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sidecar = root / expected_sidecar("src/origin/example.py")
            sidecar.parent.mkdir(parents=True)
            sidecar.write_text("# 日本語の説明書\n", encoding="utf-8")

            report = audit(
                root,
                ["src/origin/example.py", "tests/test_example.py"],
            )

            self.assertEqual(report["total_files"], 2)
            self.assertEqual(report["documented_files"], 1)
            self.assertEqual(report["missing_files"], 1)
            self.assertEqual(report["coverage_percent"], 50.0)
            self.assertEqual(report["documented"], ["src/origin/example.py"])
            self.assertEqual(report["missing"], ["tests/test_example.py"])

    def test_empty_repository_has_full_coverage(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = audit(Path(temporary), [])
            self.assertEqual(report["coverage_percent"], 100.0)
            self.assertEqual(report["missing_files"], 0)


if __name__ == "__main__":
    unittest.main()
