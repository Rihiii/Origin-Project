"""Tests for building the local Architect compiler images."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.origin.polyglot_images import build_polyglot_images
from src.origin.polyglot_runner import LANGUAGE_IMAGES


class PolyglotImageBuildTests(unittest.TestCase):
    def test_builds_each_language_target_with_its_fixed_image_tag(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dockerfile = root / "Dockerfile"
            dockerfile.write_text("FROM python:3.11-bookworm\n", encoding="utf-8")
            with patch("src.origin.polyglot_images.shutil.which", return_value="/usr/bin/docker"):
                with patch(
                    "src.origin.polyglot_images.subprocess.run",
                    return_value=SimpleNamespace(returncode=0, stdout="built", stderr=""),
                ) as run:
                    report = build_polyglot_images(
                        ["python", "Java", "C#", "C++"],
                        dockerfile=dockerfile,
                        context=root,
                    )
        self.assertTrue(report["complete"])
        self.assertEqual(report["built"], ["python", "java", "csharp", "cpp"])
        self.assertEqual(run.call_count, 4)
        for call, language in zip(run.call_args_list, report["built"]):
            command = call.args[0]
            self.assertIn("--target", command)
            self.assertIn(language, command)
            self.assertIn(LANGUAGE_IMAGES[language], command)

    def test_missing_docker_reports_unavailable_without_build_attempts(self):
        with patch("src.origin.polyglot_images.shutil.which", return_value=None):
            report = build_polyglot_images(["java"])
        self.assertFalse(report["complete"])
        self.assertEqual(report["failed"], ["java"])
        self.assertEqual(report["results"][0]["status"], "docker_unavailable")

    def test_build_failure_is_reported_and_does_not_claim_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dockerfile = root / "Dockerfile"
            dockerfile.write_text("FROM python:3.11-bookworm\n", encoding="utf-8")
            with patch("src.origin.polyglot_images.shutil.which", return_value="/usr/bin/docker"):
                with patch(
                    "src.origin.polyglot_images.subprocess.run",
                    return_value=SimpleNamespace(returncode=1, stdout="", stderr="build error"),
                ):
                    report = build_polyglot_images(
                        ["cpp"], dockerfile=dockerfile, context=root
                    )
        self.assertFalse(report["complete"])
        self.assertEqual(report["failed"], ["cpp"])
        self.assertEqual(report["results"][0]["status"], "build_failed")


if __name__ == "__main__":
    unittest.main()
