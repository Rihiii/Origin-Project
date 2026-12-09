"""Tests for Origin Architect multi-file workspace evaluation."""
import io
import shutil
import sys
import types
import unittest

from src.origin.multi_file_workspace import (
    evaluate_multi_file_tasks,
    evaluate_python_workspace_sandboxed,
    validate_workspace_files,
)


def _run_workspace_test(code, tests):
    namespace = {}
    test_module = types.ModuleType("origin_workspace_tests")
    test_module.__dict__["unittest"] = unittest
    try:
        exec(compile(code, "<workspace-bootstrap>", "exec"), namespace)
        exec(compile(tests, "<workspace-tests>", "exec"), test_module.__dict__)
        suite = unittest.defaultTestLoader.loadTestsFromModule(test_module)
        stream = io.StringIO()
        result = unittest.TextTestRunner(stream=stream).run(suite)
        return {
            "passed": result.wasSuccessful(),
            "status": "passed" if result.wasSuccessful() else "failed",
            "return_code": 0 if result.wasSuccessful() else 1,
            "duration_seconds": 0.01,
            "stdout": stream.getvalue(),
            "stderr": "",
        }
    finally:
        root = namespace.get("candidate_workspace")
        if root is not None:
            sys.path.remove(str(root))
            shutil.rmtree(root, ignore_errors=True)


class MultiFileWorkspaceTests(unittest.TestCase):
    def test_normalizes_workspace_paths_and_package_markers(self):
        files = validate_workspace_files({
            "pkg/math_utils.py": "def add(a, b): return a + b\n",
            "pkg/__init__.py": "",
        })
        self.assertEqual(list(files), ["pkg/__init__.py", "pkg/math_utils.py"])

    def test_rejects_path_traversal(self):
        for path in ("../escape.py", "/absolute.py", "pkg/../../escape.py", "pkg\\\\escape.py"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate_workspace_files({path: "pass\n"})

    def test_rejects_non_python_and_reserved_paths(self):
        with self.assertRaises(ValueError):
            validate_workspace_files({"README.md": "text"})
        with self.assertRaises(ValueError):
            validate_workspace_files({"__origin_tests__/test_hidden.py": "pass"})

    def test_rejects_empty_and_oversized_workspace(self):
        with self.assertRaises(ValueError):
            validate_workspace_files({})
        with self.assertRaises(ValueError):
            validate_workspace_files({f"{i}.py": "pass" for i in range(65)})

    def test_multi_file_project_imports_across_modules(self):
        result = evaluate_python_workspace_sandboxed(
            {
                "app/__init__.py": "",
                "app/math_utils.py": "def add(a, b):\n    return a + b\n",
                "app/service.py": "from app.math_utils import add\ndef total(values):\n    return add(sum(values), 1)\n",
            },
            "import unittest\nfrom app.service import total\n"
            "class WorkspaceTests(unittest.TestCase):\n"
            "    def test_total(self): self.assertEqual(total([1, 2]), 4)\n",
            evaluator=lambda code, tests, **kwargs: _run_workspace_test(code, tests),
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["workspace"]["files"], 3)

    def test_task_evaluation_reports_missing_solution(self):
        task = {
            "id": "multi-app", "prompt": "Build a tiny package.",
            "tests": "import unittest\nclass T(unittest.TestCase): pass\n",
            "category": "multi_file", "difficulty": "medium",
            "task_type": "implementation",
        }
        report = evaluate_multi_file_tasks(
            [task], {}, evaluator=lambda *args, **kwargs: self.fail("must not run")
        )
        self.assertEqual(report["summary"]["failed"], 1)
        self.assertEqual(report["results"][0]["status"], "missing_solution")

    def test_task_evaluation_invokes_workspace_runner(self):
        task = {
            "id": "multi-app", "prompt": "Build a tiny package.",
            "tests": "class T: pass", "category": "multi_file",
            "difficulty": "medium", "task_type": "implementation",
        }
        seen = {}
        def evaluator(files, tests, **kwargs):
            seen["files"] = files
            return {"passed": True, "status": "passed", "return_code": 0,
                    "duration_seconds": 0.01, "stdout": "", "stderr": ""}
        report = evaluate_multi_file_tasks(
            [task], {"multi-app": {"app.py": "VALUE = 3\n"}}, evaluator=evaluator
        )
        self.assertTrue(report["summary"]["complete"])
        self.assertIn("app.py", seen["files"])


if __name__ == "__main__":
    unittest.main()
