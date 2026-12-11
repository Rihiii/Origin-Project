"""Tests for Architect's static project graph and change-impact analysis."""
import unittest

from src.origin.architect_project_analysis import (
    analyze_architect_change_impact,
    analyze_architect_project,
)


class ArchitectProjectAnalysisTests(unittest.TestCase):
    def test_python_import_graph_and_transitive_dependents(self):
        before = {
            "app/__init__.py": "",
            "app/core.py": "def value(): return 1\n",
            "app/service.py": "from app.core import value\ndef get(): return value()\n",
            "app/api.py": "from app.service import get\ndef endpoint(): return get()\n",
        }
        report = analyze_architect_project("python", before)
        self.assertEqual(report["dependency_graph"]["app/service.py"], ["app/core.py"])
        self.assertEqual(report["dependency_graph"]["app/api.py"], ["app/service.py"])
        after = dict(before)
        after["app/core.py"] = "def value(): return 2\n"
        impact = analyze_architect_change_impact("python", before, after)
        self.assertEqual(impact["modified_files"], ["app/core.py"])
        self.assertEqual(impact["affected_dependents"], ["app/api.py", "app/service.py"])
        self.assertEqual(
            impact["requires_regression_tests"],
            ["app/api.py", "app/core.py", "app/service.py"],
        )

    def test_detects_python_dependency_cycle(self):
        report = analyze_architect_project("python", {
            "a.py": "import b\n",
            "b.py": "import a\n",
        })
        self.assertEqual(report["dependency_cycles"], [["a.py", "b.py", "a.py"]])

    def test_cpp_local_header_dependencies_are_resolved(self):
        report = analyze_architect_project("cpp", {
            "src/main.cpp": '#include "utils/math.hpp"\nint main(){return add(1,2);}\n',
            "src/utils/math.hpp": "inline int add(int a, int b) { return a+b; }\n",
        })
        self.assertEqual(
            report["dependency_graph"]["src/main.cpp"],
            ["src/utils/math.hpp"],
        )

    def test_java_project_class_imports_are_resolved(self):
        report = analyze_architect_project("java", {
            "src/app/MathUtil.java": "package app; public class MathUtil {}",
            "src/app/Main.java": "package app; import app.MathUtil; public class Main { MathUtil m; }",
        })
        self.assertEqual(report["dependency_graph"]["src/app/Main.java"], ["src/app/MathUtil.java"])

    def test_csharp_namespace_dependencies_are_resolved(self):
        report = analyze_architect_project("csharp", {
            "Core/MathUtil.cs": "namespace App.Core; public class MathUtil {}",
            "App/Main.cs": "using App.Core; namespace App { public class Main { MathUtil m = new MathUtil(); } }",
        })
        self.assertEqual(report["dependency_graph"]["App/Main.cs"], ["Core/MathUtil.cs"])

    def test_unresolved_external_imports_are_reported_separately(self):
        report = analyze_architect_project("python", {
            "app.py": "import requests\n",
        })
        self.assertEqual(report["dependency_graph"]["app.py"], [])
        self.assertEqual(report["unresolved_external_references"]["app.py"], ["requests"])

    def test_reserved_test_harness_is_ignored(self):
        report = analyze_architect_project("cpp", {
            "main.cpp": '#include "math.hpp"\n',
            "math.hpp": "int add(int a, int b);",
            "__origin_tests__/origin_tests.cpp": "secret test source",
        })
        self.assertNotIn("__origin_tests__/origin_tests.cpp", report["files"])

    def test_removed_module_marks_previous_importers_for_regression(self):
        before = {
            "core.py": "VALUE = 1\n",
            "service.py": "import core\ndef read(): return core.VALUE\n",
        }
        after = {
            "service.py": "import core\ndef read(): return core.VALUE\n",
        }
        impact = analyze_architect_change_impact("python", before, after)
        self.assertEqual(impact["removed_files"], ["core.py"])
        self.assertEqual(impact["affected_dependents"], ["service.py"])
        self.assertEqual(impact["requires_regression_tests"], ["core.py", "service.py"])

    def test_unsafe_and_ambiguous_paths_are_rejected(self):
        for path in ("../escape.py", "pkg//core.py", "pkg/./core.py", "/abs.py"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                analyze_architect_project("python", {path: "pass"})

    def test_deleted_files_are_reported_without_fabricating_dependents(self):
        before = {"old.py": "VALUE = 1\n"}
        after = {"new.py": "VALUE = 2\n"}
        impact = analyze_architect_change_impact("python", before, after)
        self.assertEqual(impact["added_files"], ["new.py"])
        self.assertEqual(impact["removed_files"], ["old.py"])
        self.assertEqual(impact["affected_dependents"], [])


if __name__ == "__main__":
    unittest.main()
