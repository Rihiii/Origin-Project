"""Tests for Architect's static project graph and change-impact analysis."""
import unittest

from src.origin.architect_project_analysis import (
    _identifier_tokens,
    analyze_architect_change_impact,
    analyze_architect_project,
    analyze_architect_symbol_impact,
    analyze_architect_symbols,
    select_architect_regression_tests,
)


class ArchitectProjectAnalysisTests(unittest.TestCase):
    def test_identifier_tokenizer_handles_snake_kebab_dot_camel_and_digits(self):
        self.assertEqual(
            _identifier_tokens("HTTPClient.retry-limit_v2"),
            {"http", "client", "retry", "limit", "v", "2"},
        )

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

    def test_python_ast_symbol_inventory_tracks_alias_import_and_changed_function(self):
        before = {
            "app/__init__.py": "",
            "app/core.py": (
                "def calculate(value):\n"
                "    return value + 1\n"
                "class Calculator:\n"
                "    pass\n"
            ),
            "app/service.py": (
                "from .core import calculate as calc\n"
                "def execute(value):\n"
                "    return calc(value)\n"
            ),
        }
        report = analyze_architect_project("python", before)
        symbol = report["symbol_analysis"]
        self.assertEqual(symbol["language"], "python")
        self.assertIn(
            {"file": "app/core.py", "name": "calculate", "kind": "function"},
            [
                {key: item[key] for key in ("file", "name", "kind")}
                for item in symbol["definitions"]
            ],
        )
        self.assertTrue(any(
            item["target_file"] == "app/core.py"
            and item["target_symbol"] == "calculate"
            and item["source_symbol"] == "execute"
            for item in symbol["dependencies"]
        ))

        after = dict(before)
        after["app/core.py"] = (
            "def calculate(value):\n"
            "    return value * 2\n"
            "class Calculator:\n"
            "    pass\n"
        )
        impact = analyze_architect_symbol_impact("python", before, after)
        self.assertEqual(impact["status"], "analyzed")
        self.assertTrue(any(
            item["file"] == "app/core.py" and item["name"] == "calculate"
            and item["change"] == "modified"
            for item in impact["changed_symbols"]
        ))
        self.assertIn("app/service.py", impact["affected_files"])

    def test_python_symbol_impact_traces_transitive_callers_and_cycles_safely(self):
        before = {
            "core.py": "def calculate():\\n    return 1\\n",
            "service.py": (
                "from core import calculate\\n"
                "def execute():\\n    return calculate()\\n"
            ),
            "api.py": (
                "from service import execute\\n"
                "def endpoint():\\n    return execute()\\n"
            ),
        }
        after = dict(before)
        after["core.py"] = "def calculate():\\n    return 2\\n"
        impact = analyze_architect_symbol_impact("python", before, after)
        self.assertEqual(impact["transitive_affected_files"], ["api.py", "service.py"])
        self.assertEqual(
            impact["transitive_affected_symbols"],
            [
                {"file": "api.py", "symbol": "endpoint", "minimum_depth": 2},
                {"file": "service.py", "symbol": "execute", "minimum_depth": 1},
            ],
        )
        self.assertTrue(any(
            [node["symbol"] for node in chain["chain"]]
            == ["calculate", "execute", "endpoint"]
            for chain in impact["impact_chains"]
        ))
        self.assertFalse(impact["impact_analysis_limits"]["truncated"])

        cyclic_before = {
            "a.py": "from b import second\\ndef first():\\n    return second()\\n",
            "b.py": "from a import first\\ndef second():\\n    return first()\\n",
        }
        cyclic_after = dict(cyclic_before)
        cyclic_after["a.py"] = (
            "from b import second\\ndef first():\\n    return second() + 1\\n"
        )
        cyclic = analyze_architect_symbol_impact("python", cyclic_before, cyclic_after)
        self.assertIn("b.py", cyclic["transitive_affected_files"])
        self.assertLessEqual(len(cyclic["impact_chains"]), 4)

    def test_python_import_alias_does_not_leak_between_function_scopes(self):
        report = analyze_architect_symbols("python", {
            "core.py": "def run():\n    return 1\n",
            "client.py": (
                "def first():\n"
                "    import core\n"
                "    return core.run()\n"
                "def second():\n"
                "    return core.run()\n"
            ),
        })
        dependencies = [
            item for item in report["dependencies"]
            if item["source_file"] == "client.py"
        ]
        self.assertTrue(any(item["source_symbol"] == "first" for item in dependencies))
        self.assertFalse(any(item["source_symbol"] == "second" for item in dependencies))

    def test_python_module_import_marks_consumers_when_module_symbol_changes(self):
        before = {
            "pkg/__init__.py": "",
            "pkg/core.py": "def run():\n    return 1\n",
            "client.py": "import pkg.core as core\ndef main(): return core.run()\n",
        }
        after = dict(before)
        after["pkg/core.py"] = "def run():\n    return 2\n"
        impact = analyze_architect_symbol_impact("python", before, after)
        self.assertIn("client.py", impact["affected_files"])

    def test_removed_python_symbol_still_marks_previous_importers(self):
        before = {
            "core.py": "def run():\n    return 1\n",
            "client.py": "from core import run\ndef main(): return run()\n",
        }
        after = {
            "core.py": "def replacement():\n    return 2\n",
            "client.py": "from core import run\ndef main(): return run()\n",
        }
        impact = analyze_architect_symbol_impact("python", before, after)
        self.assertIn("client.py", impact["affected_files"])
        file_impact = analyze_architect_change_impact("python", before, after)
        self.assertIn("client.py", file_impact["requires_regression_tests"])
        self.assertEqual(file_impact["symbol_impact"]["status"], "analyzed")

    def test_symbol_impact_validates_paths_and_analyzes_java_lexically(self):
        with self.assertRaises(ValueError):
            analyze_architect_symbol_impact(
                "python", {"../escape.py": "def f(): pass"},
                {"../escape.py": "def f(): pass"},
            )
        report = analyze_architect_symbol_impact(
            "java", {"A.java": "class A {}"}, {"A.java": "class A { int x; }"}
        )
        self.assertEqual(report["status"], "analyzed")
        self.assertTrue(any(
            item["name"] == "A" and item["change"] == "modified"
            for item in report["changed_symbols"]
        ))
        project = analyze_architect_project("java", {"A.java": "class A {}"})
        self.assertEqual(project["symbol_analysis"]["status"], "analyzed")

    def test_regression_test_prioritization_orders_relevant_tests_but_requires_full_suite(self):
        test_source = (
            "def test_unrelated():\n"
            "    assert 1 + 1 == 2\n"
            "def test_calculate_boundary():\n"
            "    from core import calculate\n"
            "    assert calculate(0) == 0\n"
            "def test_service_integration():\n"
            "    from service import execute\n"
            "    assert execute(3) == 6\n"
        )
        impact = {
            "changed_symbols": [{"file": "core.py", "name": "calculate", "kind": "function"}],
            "affected_symbols": [{"file": "service.py", "symbol": "execute"}],
        }
        report = select_architect_regression_tests(
            "python", test_source, symbol_impact=impact, changed_files=["core.py"]
        )
        self.assertEqual(report["status"], "prioritized")
        self.assertEqual(
            [item["name"] for item in report["priority_tests"]],
            ["test_calculate_boundary", "test_service_integration"],
        )
        self.assertTrue(report["must_run_full_suite"])
        self.assertEqual(len(report["all_tests"]), 3)

    def test_regression_test_prioritization_falls_back_to_full_suite_on_parse_error(self):
        report = select_architect_regression_tests(
            "python", "def test_broken(:\n    pass\n",
            symbol_impact={"changed_symbols": [{"name": "calculate"}]},
        )
        self.assertEqual(report["status"], "parse_error")
        self.assertTrue(report["must_run_full_suite"])
        self.assertEqual(report["priority_tests"], [])

    def test_change_impact_includes_test_prioritization_without_hiding_full_suite(self):
        before = {"core.py": "def calculate():\n    return 1\n"}
        after = {"core.py": "def calculate():\n    return 2\n"}
        test_source = "def test_calculate():\n    assert True\n"
        report = analyze_architect_change_impact(
            "python", before, after, test_source=test_source
        )
        self.assertEqual(report["test_prioritization"]["status"], "prioritized")
        self.assertTrue(report["test_prioritization"]["must_run_full_suite"])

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

    def test_python_symbol_inventory_tracks_imported_function_references(self):
        report = analyze_architect_symbols("python", {
            "core.py": "def calculate(value):\n    return value * 2\n",
            "service.py": "from core import calculate\ndef run():\n    return calculate(3)\n",
        })
        self.assertEqual(report["status"], "analyzed")
        self.assertIn(
            {"file": "core.py", "name": "calculate", "kind": "function",
             "line": 1, "end_line": 2,
             "fingerprint": report["definitions"][0]["fingerprint"]},
            report["definitions"],
        )
        self.assertTrue(any(
            item["source_file"] == "service.py"
            and item["source_symbol"] == "run"
            and item["target_file"] == "core.py"
            and item["target_symbol"] == "calculate"
            for item in report["dependencies"]
        ))

    def test_python_symbol_impact_finds_callers_when_function_body_changes(self):
        before = {
            "core.py": "def calculate(value):\n    return value * 2\n",
            "service.py": "from core import calculate\ndef run():\n    return calculate(3)\n",
        }
        after = dict(before)
        after["core.py"] = "def calculate(value):\n    return value * 3\n"
        impact = analyze_architect_symbol_impact("python", before, after)
        self.assertEqual(impact["status"], "analyzed")
        self.assertEqual(
            impact["changed_symbols"],
            [{"file": "core.py", "name": "calculate", "kind": "function", "change": "modified"}],
        )
        self.assertEqual(impact["affected_files"], ["service.py"])
        self.assertEqual(impact["affected_symbols"][0]["symbol"], "run")

    def test_symbol_analysis_extracts_java_type_declarations(self):
        report = analyze_architect_symbols("java", {"Main.java": "class Main {}"})
        self.assertEqual(report["status"], "analyzed")
        self.assertTrue(any(
            item["name"] == "Main" and item["kind"] == "class"
            for item in report["definitions"]
        ))

    def test_regression_test_prioritization_uses_changed_symbol_names(self):
        test_source = (
            "from core import calculate as calc\n"
            "def test_calculate():\n"
            "    assert calc(2) == 4\n"
            "def test_unrelated_json():\n"
            "    import json\n"
            "    assert json.loads('1') == 1\n"
        )
        report = select_architect_regression_tests(
            "python",
            test_source,
            symbol_impact={
                "changed_symbols": [
                    {"file": "core.py", "name": "calculate", "kind": "function", "change": "modified"}
                ],
                "affected_symbols": [],
            },
            changed_files=["core.py"],
        )
        self.assertEqual(report["status"], "prioritized")
        self.assertEqual([item["name"] for item in report["priority_tests"]], ["test_calculate"])
        self.assertEqual(len(report["all_tests"]), 2)
        self.assertTrue(report["must_run_full_suite"])

    def test_regression_test_prioritization_falls_back_without_name_matches(self):
        report = select_architect_regression_tests(
            "python",
            "def test_unrelated():\n    assert 1 + 1 == 2\n",
            changed_files=["core.py"],
        )
        self.assertEqual(report["status"], "fallback_full_suite")
        self.assertEqual(report["priority_tests"], [])
        self.assertEqual(report["all_tests"][0]["name"], "test_unrelated")
        self.assertTrue(report["must_run_full_suite"])

    def test_regression_test_prioritization_reports_parse_and_language_limits(self):
        malformed = select_architect_regression_tests("python", "def test_broken(:\n")
        self.assertEqual(malformed["status"], "parse_error")
        self.assertTrue(malformed["must_run_full_suite"])
        unsupported = select_architect_regression_tests(
            "cpp", "void test_add() {}", changed_files=["src/math.cpp"]
        )
        self.assertEqual(unsupported["status"], "not_supported")
        self.assertTrue(unsupported["must_run_full_suite"])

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


    def test_regression_test_prioritization_splits_compound_identifiers(self):
        report = select_architect_regression_tests(
            "python",
            "def test_calculate_boundary():\n    assert True\n"
            "def test_HTTPClient_retry_limit():\n    assert True\n"
            "def test_unrelated():\n    assert True\n",
            symbol_impact={
                "changed_symbols": [
                    {"name": "calculate", "kind": "function"},
                    {"name": "HTTPClient", "kind": "class"},
                ]
            },
        )
        self.assertEqual(report["status"], "prioritized")
        self.assertEqual(
            [item["name"] for item in report["priority_tests"]],
            ["test_HTTPClient_retry_limit", "test_calculate_boundary"],
        )
        self.assertTrue(report["must_run_full_suite"])



    def test_java_symbol_analysis_finds_types_methods_and_lexical_references(self):
        report = analyze_architect_symbols("java", {
            "src/app/MathUtil.java": (
                "package app;\n"
                "public class MathUtil {\n"
                "  public int add(int a, int b) { return a + b; }\n"
                "}\n"
            ),
            "src/app/Main.java": (
                "package app;\n"
                "public class Main {\n"
                "  public MathUtil create() { return new MathUtil(); }\n"
                "}\n"
            ),
        })
        self.assertEqual(report["status"], "analyzed")
        self.assertTrue(any(
            item["file"] == "src/app/MathUtil.java" and item["name"] == "MathUtil"
            and item["kind"] == "class" for item in report["definitions"]
        ))
        self.assertTrue(any(
            item["file"] == "src/app/MathUtil.java" and item["name"] == "add"
            for item in report["definitions"]
        ))
        self.assertTrue(any(
            item["source_file"] == "src/app/Main.java"
            and item["target_symbol"] == "MathUtil"
            for item in report["dependencies"]
        ))
        self.assertTrue(any(
            item["source_file"] == "src/app/Main.java"
            and item["source_symbol"] == "create"
            and item["target_symbol"] == "MathUtil"
            and item["kind"] == "lexical_call_candidate"
            for item in report["dependencies"]
        ))

    def test_csharp_symbol_analysis_ignores_comments_and_string_literals(self):
        report = analyze_architect_symbols("csharp", {
            "Core/MathUtil.cs": (
                "namespace App.Core;\n"
                "public class MathUtil {\n"
                "  public int Add(int a, int b) { return a + b; }\n"
                "}\n"
            ),
            "App/Main.cs": (
                "using App.Core;\n"
                "public class Main {\n"
                "  // MathUtil should not be counted from this comment\n"
                "  public MathUtil Build() {\n"
                "    var label = \"MathUtil\";\n"
                "    return new MathUtil();\n"
                "  }\n"
                "}\n"
            ),
        })
        self.assertEqual(report["status"], "analyzed")
        self.assertTrue(any(item["name"] == "Add" for item in report["definitions"]))
        self.assertTrue(any(
            item["source_file"] == "App/Main.cs"
            and item["target_file"] == "Core/MathUtil.cs"
            and item["target_symbol"] == "MathUtil"
            for item in report["dependencies"]
        ))
        self.assertEqual(report["dependencies"][0]["kind"], "lexical_identifier_reference")
        self.assertTrue(any(
            item["source_file"] == "App/Main.cs"
            and item["source_symbol"] == "Build"
            and item["kind"] == "lexical_call_candidate"
            and item["column"] > 0
            for item in report["dependencies"]
        ))

    def test_cpp_symbol_analysis_tracks_structs_functions_and_changed_symbols(self):
        before = {
            "include/math.hpp": "struct MathBox { int value; };\nint add(int a, int b);\n",
            "src/main.cpp": '#include "math.hpp"\nint run() { MathBox box; return add(1, 2); }\n',
        }
        after = dict(before)
        after["include/math.hpp"] = (
            "struct MathBox { int value; };\n"
            "int add(int a, int b) { return a + b + 1; }\n"
        )
        report = analyze_architect_symbols("cpp", after)
        self.assertEqual(report["status"], "analyzed")
        self.assertTrue(any(
            item["name"] == "MathBox" and item["kind"] == "struct"
            for item in report["definitions"]
        ))
        impact = analyze_architect_symbol_impact("cpp", before, after)
        self.assertEqual(impact["status"], "analyzed")
        self.assertTrue(any(
            item["name"] == "add" and item["change"] == "added"
            for item in impact["changed_symbols"]
        ))
        self.assertIn("src/main.cpp", impact["affected_files"])


if __name__ == "__main__":
    unittest.main()
