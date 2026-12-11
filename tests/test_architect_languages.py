import unittest

from src.origin.architect_languages import (
    LANGUAGE_PROFILES,
    format_architect_language_guidance,
    get_architect_language_profile,
)
from src.origin.architect_plan_validation import validate_architect_reasoning_plan


class ArchitectLanguageProfileTests(unittest.TestCase):
    def test_all_supported_languages_have_build_and_quality_guidance(self):
        self.assertEqual(set(LANGUAGE_PROFILES), {"python", "java", "csharp", "cpp"})
        self.assertEqual(set(LANGUAGE_PROFILES["python"]["extensions"]), {".py"})
        self.assertEqual(set(LANGUAGE_PROFILES["java"]["extensions"]), {".java"})
        self.assertEqual(set(LANGUAGE_PROFILES["csharp"]["extensions"]), {".cs"})
        self.assertEqual(set(LANGUAGE_PROFILES["cpp"]["extensions"]), {".h", ".hpp", ".c", ".cc", ".cpp"})
        for language in LANGUAGE_PROFILES:
            with self.subTest(language=language):
                profile = get_architect_language_profile(language)
                self.assertTrue(profile["extensions"])
                self.assertTrue(profile["project_guidance"])
                self.assertTrue(profile["build_contract"])
                self.assertTrue(profile["edge_cases"])
                prompt = format_architect_language_guidance(language)
                self.assertIn(profile["display_name"], prompt)
                self.assertIn("Build and test contract", prompt)

    def test_profile_is_defensive_copy(self):
        profile = get_architect_language_profile("python")
        profile["extensions"].append(".evil")
        self.assertNotIn(".evil", get_architect_language_profile("python")["extensions"])

    def test_unknown_language_is_rejected(self):
        with self.assertRaises(ValueError):
            get_architect_language_profile("rust")


class ArchitectPlanValidationTests(unittest.TestCase):
    def valid_plan(self):
        return {
            "objective": "Implement a safe calculator.",
            "constraints": ["Use standard library."],
            "unknowns": [],
            "acceptance_criteria": ["Correct results for valid inputs."],
            "steps": ["Inspect requirements.", "Implement.", "Verify."],
        }

    def test_valid_plan_is_normalized(self):
        plan = validate_architect_reasoning_plan(self.valid_plan())
        self.assertEqual(plan["objective"], "Implement a safe calculator.")
        self.assertEqual(len(plan["steps"]), 3)

    def test_missing_required_fields_are_rejected(self):
        plan = self.valid_plan()
        plan["steps"] = []
        with self.assertRaisesRegex(ValueError, "steps"):
            validate_architect_reasoning_plan(plan)

    def test_unbounded_or_invalid_items_are_rejected(self):
        plan = self.valid_plan()
        plan["unknowns"] = [" "]
        with self.assertRaisesRegex(ValueError, "unknowns"):
            validate_architect_reasoning_plan(plan)
        plan = self.valid_plan()
        plan["objective"] = "x" * 2001
        with self.assertRaisesRegex(ValueError, "objective"):
            validate_architect_reasoning_plan(plan)


if __name__ == "__main__":
    unittest.main()
