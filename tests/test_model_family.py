"""Tests for the ORIGIN specialist model catalog."""
import unittest

from src.origin.model_family import (
    MODEL_PROFILES,
    ModelProfile,
    get_model_profile,
    list_model_profiles,
    validate_model_profiles,
)


class ModelFamilyTests(unittest.TestCase):
    def test_architect_is_first_specialist(self):
        profile = get_model_profile("origin-architect")
        self.assertEqual(profile.display_name, "Origin Architect")
        self.assertEqual(profile.status, "first_specialist")
        self.assertIn("multi_file_projects", profile.strengths)
        self.assertIn("unit-test pass rate", profile.evaluation_focus)

    def test_oracle_is_second_specialist(self):
        profile = get_model_profile("origin-oracle")
        self.assertEqual(profile.display_name, "Origin Oracle")
        self.assertEqual(profile.status, "second_specialist")
        self.assertIn("long_form_writing", profile.strengths)
        self.assertIn("deep_analysis", profile.strengths)
        self.assertIn("natural_multi_turn_conversation", profile.strengths)

    def test_proposed_models_are_not_marked_available(self):
        profiles = list_model_profiles()
        self.assertEqual(len(profiles), 7)
        self.assertTrue(all(item["status"] != "available" for item in profiles))
        self.assertEqual(profiles[0]["id"], "origin-architect")
        self.assertEqual(profiles[1]["id"], "origin-oracle")

    def test_unknown_profile_is_rejected(self):
        with self.assertRaises(KeyError):
            get_model_profile("origin-does-not-exist")

    def test_duplicate_ids_are_rejected(self):
        profile = MODEL_PROFILES[0]
        with self.assertRaises(ValueError):
            validate_model_profiles([profile, profile])

    def test_invalid_status_is_rejected(self):
        profile = ModelProfile(
            model_id="origin-invalid",
            display_name="Invalid",
            specialization="Testing",
            strengths=("testing",),
            training_focus=("testing",),
            evaluation_focus=("testing",),
            status="deployed_without_training",
        )
        with self.assertRaises(ValueError):
            validate_model_profiles([profile])


if __name__ == "__main__":
    unittest.main()
