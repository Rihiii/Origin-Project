"""Tests for ORIGIN hardware diagnostics and resource estimates."""
import unittest

from src.origin.hardware import estimate_model_resources, inspect_hardware


class HardwareDiagnosticsTests(unittest.TestCase):
    def test_hardware_report_is_json_compatible_and_marks_backend_limit(self):
        report = inspect_hardware()
        self.assertEqual(report["format"], "origin-hardware-report")
        self.assertIn("logical_cpu_count", report["system"])
        self.assertIn("physical_memory_bytes", report["system"])
        self.assertFalse(report["origin_backend"]["gpu_training_supported"])
        self.assertEqual(report["origin_backend"]["implementation"], "pure_python")

    def test_parameter_estimate_matches_architecture_formula(self):
        result = estimate_model_resources(
            vocabulary_size=300, context_size=64, model_dimension=16,
            num_heads=4, num_layers=2, feed_forward_dimension=32,
        )
        expected = (2 * 300 * 16 + 300) + 2 * (4 * 16 * 16 + 2 * 16 * 32 + 32 + 5 * 16)
        self.assertEqual(result["parameter_count"], expected)
        self.assertEqual(result["fp32_weight_payload_bytes"], expected * 4)
        self.assertEqual(result["adam_weight_and_moment_payload_bytes"], expected * 12)

    def test_default_feed_forward_width_is_four_times_dimension(self):
        result = estimate_model_resources(
            vocabulary_size=257, context_size=32, model_dimension=8,
            num_heads=2, num_layers=1,
        )
        self.assertEqual(result["feed_forward_dimension"], 32)

    def test_rejects_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            estimate_model_resources(
                vocabulary_size=256, context_size=32, model_dimension=8,
                num_heads=2, num_layers=1,
            )
        with self.assertRaises(ValueError):
            estimate_model_resources(
                vocabulary_size=300, context_size=32, model_dimension=8,
                num_heads=3, num_layers=1,
            )
        with self.assertRaises(ValueError):
            estimate_model_resources(
                vocabulary_size=300, context_size=32, model_dimension=8,
                num_heads=2, num_layers=1, batch_size=0,
            )


if __name__ == "__main__":
    unittest.main()
