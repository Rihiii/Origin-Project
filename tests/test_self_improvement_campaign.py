"""Tests for bounded ORIGIN self-improvement campaigns."""
import unittest
from unittest.mock import patch

from src.origin.self_improvement import run_self_improvement_campaign


class FakeModel:
    def evaluate(self, samples):
        return {"loss": 1.0, "accuracy": 0.5, "samples": len(samples)}


def cycle_result(accepted, baseline=1.0, candidate=0.9):
    return {
        "improvement_accepted": accepted,
        "added_training_samples": 2,
        "quality_gate": {
            "accepted": accepted,
            "baseline_validation_loss": baseline,
            "candidate_validation_loss": candidate,
            "improvement": baseline - candidate,
            "checkpoint_saved": False,
        },
    }


class SelfImprovementCampaignTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.train = [([1, 2], 3), ([2, 3], 4)]
        self.validation = [([7, 8], 9)]

    def test_campaign_stops_after_rejected_cycle(self):
        with patch(
            "src.origin.self_improvement.run_self_improvement_cycle",
            side_effect=[cycle_result(True), cycle_result(False, 0.9, 0.95)],
        ) as run_cycle:
            report = run_self_improvement_campaign(
                self.model, self.train, self.validation, max_cycles=5
            )
        self.assertEqual(run_cycle.call_count, 2)
        self.assertEqual(report["cycles_completed"], 2)
        self.assertEqual(report["accepted_cycles"], 1)
        self.assertEqual(report["stop_reason"], "quality_gate_rejected")
        self.assertEqual(report["final_validation"]["samples"], 1)

    def test_campaign_respects_cycle_limit(self):
        with patch(
            "src.origin.self_improvement.run_self_improvement_cycle",
            return_value=cycle_result(True),
        ) as run_cycle:
            report = run_self_improvement_campaign(
                self.model, self.train, self.validation, max_cycles=2
            )
        self.assertEqual(run_cycle.call_count, 2)
        self.assertEqual(report["stop_reason"], "max_cycles_reached")

    def test_campaign_rejects_overlapping_train_and_validation(self):
        with self.assertRaisesRegex(ValueError, "must be disjoint"):
            run_self_improvement_campaign(
                self.model, self.train, [self.train[0]]
            )

    def test_campaign_validates_cycle_limit(self):
        for invalid in (0, 21, True, 1.5):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    run_self_improvement_campaign(
                        self.model, self.train, self.validation,
                        max_cycles=invalid,
                    )


if __name__ == "__main__":
    unittest.main()
