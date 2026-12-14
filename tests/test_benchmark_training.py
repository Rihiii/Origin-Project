"""Regression tests for the fixed-seed CPU benchmark."""
from __future__ import annotations

import math
import unittest

from examples.benchmark_training import run_benchmark


class TrainingBenchmarkTests(unittest.TestCase):
    def test_fixed_seed_metrics_are_reproducible(self) -> None:
        first = run_benchmark(batch_sizes=(2,), epochs=1, seed=73)
        second = run_benchmark(batch_sizes=(2,), epochs=1, seed=73)
        self.assertEqual(first["benchmark"], "origin-cpu-minibatch-training")
        self.assertEqual(first["runtime"]["backend"], "python-cpu")
        first_metrics = first["results"][0]
        second_metrics = second["results"][0]
        for key in (
            "batch_size",
            "epochs",
            "seed",
            "sample_count",
            "initial_loss",
            "training_loss_last_epoch",
            "final_loss",
            "loss_delta",
        ):
            self.assertEqual(first_metrics[key], second_metrics[key])
        for key in ("initial_loss", "training_loss_last_epoch", "final_loss", "loss_delta"):
            self.assertTrue(math.isfinite(first_metrics[key]), key)
        self.assertGreater(first_metrics["sample_count"], 0)
        self.assertGreater(first_metrics["elapsed_seconds"], 0.0)
        self.assertGreater(first_metrics["samples_per_second"], 0.0)

    def test_benchmark_rejects_invalid_run_configuration(self) -> None:
        for kwargs in (
            {"batch_sizes": ()},
            {"batch_sizes": (0,)},
            {"batch_sizes": (1.5,)},
            {"batch_sizes": (True,)},
            {"epochs": 0},
            {"epochs": True},
            {"seed": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_benchmark(**kwargs)


if __name__ == "__main__":
    unittest.main()
