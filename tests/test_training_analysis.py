"""Tests for training history analysis and reporting."""
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET
from pathlib import Path

from src.origin.training_analysis import (
    analyze_overfitting,
    compare_experiments,
    export_history_csv,
    export_training_graphs,
    load_experiment,
    save_experiment,
)


class TrainingAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.history = [
            {"epoch": 1, "train_loss": 2.0, "validation_loss": 2.2,
             "validation_accuracy": 0.2, "learning_rate": 0.01},
            {"epoch": 2, "train_loss": 1.5, "validation_loss": 1.6,
             "validation_accuracy": 0.4, "learning_rate": 0.01},
            {"epoch": 3, "train_loss": 1.1, "validation_loss": 1.8,
             "validation_accuracy": 0.3, "learning_rate": 0.005},
        ]

    def test_detects_overfitting_when_validation_rises_and_train_falls(self) -> None:
        result = analyze_overfitting(self.history)
        self.assertTrue(result["detected"])
        self.assertEqual(result["best_epoch"], 2)
        self.assertEqual(result["reason"], "train_loss_fell_while_validation_loss_rose")

    def test_does_not_claim_overfitting_without_validation_data(self) -> None:
        history = [
            {"epoch": 1, "train_loss": 2.0, "validation_loss": None, "learning_rate": 0.01}
        ]
        result = analyze_overfitting(history)
        self.assertFalse(result["detected"])
        self.assertEqual(result["reason"], "validation_loss_unavailable")

    def test_exports_valid_svg_charts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = export_training_graphs(self.history, directory)
            self.assertTrue(Path(paths["loss"]).exists())
            self.assertTrue(Path(paths["learning_rate"]).exists())
            ET.parse(paths["loss"])
            ET.parse(paths["learning_rate"])

    def test_saves_loads_and_compares_experiments(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "run_a.json"
            second = Path(directory) / "run_b.json"
            save_experiment(self.history, first, {"name": "baseline"})
            better = [
                {"epoch": 1, "train_loss": 1.8, "validation_loss": 1.7, "learning_rate": 0.01},
                {"epoch": 2, "train_loss": 1.2, "validation_loss": 1.3, "learning_rate": 0.005},
            ]
            save_experiment(better, second, {"name": "improved"})
            loaded = load_experiment(first)
            comparison = compare_experiments([first, second])
        self.assertEqual(loaded["metadata"]["name"], "baseline")
        self.assertEqual(comparison[0]["name"], "improved")
        self.assertLess(
            comparison[0]["best_validation_loss"],
            comparison[1]["best_validation_loss"],
        )
        self.assertTrue(comparison[1]["overfitting"])

    def test_exports_csv_for_spreadsheet_tools(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.csv"
            export_history_csv(self.history, path)
            content = path.read_text(encoding="utf-8-sig")
        self.assertIn("train_loss", content)
        self.assertIn("validation_loss", content)
        self.assertIn("learning_rate", content)

    def test_history_rejects_boolean_and_non_increasing_epochs(self) -> None:
        with self.assertRaises(ValueError):
            analyze_overfitting([{"epoch": True, "train_loss": 1.0}])
        with self.assertRaises(ValueError):
            analyze_overfitting([
                {"epoch": 2, "train_loss": 1.0},
                {"epoch": 2, "train_loss": 0.8},
            ])
        with self.assertRaises(ValueError):
            analyze_overfitting([
                {"epoch": 3, "train_loss": 1.0},
                {"epoch": 1, "train_loss": 0.8},
            ])

    def test_overfitting_threshold_must_be_finite(self) -> None:
        with self.assertRaises(ValueError):
            analyze_overfitting(self.history, min_validation_increase=float("nan"))
        with self.assertRaises(ValueError):
            analyze_overfitting(self.history, min_validation_increase=float("inf"))

    def test_save_rejects_non_finite_metadata_without_overwriting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.json"
            path.write_text("keep previous contents", encoding="utf-8")
            with self.assertRaises(ValueError):
                save_experiment(self.history, path, {"invalid": float("nan")})
            self.assertEqual(path.read_text(encoding="utf-8"), "keep previous contents")

    def test_atomic_save_failure_preserves_existing_experiment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.json"
            path.write_text("previous", encoding="utf-8")
            with mock.patch("src.origin.training_analysis.os.replace", side_effect=OSError("replace failed")):
                with self.assertRaises(OSError):
                    save_experiment(self.history, path)
            self.assertEqual(path.read_text(encoding="utf-8"), "previous")
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_load_rejects_non_finite_metadata_and_inconsistent_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            payload = {
                "format": "origin-training-experiment",
                "version": 1,
                "metadata": {"invalid": float("inf")},
                "summary": {"epochs": 1},
                "history": [{"epoch": 1, "train_loss": 1.0}],
            }
            import json
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_experiment(path)

    def test_rejects_invalid_history(self) -> None:
        with self.assertRaises(ValueError):
            analyze_overfitting([])
        with self.assertRaises(ValueError):
            export_training_graphs([{"epoch": 1, "train_loss": float("nan")}])
        with self.assertRaises(ValueError):
            analyze_overfitting(self.history, min_validation_increase=-1)


if __name__ == "__main__":
    unittest.main()
