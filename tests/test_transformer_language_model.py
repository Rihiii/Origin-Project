"""TransformerLanguageModelの統合テスト。"""
import unittest

from src.origin.tokenizer import CharacterTokenizer
from src.origin.transformer_language_model import TransformerLanguageModel, encode_contexts


class TransformerLanguageModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = "ABABACABABACABABAC"
        self.tokenizer = CharacterTokenizer([self.text])
        self.samples = encode_contexts(self.tokenizer, self.text, 3)

    def test_predict_probability_shape_and_sum(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4, num_heads=2
        )
        probabilities = model.predict_proba(self.samples[0][0])
        self.assertEqual(len(probabilities), self.tokenizer.vocabulary_size)
        self.assertAlmostEqual(sum(probabilities), 1.0)

    def test_evaluate_reports_loss_accuracy_and_sample_count(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4, num_heads=2
        )
        before = [row[:] for row in model.output_weights]
        result = model.evaluate(self.samples)
        self.assertEqual(result["samples"], len(self.samples))
        self.assertGreaterEqual(result["accuracy"], 0.0)
        self.assertLessEqual(result["accuracy"], 1.0)
        self.assertGreater(result["loss"], 0.0)
        self.assertEqual(model.output_weights, before)

    def test_evaluate_rejects_empty_samples(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4, num_heads=2
        )
        with self.assertRaises(ValueError):
            model.evaluate([])

    def test_training_updates_output_head_and_reduces_loss(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=0.08, seed=7
        )
        before = [row[:] for row in model.output_weights]
        initial_loss = model.evaluate_loss(self.samples)
        model.train(self.samples, epochs=80)
        final_loss = model.evaluate_loss(self.samples)
        self.assertNotEqual(model.output_weights, before)
        self.assertLess(final_loss, initial_loss)


    def test_end_to_end_training_updates_embedding_attention_and_ffn(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=0.01, seed=13
        )
        embedding_before = [row[:] for row in model.embeddings]
        query_before = [[row[:] for row in head] for head in model.block.attention.query_weights]
        ffn_before = [row[:] for row in model.block.feed_forward_in]
        gamma_before = list(model.block.ffn_gamma)
        model.train(self.samples, epochs=2)
        self.assertNotEqual(model.embeddings, embedding_before)
        self.assertNotEqual(model.block.attention.query_weights, query_before)
        self.assertNotEqual(model.block.feed_forward_in, ffn_before)
        self.assertNotEqual(model.block.ffn_gamma, gamma_before)


    def test_end_to_end_training_reduces_loss(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=0.005, seed=21
        )
        initial_loss = model.evaluate_loss(self.samples)
        model.train(self.samples, epochs=100)
        self.assertLess(model.evaluate_loss(self.samples), initial_loss)


    def test_checkpoint_restores_predictions_parameters_and_vocabulary(self) -> None:
        import tempfile
        from pathlib import Path

        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=0.01, seed=31
        )
        model.train(self.samples, epochs=3)
        expected = model.predict_proba(self.samples[0][0])
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "origin.json"
            model.save_checkpoint(checkpoint, self.tokenizer)
            restored, restored_tokenizer = TransformerLanguageModel.load_checkpoint(checkpoint)
        self.assertEqual(restored_tokenizer.vocabulary, self.tokenizer.vocabulary)
        actual = restored.predict_proba(self.samples[0][0])
        for left, right in zip(expected, actual):
            self.assertAlmostEqual(left, right, places=12)

    def test_repetition_penalty_can_suppress_recently_generated_token(self):
        tokenizer = CharacterTokenizer(["AB"])
        model = TransformerLanguageModel(
            tokenizer.vocabulary_size, context_size=2, model_dimension=4,
            num_heads=2, seed=151,
        )
        token_a = tokenizer.encode("A")[0]
        token_b = tokenizer.encode("B")[0]
        probabilities = [0.0] * tokenizer.vocabulary_size
        probabilities[token_a] = 0.45
        probabilities[token_b] = 0.55
        model.predict_proba = lambda context: probabilities
        without_penalty = model.generate(
            [token_a, token_b], length=2, temperature=0, seed=1,
        )
        with_penalty = model.generate(
            [token_a, token_b], length=2, temperature=0, seed=1,
            repetition_penalty=2.0, repetition_window=1,
        )
        self.assertEqual(without_penalty, [token_b, token_b])
        self.assertEqual(with_penalty, [token_b, token_a])

    def test_utf8_constrained_generation_filters_invalid_bytes_and_preserves_japanese(self):
        model = TransformerLanguageModel(
            vocabulary_size=6, context_size=2, model_dimension=4,
            num_heads=2, seed=163,
        )
        # Prefer a continuation byte first, and EOS while the Japanese character
        # is incomplete. The decoder must choose E3 -> 81 -> 82 instead.
        probabilities = [0.0, 0.8, 0.9, 0.7, 0.6, 0.75]
        model.predict_proba = lambda context: probabilities
        pieces = (None, b"\xe3", b"\x81", b"\x82", b"A", None)
        generated = model.generate(
            [1, 1], length=3, temperature=0, eos_token_id=5,
            utf8_token_bytes=pieces,
        )
        self.assertEqual(generated, [1, 2, 2])
        self.assertEqual(b"".join(pieces[token] for token in generated).decode("utf-8"), "ぁ")

    def test_utf8_generation_rejects_invalid_prefix_and_requires_complete_final_token(self):
        model = TransformerLanguageModel(
            vocabulary_size=3, context_size=2, model_dimension=4,
            num_heads=2, seed=167,
        )
        model.predict_proba = lambda context: [0.0, 0.9, 0.8]
        pieces = (None, b"\x81", b"A")
        with self.assertRaises(ValueError):
            model.generate([1, 1], length=1, utf8_token_bytes=pieces,
                           utf8_prefix=b"\xff")
        # A continuation byte cannot stand alone as the final output.
        generated = model.generate(
            [1, 1], length=1, temperature=0,
            utf8_token_bytes=pieces, utf8_prefix=b"\xe3",
        )
        self.assertEqual(generated, [])

    def test_utf8_generation_avoids_starting_character_that_cannot_finish_in_budget(self):
        model = TransformerLanguageModel(
            vocabulary_size=3, context_size=2, model_dimension=4,
            num_heads=2, seed=173,
        )
        model.predict_proba = lambda context: [0.0, 0.9, 0.8]
        generated = model.generate(
            [1, 1], length=1, temperature=0,
            utf8_token_bytes=(None, b"\xe3", b"A"),
        )
        self.assertEqual(generated, [2])
        self.assertEqual(b"A".decode("utf-8"), "A")

    def test_repetition_penalty_arguments_are_validated(self):
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, seed=157,
        )
        for kwargs in (
            {"repetition_penalty": 0.9},
            {"repetition_penalty": float("nan")},
            {"repetition_window": -1},
            {"repetition_window": 1.5},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                model.generate(self.samples[0][0], length=0, **kwargs)

    def test_checkpoint_v7_restores_training_history_and_training_metadata(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=0.01, seed=419,
        )
        history = model.fit(
            self.samples[:8],
            self.samples[8:],
            epochs=3,
            batch_size=2,
            optimizer="adam",
            plateau_patience=None,
            early_stopping_patience=None,
        )
        model.training_metadata = {
            "split_sha256": {"train": "train-digest", "validation": "validation-digest", "test": "test-digest"},
            "tokenizer_fit_split": "train",
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "origin_v7.json"
            model.save_checkpoint(checkpoint, self.tokenizer)
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
            restored, restored_tokenizer = TransformerLanguageModel.load_checkpoint(checkpoint)

        self.assertEqual(payload["version"], 7)
        self.assertEqual(payload["integrity"]["algorithm"], "sha256")
        self.assertEqual(restored.training_history, history)
        self.assertEqual(restored.training_metadata, model.training_metadata)
        self.assertEqual(restored._adam_state, model._adam_state)
        self.assertEqual(restored_tokenizer.vocabulary, self.tokenizer.vocabulary)

    def test_checkpoint_resume_matches_uninterrupted_adam_training(self) -> None:
        import tempfile
        from pathlib import Path

        options = {
            "learning_rate": 0.007,
            "batch_size": 2,
            "optimizer": "adam",
            "max_gradient_norm": 0.8,
        }
        uninterrupted = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=options["learning_rate"], seed=433,
            num_layers=2,
        )
        uninterrupted.train(self.samples, epochs=6, **options)

        interrupted = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=options["learning_rate"], seed=433,
            num_layers=2,
        )
        interrupted.train(self.samples, epochs=3, **options)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "resume_adam.json"
            interrupted.save_checkpoint(checkpoint, self.tokenizer)
            resumed, _ = TransformerLanguageModel.load_checkpoint(checkpoint)

        resumed.train(self.samples, epochs=3, **options)
        self.assertEqual(
            resumed._trainable_parameter_groups(),
            uninterrupted._trainable_parameter_groups(),
        )
        self.assertEqual(resumed._adam_state, uninterrupted._adam_state)
        self.assertEqual(resumed._rng.getstate(), uninterrupted._rng.getstate())


    def test_checkpoint_v5_legacy_payload_remains_loadable(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, seed=427,
        )
        expected = model.predict_proba(self.samples[0][0])
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "origin_v5_legacy.json"
            model.save_checkpoint(checkpoint, self.tokenizer)
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
            payload["version"] = 5
            payload.pop("integrity")
            payload.pop("training_history")
            payload.pop("training_metadata")
            checkpoint.write_text(json.dumps(payload), encoding="utf-8")
            restored, _ = TransformerLanguageModel.load_checkpoint(checkpoint)

        self.assertEqual(restored.training_history, [])
        self.assertEqual(restored.training_metadata, {})
        for left, right in zip(expected, restored.predict_proba(self.samples[0][0])):
            self.assertAlmostEqual(left, right, places=12)

    def test_checkpoint_checksum_rejects_modified_parameters(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, seed=421,
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "origin_tampered.json"
            model.save_checkpoint(checkpoint, self.tokenizer)
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
            payload["parameters"]["output_biases"][0] += 0.25
            checkpoint.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integrity verification failed"):
                TransformerLanguageModel.load_checkpoint(checkpoint)

    def test_checkpoint_rejects_non_finite_parameter_even_with_recomputed_digest(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, seed=423,
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "origin_non_finite.json"
            model.save_checkpoint(checkpoint, self.tokenizer)
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
            payload["parameters"]["output_biases"][0] = "nan"
            unsigned = dict(payload)
            unsigned.pop("integrity")
            payload["integrity"]["digest"] = model._checkpoint_digest(unsigned)
            checkpoint.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "numeric value"):
                TransformerLanguageModel.load_checkpoint(checkpoint)

    def test_atomic_checkpoint_write_preserves_previous_file_on_replace_failure(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, seed=425,
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "origin.json"
            checkpoint.write_text("previous valid checkpoint", encoding="utf-8")
            with patch(
                "src.origin.transformer_language_model.os.replace",
                side_effect=OSError("simulated atomic replacement failure"),
            ):
                with self.assertRaisesRegex(OSError, "simulated atomic replacement failure"):
                    model.save_checkpoint(checkpoint, self.tokenizer)

            self.assertEqual(
                checkpoint.read_text(encoding="utf-8"),
                "previous valid checkpoint",
            )
            self.assertEqual(list(Path(directory).glob(".origin.json.*.tmp")), [])

    def test_checkpoint_rejects_unknown_format(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "invalid.json"
            checkpoint.write_text('{"format": "unknown", "version": 99}', encoding="utf-8")
            with self.assertRaises(ValueError):
                TransformerLanguageModel.load_checkpoint(checkpoint)

    def test_two_layer_model_updates_every_transformer_block(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=0.002, seed=47, num_layers=2,
        )
        before = [
            [row[:] for row in block.feed_forward_in]
            for block in model.blocks
        ]
        model.train(self.samples[:4], epochs=1)
        self.assertEqual(len(model.blocks), 2)
        for index, block in enumerate(model.blocks):
            self.assertNotEqual(block.feed_forward_in, before[index])
        probabilities = model.predict_proba(self.samples[0][0])
        self.assertAlmostEqual(sum(probabilities), 1.0)

    def test_two_layer_checkpoint_restores_each_block(self) -> None:
        import tempfile
        from pathlib import Path

        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=0.003, seed=53, num_layers=2,
        )
        model.train(self.samples[:3], epochs=1)
        expected = model.predict_proba(self.samples[0][0])
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "origin_two_layers.json"
            model.save_checkpoint(checkpoint, self.tokenizer)
            restored, restored_tokenizer = TransformerLanguageModel.load_checkpoint(checkpoint)
        self.assertEqual(restored.num_layers, 2)
        self.assertEqual(restored_tokenizer.vocabulary, self.tokenizer.vocabulary)
        for left, right in zip(expected, restored.predict_proba(self.samples[0][0])):
            self.assertAlmostEqual(left, right, places=12)
        for original, loaded in zip(model.blocks, restored.blocks):
            self.assertEqual(original.feed_forward_in, loaded.feed_forward_in)

    def test_sample_gradient_computation_does_not_mutate_model(self) -> None:
        import copy

        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, seed=109, num_layers=2,
        )
        before = copy.deepcopy(model._trainable_parameter_groups())
        loss, gradients = model._compute_one_sample_gradients(*self.samples[0])
        self.assertGreater(loss, 0.0)
        self.assertEqual(len(gradients), len(before))
        self.assertEqual(model._trainable_parameter_groups(), before)
        self.assertTrue(any(
            abs(value) > 0.0
            for value in gradients[1][0]
        ))

    def test_minibatch_training_updates_model_and_returns_epoch_loss(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=0.01, seed=83,
        )
        before = [row[:] for row in model.embeddings]
        history = model.train(self.samples[:4], epochs=2, batch_size=2)
        self.assertEqual(len(history), 2)
        self.assertNotEqual(model.embeddings, before)
        self.assertTrue(all(value == value for value in history))

    def test_batch_size_one_matches_single_sample_sgd_path(self) -> None:
        import copy
        first = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=0.002, seed=89,
        )
        second = copy.deepcopy(first)
        first.train(self.samples[:3], epochs=1, batch_size=1, max_gradient_norm=None)
        second.train(self.samples[:3], epochs=1, batch_size=1, max_gradient_norm=None)
        self.assertEqual(first.embeddings, second.embeddings)
        self.assertEqual(first.output_weights, second.output_weights)

    def test_adam_training_updates_moments_and_reduces_loss(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=0.01, seed=211,
        )
        initial_loss = model.evaluate_loss(self.samples)
        model.train(self.samples, epochs=60, batch_size=2, optimizer="adam")
        self.assertEqual(model._optimizer_name, "adam")
        self.assertGreater(model._adam_state["step"], 0)
        self.assertTrue(any(
            value != 0.0
            for group in model._adam_state["first_moments"]
            for row in group
            for value in (row if isinstance(row, list) else [row])
        ))
        self.assertLess(model.evaluate_loss(self.samples), initial_loss)

    def test_checkpoint_restores_adam_state_and_training_continuation(self) -> None:
        import tempfile
        from pathlib import Path

        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=0.01, seed=223,
        )
        model.train(self.samples, epochs=2, optimizer="adam", batch_size=2)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "origin_adam.json"
            model.save_checkpoint(checkpoint, self.tokenizer)
            restored, _ = TransformerLanguageModel.load_checkpoint(checkpoint)
        self.assertEqual(restored._optimizer_name, "adam")
        self.assertEqual(restored._adam_state, model._adam_state)
        model.train(self.samples, epochs=1, optimizer="adam", batch_size=2)
        restored.train(self.samples, epochs=1, optimizer="adam", batch_size=2)
        self.assertEqual(restored.output_weights, model.output_weights)
        self.assertEqual(restored._adam_state, model._adam_state)

    def test_linear_learning_rate_schedule_runs_with_warmup(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=0.02, seed=227,
        )
        initial_loss = model.evaluate_loss(self.samples)
        history = model.train(
            self.samples, epochs=4, batch_size=2,
            optimizer="adam", lr_schedule="linear", warmup_steps=2,
        )
        self.assertEqual(len(history), 4)
        self.assertLess(model.evaluate_loss(self.samples), initial_loss)

    def test_fit_records_validation_history_and_saves_json(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=0.01, seed=307,
        )
        with tempfile.TemporaryDirectory() as directory:
            history_file = Path(directory) / "history" / "training.json"
            history = model.fit(
                self.samples[:8],
                self.samples[8:],
                epochs=4,
                batch_size=2,
                optimizer="adam",
                plateau_patience=None,
                early_stopping_patience=None,
                history_path=history_file,
            )
            saved = json.loads(history_file.read_text(encoding="utf-8"))
        self.assertEqual(len(history), 4)
        self.assertEqual(saved, history)
        self.assertEqual(history[0]["epoch"], 1)
        self.assertIsNotNone(history[0]["validation_loss"])
        self.assertIn("validation_accuracy", history[0])

    def test_fit_reduces_learning_rate_and_stops_early(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=0.01, seed=311,
        )
        history = model.fit(
            self.samples[:8],
            self.samples[8:],
            epochs=10,
            batch_size=2,
            optimizer="adam",
            plateau_patience=1,
            plateau_factor=0.5,
            min_learning_rate=0.0001,
            early_stopping_patience=2,
            min_delta=1e6,
        )
        self.assertEqual(len(history), 3)
        self.assertLess(history[2]["learning_rate"], history[1]["learning_rate"])
        self.assertGreater(history[-1]["optimizer_step"], 0)

    def test_fit_restores_best_validation_parameters(self) -> None:
        import copy

        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=0.01, seed=313,
        )
        model.fit(
            self.samples[:8],
            self.samples[8:],
            epochs=5,
            batch_size=2,
            optimizer="adam",
            plateau_patience=None,
            early_stopping_patience=None,
            min_delta=0.0,
            restore_best=True,
        )
        best_loss = min(row["validation_loss"] for row in model.training_history)
        self.assertAlmostEqual(model.evaluate_loss(self.samples[8:]), best_loss, places=12)

    def test_fit_restores_best_adam_optimizer_state_with_parameters(self) -> None:
        import copy
        from unittest.mock import patch

        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size,
            context_size=3,
            model_dimension=4,
            num_heads=2,
            seed=317,
        )
        baseline_parameter = model.embeddings[0][0]
        baseline_adam = {
            "step": 0,
            "first_moment": [0.0, 0.0],
            "second_moment": [0.0, 0.0],
        }
        model._adam_state = copy.deepcopy(baseline_adam)
        updates = []

        def fake_train(*args, **kwargs):
            step = len(updates) + 1
            model.embeddings[0][0] = baseline_parameter + step
            model._adam_state = {
                "step": step,
                "first_moment": [float(step), float(step * 2)],
                "second_moment": [float(step * 3), float(step * 4)],
            }
            updates.append(step)
            return [1.0 / step]

        validation = [
            {"loss": 0.5, "accuracy": 0.5, "correct": 1, "samples": 2},
            {"loss": 0.8, "accuracy": 0.0, "correct": 0, "samples": 2},
        ]
        with patch.object(model, "train", side_effect=fake_train):
            with patch.object(model, "evaluate", side_effect=validation):
                model.fit(
                    self.samples[:8],
                    self.samples[8:],
                    epochs=2,
                    optimizer="adam",
                    plateau_patience=None,
                    early_stopping_patience=None,
                    restore_best=True,
                )

        self.assertEqual(updates, [1, 2])
        self.assertEqual(model.embeddings[0][0], baseline_parameter + 1)
        self.assertEqual(
            model._adam_state,
            {
                "step": 1,
                "first_moment": [1.0, 2.0],
                "second_moment": [3.0, 4.0],
            },
        )

    def test_fit_requires_valid_validation_data_and_patience(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2,
        )
        with self.assertRaises(ValueError):
            model.fit(self.samples, [], epochs=1)
        with self.assertRaises(ValueError):
            model.fit(self.samples, self.samples, epochs=1, plateau_patience=0)
        with self.assertRaises(ValueError):
            model.fit(self.samples, self.samples, epochs=1, early_stopping_patience=0)

    def test_constructor_and_train_reject_non_finite_learning_rates(self) -> None:
        invalid_rates = (
            float("nan"), float("inf"), float("-inf"), 0.0, -0.1, True, "0.01"
        )
        for rate in invalid_rates:
            with self.subTest(constructor_learning_rate=rate):
                with self.assertRaises(ValueError):
                    TransformerLanguageModel(
                        self.tokenizer.vocabulary_size,
                        context_size=3,
                        model_dimension=4,
                        num_heads=2,
                        learning_rate=rate,
                    )

        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3,
            model_dimension=4, num_heads=2,
        )
        for rate in invalid_rates:
            with self.subTest(train_learning_rate=rate):
                with self.assertRaises(ValueError):
                    model.train(self.samples[:2], epochs=1, learning_rate=rate)

    def test_train_rejects_non_finite_gradient_clip_norm(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3,
            model_dimension=4, num_heads=2,
        )
        for clip_norm in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0, True):
            with self.subTest(max_gradient_norm=clip_norm):
                with self.assertRaises(ValueError):
                    model.train(
                        self.samples[:2], epochs=1,
                        max_gradient_norm=clip_norm,
                    )

    def test_fit_rejects_non_finite_scheduler_values(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3,
            model_dimension=4, num_heads=2,
        )
        invalid_options = (
            {"min_learning_rate": float("nan")},
            {"min_learning_rate": float("inf")},
            {"min_delta": float("nan")},
            {"min_delta": float("inf")},
            {"plateau_factor": float("nan")},
            {"max_gradient_norm": float("inf")},
        )
        for options in invalid_options:
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    model.fit(
                        self.samples[:4], self.samples[4:],
                        epochs=1, **options,
                    )

    def test_training_rejects_invalid_optimizer_and_schedule(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2,
        )
        with self.assertRaises(ValueError):
            model.train(self.samples, epochs=1, optimizer="rmsprop")
        with self.assertRaises(ValueError):
            model.train(self.samples, epochs=1, lr_schedule="cosine")
        with self.assertRaises(ValueError):
            model.train(self.samples, epochs=1, warmup_steps=1)

    def test_training_rejects_invalid_batch_size(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2,
        )
        for invalid in (0, -1, 1.5, True):
            with self.subTest(batch_size=invalid):
                with self.assertRaises(ValueError):
                    model.train(self.samples[:2], epochs=1, batch_size=invalid)

    def test_training_accepts_disabled_gradient_clipping(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2, learning_rate=0.001, seed=71, num_layers=2,
        )
        history = model.train(self.samples[:3], epochs=1, max_gradient_norm=None)
        self.assertEqual(len(history), 1)
        self.assertTrue(all(value == value for value in history))

    def test_training_rejects_non_positive_gradient_clip_norm(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4,
            num_heads=2,
        )
        with self.assertRaises(ValueError):
            model.train(self.samples[:2], epochs=1, max_gradient_norm=0.0)

    def test_constructor_requires_positive_integer_dimensions(self) -> None:
        invalid_options = (
            {"vocabulary_size": 280.5},
            {"vocabulary_size": True},
            {"vocabulary_size": 280, "context_size": 3.5},
            {"vocabulary_size": 280, "model_dimension": 4.0},
            {"vocabulary_size": 280, "num_heads": 0},
            {"vocabulary_size": 280, "num_heads": 2.0},
            {"vocabulary_size": 280, "num_layers": 1.5},
            {"vocabulary_size": 280, "feed_forward_dimension": 7.5},
        )
        for options in invalid_options:
            values = {
                "vocabulary_size": self.tokenizer.vocabulary_size,
                "context_size": 3,
                "model_dimension": 4,
                "num_heads": 2,
            }
            values.update(options)
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    TransformerLanguageModel(**values)

    def test_train_and_fit_require_integer_epoch_counts(self) -> None:
        invalid_epochs = (0, -1, 1.5, True, "2")
        for epochs in invalid_epochs:
            with self.subTest(train_epochs=epochs):
                model = TransformerLanguageModel(
                    self.tokenizer.vocabulary_size,
                    context_size=3,
                    model_dimension=4,
                    num_heads=2,
                )
                with self.assertRaises(ValueError):
                    model.train(self.samples[:4], epochs=epochs)
            with self.subTest(fit_epochs=epochs):
                model = TransformerLanguageModel(
                    self.tokenizer.vocabulary_size,
                    context_size=3,
                    model_dimension=4,
                    num_heads=2,
                )
                with self.assertRaises(ValueError):
                    model.fit(
                        self.samples[:4],
                        self.samples[4:8],
                        epochs=epochs,
                    )

    def test_extremely_large_integer_learning_rate_is_rejected(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size,
            context_size=3,
            model_dimension=4,
            num_heads=2,
        )
        with self.assertRaises(ValueError):
            model.train(self.samples[:4], epochs=1, learning_rate=10 ** 500)

    def test_rejects_non_positive_layer_count(self) -> None:
        with self.assertRaises(ValueError):
            TransformerLanguageModel(
                self.tokenizer.vocabulary_size, context_size=3,
                model_dimension=4, num_heads=2, num_layers=0,
            )

    def test_utf8_generation_emits_incremental_decoded_token_callbacks(self):
        from src.origin.byte_bpe_tokenizer import ByteBPETokenizer

        tokenizer = ByteBPETokenizer(["日本語の生成テストです。"], vocab_size=275)
        model = TransformerLanguageModel(
            tokenizer.vocabulary_size, context_size=8, model_dimension=4,
            num_heads=2, seed=401,
        )
        chunks = []
        generated = model.generate(
            [1] * model.context_size,
            length=18,
            temperature=0.8,
            seed=402,
            utf8_token_bytes=tokenizer.generation_byte_pieces,
            utf8_final=True,
            on_token=chunks.append,
        )
        self.assertTrue(generated)
        self.assertTrue(chunks)
        self.assertEqual("".join(chunks), tokenizer.decode(generated))
        self.assertNotIn(chr(0xFFFD), "".join(chunks))

    def test_generate_rejects_huge_integer_sampling_parameters(self) -> None:
        model = TransformerLanguageModel(
            vocabulary_size=4, context_size=2, model_dimension=4, num_heads=2,
        )
        for options in (
            {"temperature": 10 ** 500},
            {"repetition_penalty": 10 ** 500},
            {"seed": True},
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    model.generate([1, 1], length=1, **options)

    def test_generation_stops_when_token_callback_returns_false(self) -> None:
        model = TransformerLanguageModel(
            vocabulary_size=3, context_size=2, model_dimension=4,
            num_heads=2, seed=431,
        )
        model.predict_proba = lambda context: [0.0, 1.0, 0.0]
        emitted = []
        generated = model.generate(
            [1, 1], length=10, temperature=0,
            utf8_token_bytes=(None, b"A", b"B"),
            on_token=lambda piece: emitted.append(piece) or False,
        )
        self.assertEqual(generated, [1])
        self.assertEqual(emitted, ["A"])

    def test_generate_returns_requested_number_of_tokens(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4, num_heads=2
        )
        generated = model.generate(self.samples[0][0], length=5)
        self.assertEqual(len(generated), 5)
        self.assertTrue(all(0 <= token < self.tokenizer.vocabulary_size for token in generated))

    def test_rejects_wrong_context_length(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4, num_heads=2
        )
        with self.assertRaises(ValueError):
            model.predict_proba([1, 2])

    def test_evaluation_consumes_one_shot_iterables_without_materializing(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size,
            context_size=3,
            model_dimension=4,
            num_heads=2,
            seed=509,
        )
        samples = self.samples[:7]
        expected = model.evaluate(samples)
        consumed = []

        def one_shot_samples():
            for sample in samples:
                consumed.append(sample)
                yield sample

        actual = model.evaluate(one_shot_samples())
        self.assertEqual(actual, expected)
        self.assertEqual(consumed, samples)
        self.assertAlmostEqual(
            model.evaluate_loss(iter(samples)),
            expected["loss"],
            places=12,
        )

    def test_streaming_evaluation_rejects_empty_iterators(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size,
            context_size=3,
            model_dimension=4,
            num_heads=2,
        )
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            model.evaluate(iter(()))
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            model.evaluate_loss(iter(()))

    def test_rejects_empty_training_samples(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3, model_dimension=4, num_heads=2
        )
        with self.assertRaises(ValueError):
            model.train([], epochs=1)


if __name__ == "__main__":
    unittest.main()
