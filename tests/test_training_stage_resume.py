from __future__ import annotations

import unittest

from examples.train_origin_torch_sft_packed import same_training_stage


class TrainingStageResumeTests(unittest.TestCase):
    def test_same_stage_can_resume(self):
        self.assertTrue(same_training_stage("assistant_only_sft_packed", "assistant_only_sft_packed"))

    def test_different_stage_must_reset_validation_baseline(self):
        self.assertFalse(same_training_stage("japanese_document_pretraining_packed", "assistant_only_sft_packed"))

    def test_missing_stage_does_not_resume(self):
        self.assertFalse(same_training_stage(None, "assistant_only_sft_packed"))


if __name__ == "__main__":
    unittest.main()
