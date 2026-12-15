"""A valid snapshot must match the training state, even if all files exist."""
import tempfile
import unittest
from pathlib import Path

import torch

from tools.verify_stage_a_snapshot import verify_snapshot


class StageASnapshotTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        t = torch.tensor([2.0])
        self.psp = {"weight": t}
        self.ckpt = {
            "global_step": 10, "epoch": 1, "lr_schedulers": [], "callbacks": {},
            "optimizer_states": [{"param_groups": [{"params": [0]}], "state": {
                0: {"exp_avg": t, "exp_avg_sq": t, "step": torch.tensor(10.)}}}],
            "state_dict": {
                "embedding_manager.spatial_encoder_model.weight": t,
                "embedding_manager.string_to_param_dict.c": t,
                "embedding_manager.bg_token_embeddings.c": t.view(1, 1),
            },
        }
        torch.save(self.ckpt, self.root / "last.ckpt")
        torch.save(self.psp, self.root / "spatial_encoder.pt")
        torch.save({"string_to_param": {"c": t}, "bg_token_embeddings": {"c": t.view(1, 1)},
                    "bg_token_k": 1}, self.root / "embeddings.pt")

    def test_matching_snapshot(self):
        self.assertEqual(verify_snapshot(self.root, "normal", 10)["global_step"], 10)

    def test_reject_wrong_step_or_wrong_lane(self):
        for mode, step in [("normal", 11), ("dual", 10)]:
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                verify_snapshot(self.root, mode, step)

    def test_reject_mixed_weights(self):
        torch.save({"weight": torch.tensor([3.0])}, self.root / "spatial_encoder.pt")
        with self.assertRaises(ValueError):
            verify_snapshot(self.root, "normal", 10)

    def test_reject_incomplete_optimizer(self):
        self.ckpt["optimizer_states"][0]["state"][0].pop("exp_avg_sq")
        torch.save(self.ckpt, self.root / "last.ckpt")
        with self.assertRaises(ValueError):
            verify_snapshot(self.root, "normal", 10)
