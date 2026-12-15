import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch


class RunDirectoryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(name="", base=[], postfix="", resume="",
                                    resume_from_checkpoint=None, logdir=str(self.root / "other"))

    def test_in_place_resume_ignores_default_logdir(self):
        from main import configure_run
        for lane in ("normal", "dual"):
            run = self.root / lane / "anomaly-checkpoints"
            ckpt = run / "checkpoints/last.ckpt"
            ckpt.parent.mkdir(parents=True)
            torch.save({"epoch": 7, "global_step": 8000, "state_dict": {"a": torch.ones(1)},
                        "optimizer_states": [{"state": {}, "param_groups": [{}]}],
                        "lr_schedulers": []}, ckpt)
            for source in (run, ckpt):
                self.args.resume = str(source)
                _, logdir = configure_run(self.args, "now")
                self.assertEqual(Path(logdir), run)
                self.assertEqual(Path(self.args.resume_from_checkpoint), ckpt)

    def test_empty_legacy_resume_must_fail_before_training(self):
        from main import configure_run
        path = self.root / "checkpoints/last.ckpt"
        path.parent.mkdir()
        torch.save({}, path)
        self.args.resume_from_checkpoint = str(path)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            configure_run(self.args, "now")

    def test_fresh_run_preserves_existing_layout(self):
        from main import configure_run
        _, logdir = configure_run(self.args, "now")
        self.assertEqual(Path(logdir), self.root / "other/anomaly-checkpoints")


class LightningResumeTest(unittest.TestCase):
    def test_restart_matches_uninterrupted_adam_at_epoch_boundary(self):
        import pytorch_lightning as pl
        from pytorch_lightning.callbacks import ModelCheckpoint
        from torch.utils.data import DataLoader, TensorDataset
        from ldm.models.diffusion.ddpm import LatentDiffusion
        from main import configure_run

        class TinyEmbedding(torch.nn.Linear):
            def save(self, path):
                torch.save(self.state_dict(), path)

        class TinyModel(LatentDiffusion):
            # Exercise the real checkpoint hook without loading a 1.9B parameter model.
            def __init__(self):
                pl.LightningModule.__init__(self)
                self.embedding_manager = TinyEmbedding(1, 1)
                self.unfreeze_model = self.test_dataset = self.lora_enabled = False
                self.spatial_encoder = self.scale_by_std = self.use_ema = False

            def training_step(self, batch, batch_idx):
                return self.embedding_manager(batch[0]).square().mean()

            def configure_optimizers(self):
                opt = torch.optim.Adam(self.parameters(), lr=0.01)
                scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)
                return [opt], [{"scheduler": scheduler}]

        def fit(directory, steps, resume=None):
            torch.manual_seed(99 if resume else 23)
            model = TinyModel()
            callback = ModelCheckpoint(dirpath=directory, save_last=True, save_top_k=0)
            trainer = pl.Trainer(gpus=0, max_steps=steps, logger=False, callbacks=[callback],
                                 limit_val_batches=0, enable_progress_bar=False,
                                 enable_model_summary=False, num_sanity_val_steps=0)
            loader = DataLoader(TensorDataset(torch.tensor([[1.], [2.]])), batch_size=1)
            trainer.fit(model, loader, ckpt_path=resume)
            return torch.load(directory / "last.ckpt", map_location="cpu")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            whole = fit(root / "whole", 4)
            first = fit(root / "run/checkpoints", 2)
            self.assertEqual(first["global_step"], 2)
            args = SimpleNamespace(name="", base=[], resume=str(root / "run"))
            configure_run(args, "now")
            resumed = fit(root / "continued", 4, args.resume_from_checkpoint)
            self.assertEqual(resumed["global_step"], 4)
            self.assertEqual(resumed["lr_schedulers"], whole["lr_schedulers"])
            for name, value in whole["state_dict"].items():
                self.assertTrue(torch.equal(resumed["state_dict"][name], value))
            for index, state in whole["optimizer_states"][0]["state"].items():
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    self.assertTrue(torch.equal(state[key], resumed["optimizer_states"][0]["state"][index][key]))
