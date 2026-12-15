"""Regression tests for validation, using a tiny denoiser in place of the full UNet."""
import unittest

import torch

from ldm.models.diffusion.ddpm import DDPM


class TinyDenoiser(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.))
        self.calls = 0

    def forward(self, x, t):
        self.calls += 1
        return x * self.scale


class ValidationTest(unittest.TestCase):
    def test_monitor_exists_for_both_ema_settings(self):
        for use_ema in (False, True):
            with self.subTest(use_ema=use_ema):
                model = DDPM(unet_config={"target": __name__ + ".TinyDenoiser"},
                             timesteps=8, use_ema=use_ema, monitor="val/loss_simple_ema")
                model.eval()
                metrics = {}
                model.log_dict = lambda values, **kwargs: metrics.update(values)
                model.validation_step({"image": torch.ones(3, 8, 8, 3)}, 0)
                self.assertEqual(model.model.diffusion_model.calls, 2 if use_ema else 1)
                self.assertEqual("val/loss_simple_ema" in metrics, use_ema)
                self.assertIn(model.monitor, metrics)

    def test_epoch_mean_uses_image_count_instead_of_caption_length(self):
        import pytorch_lightning as pl
        from torch.utils.data import DataLoader

        class KnownLoss(DDPM):
            def shared_step(self, batch):
                value = batch["image"].float().mean()
                return value, {"val/loss_simple": value}

        model = KnownLoss(unet_config={"target": __name__ + ".TinyDenoiser"},
                          timesteps=8, use_ema=False)
        samples = [{"caption": "a", "image": torch.zeros(4, 4, 3)},
                   {"caption": "a much longer caption", "image": torch.ones(4, 4, 3)}]
        trainer = pl.Trainer(gpus=0, logger=False, enable_checkpointing=False,
                             enable_progress_bar=False, enable_model_summary=False)
        result, = trainer.validate(model, dataloaders=DataLoader(samples, batch_size=1),
                                   verbose=False)
        self.assertAlmostEqual(result["val/loss_simple"], 0.5)
