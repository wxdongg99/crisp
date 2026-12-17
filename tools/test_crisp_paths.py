"""Small CPU fixtures exercising the CRISP train, validation and DDIM paths."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from omegaconf import OmegaConf

from ldm.models.diffusion.ddim import DDIMSampler
from ldm.models.diffusion.ddpm import LatentDiffusion
from ldm.modules.lora import lora_state_dict


class SmallUNet(nn.Module):
    image_size = 4

    def __init__(self):
        super().__init__()
        self.to_q = nn.Linear(4, 4)

    def forward(self, x, t, context=None, **kwargs):
        return self.to_q(x) + context.mean((1, 2))[:, None, None, None]


class SmallAE(nn.Module):
    def encode(self, x):
        return x

    def decode(self, z):
        return z


class SmallManager(nn.Module):
    def __init__(self, embedder):
        super().__init__()
        self.spatial_encoder_model = nn.BatchNorm2d(1)
        self.bg_token_embeddings = nn.ParameterDict({"a": nn.Parameter(torch.ones(2, 4))})

    def embedding_parameters(self):
        return self.bg_token_embeddings.parameters()


def model():
    def cfg(name):
        return OmegaConf.create({"target": __name__ + "." + name, "params": {}})
    return LatentDiffusion(
        first_stage_config=cfg("SmallAE"), cond_stage_config={"target": "torch.nn.Identity"},
        personalization_config=cfg("SmallManager"), unet_config=cfg("SmallUNet"),
        timesteps=10, image_size=4, use_ema=False, cond_stage_trainable=True,
        conditioning_key="crossattn", cond_stage_key="caption")


class ModeTests(unittest.TestCase):
    def test_eval_reaches_injected_lora_and_keeps_stage_b_teacher_frozen(self):
        net = model()
        net.enable_lora(rank=2, dropout=0.5)
        net.enable_stage_a_lora(rank=2, dropout=0.5)
        layer = net.model.diffusion_model.to_q
        with torch.no_grad():
            layer.lora_B_stage_a.fill_(1)
        x = torch.randn(32, 4)
        net.eval()
        self.assertTrue(torch.equal(layer(x), layer(x)))
        net._stage_a_embedding_manager = SmallManager(None).eval()
        net.train()
        self.assertTrue(layer.training)
        self.assertFalse(net.model.training)
        self.assertFalse(net._stage_a_embedding_manager.spatial_encoder_model.training)
        self.assertFalse(torch.equal(layer(x), layer(x)))

    def test_frozen_psp_batchnorm_does_not_update(self):
        net = model()
        psp = net.embedding_manager.spatial_encoder_model
        psp.requires_grad_(False)
        net.train()
        self.assertFalse(psp.training)

    def test_wrong_lora_bank_and_missing_keys_fail_before_copy(self):
        net = model()
        net.enable_lora(rank=2)
        net.enable_stage_a_lora(rank=2)
        state = lora_state_dict(net.model.diffusion_model, "A")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "adapter.pt"
            torch.save(state, path)
            with self.assertRaises(ValueError):
                net.load_lora(path, "0")
            state.pop(next(iter(state)))
            torch.save(state, path)
            with self.assertRaises(ValueError):
                net.load_lora(path, "A")

    def test_singleton_batch_shape_and_stage_zero_preview(self):
        net = model().eval()
        net.training_stage = "0"
        net.spatial_encoder_and_embedding = True
        net.resize256 = nn.Identity()
        batch = {"image": torch.ones(1, 4, 4, 3), "mask": torch.ones(1, 4, 4),
                 "caption": ["*"], "mask_is_background": torch.tensor([True])}
        _, _, info = net.get_input(batch, "image")
        self.assertEqual(info["mask"].shape, (1, 1, 4, 4))
        self.assertTrue(info["mask"].all())
        batch["mask_is_background"] = torch.tensor([False])
        self.assertFalse(net.get_input(batch, "image")[2]["mask"].any())

    def test_validation_excludes_training_augmentation_and_slices_names(self):
        net = model().eval()
        net.spatial_encoder_and_embedding = True
        net.resize256 = nn.Identity()
        net.data_enhance = lambda x, m: (x * 0, m * 0)
        batch = {"image": torch.ones(3, 4, 4, 3), "mask": torch.ones(3, 4, 4),
                 "caption": ["*"] * 3, "name": ["a", "b", "c"], "data_uid": ["1", "2", "3"]}
        with patch("random.random", return_value=0.1):
            x, _, info = net.get_input(batch, "image", bs=2)
        self.assertTrue(x.all())
        self.assertEqual(info["name"], ["a", "b"])
        self.assertEqual(info["data_uid"], ["1", "2"])


class ProjectionTests(unittest.TestCase):
    def test_large_mask_cannot_change_neighbor_or_partial_cache_result(self):
        class FixedLatents(nn.Module):
            def encode(self, x):
                z = torch.zeros(len(x), 4, 4, 4)
                z[:, :, 2, 2] = 1
                return SimpleNamespace(mode=lambda: z)
        net = model()
        net.first_stage_model = FixedLatents()
        masks = torch.ones(2, 1, 8, 8)
        masks[0, :, 1:] = 0
        project = net._resize_mask_to_latent
        single = torch.cat([project(masks[i:i+1], 4) for i in range(2)])
        self.assertEqual(single[0, 0, 2, 2], 1)
        self.assertTrue(torch.equal(project(masks, 4), single))
        project(masks[1:], 4, cache_key=["big"], allow_cache=True)
        self.assertTrue(torch.equal(project(masks, 4, cache_key=["small","big"], allow_cache=True),single))

    def test_adaptive_weight_map_reaches_conditional_cfg_only(self):
        class Denoise:
            def apply_model(self, x, t, c, weight_map=None, **kwargs):
                return torch.ones_like(x) if weight_map is None else weight_map.reshape_as(x)
        net = model()
        net.apply_model = Denoise().apply_model
        sampler = DDIMSampler(net)
        sampler.ddim_alphas = torch.tensor([0.5])
        sampler.ddim_alphas_prev = torch.tensor([0.9])
        sampler.ddim_sqrt_one_minus_alphas = torch.tensor([0.5 ** 0.5])
        sampler.ddim_sigmas = torch.zeros(1)
        x = torch.zeros(1, 1, 2, 2)
        _, pred = sampler.p_sample_ddim(
            x, x, torch.tensor([1]), 0, weight_map=torch.full((1, 2, 2), 1.5),
            embedding_position=torch.tensor([[1, 2]]), unconditional_conditioning=x,
            unconditional_guidance_scale=3.0)
        self.assertTrue(torch.allclose(pred, torch.full_like(pred, -2.5)))

    def test_ddim_schedule_respects_cpu_model(self):
        net = model()
        sampler = DDIMSampler(net)
        sampler.make_schedule(5, verbose=False)
        self.assertEqual(sampler.betas.device, net.device)


class EntryPointTests(unittest.TestCase):
    def test_shard_writes_same_three_global_indices_to_every_directory(self):
        import contextlib
        import runpy
        import sys
        from PIL import Image
        import generate_with_mask

        class ImageModel(nn.Module):
            def prepare_spatial_encoder(self, **kwargs):
                self.embedding_manager = SmallManager(None)
                self.embedding_manager.load = lambda path: None

            def ema_scope(self):
                return contextlib.nullcontext()

            def log_images(self, batch, **kwargs):
                self.modes.append(self.training)
                image = batch["image"].permute(0, 3, 1, 2)
                return {"samples_inpainting": image, "reconstruction": image}

        net = ImageModel()
        net.num_timesteps = 10
        net.modes = []
        script = generate_with_mask.__file__
        with tempfile.TemporaryDirectory() as tmp:
            prev = os.getcwd()
            try:
                os.chdir(tmp)
                masks = Path("generated_mask/fabric/a")
                good = Path("data/fabric/train/good/all")
                base = Path("models/ldm/text2img-large")
                config = Path("configs/latent-diffusion")
                weights = Path("logs/anomaly-checkpoints/checkpoints")
                for directory in [masks, good, base, config, weights]:
                    directory.mkdir(parents=True)
                torch.save({"state_dict": {}}, base / "model.ckpt")
                torch.save(nn.BatchNorm2d(1).state_dict(), weights / "spatial_encoder.pt")
                (config / "txt2img-1p4B-finetune-encoder+embedding.yaml").write_text(
                    "model: {params: {cond_stage_config: {params: {}}}}\n")
                for i in range(8):
                    Image.new("L", (8, 8), 255 if i % 2 else 0).save(masks / f"{i}.png")
                    Image.new("RGB", (8, 8), (20*i, 50, 100)).save(good / f"{i}.png")
                argv = [script, "--sample_name", "fabric", "--anomaly_name", "a",
                        "--data_root", "data", "--batch_size", "2", "--num_images", "3",
                        "--start_index", "5"]
                with patch.object(sys, "argv", argv), patch("ldm.util.instantiate_from_config", return_value=net):
                    with contextlib.suppress(SystemExit):
                        runpy.run_path(script, run_name="__main__")
                out = Path("generated_dataset/fabric/a")
                for part in ["image", "mask", "ori", "recon", "image-mask"]:
                    self.assertEqual(sorted(p.stem for p in (out/part).glob("*.png")), ["5","6","7"])
                self.assertEqual(net.modes, [False, False])
                with Image.open(out/"ori/7.png") as img:
                    self.assertEqual(img.format, "PNG")
                    self.assertEqual(img.getpixel((0, 0)), (140, 50, 100))
            finally:
                os.chdir(prev)

    def test_stage_a_requires_a_complete_background_bank_before_copying(self):
        from main import load_background_bank
        net = model()
        before = net.embedding_manager.bg_token_embeddings["a"].detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bg.pt"
            for bank in ({}, {"a": torch.ones(1, 4)}, {"other": before}):
                torch.save({"bg_token_embeddings":bank},path)
                with self.assertRaises(ValueError):
                    load_background_bank(net.embedding_manager, path)
                self.assertTrue(torch.equal(before,net.embedding_manager.bg_token_embeddings["a"]))
            torch.save({"bg_token_embeddings":{"a": before*2}},path)
            load_background_bank(net.embedding_manager, path)
            self.assertTrue(torch.equal(before*2,net.embedding_manager.bg_token_embeddings["a"]))


class SamplerIntegrationTests(unittest.TestCase):
    def make_net(self):
        def encode(text, cond_img=None, embedding_manager=None, **kwargs):
            value = 0 if embedding_manager is None else embedding_manager.level
            return torch.full((len(text), 3, 4), float(value)), torch.tensor([[1, 2]] * len(text))

        net = model().eval()
        net.cond_stage_model.encode = encode
        net.cond_stage_model.decode = lambda c: c
        net.embedding_manager.level = 1
        net.spatial_encoder_and_embedding = True
        net.resize256 = nn.Identity()
        return net

    def sample(self, net, cfg):
        torch.manual_seed(23)
        batch = {"image": torch.ones(1, 4, 4, 3), "mask": torch.ones(1, 4, 4),
                 "caption": ["*"], "name": ["a"]}
        with torch.no_grad():
            return net.log_images(batch, sample=False, ddim_steps=5, ddim_eta=0.,
                                  cfg_a=cfg)["samples_inpainting"]

    def test_zero_residual_matches_stage_a_even_at_subunit_guidance(self):
        net = self.make_net()
        for cfg in [3., 1., 0.5, 0.]:
            net.stage_b_generation_enabled = False
            net.embedding_manager.level = 1
            expected = self.sample(net, cfg)
            net.stage_b_generation_enabled = True
            net.cfg_b = 0.
            net._stage_a_embedding_manager = SmallManager(None)
            net._stage_a_embedding_manager.level = 1
            net.embedding_manager.level = 2
            actual = self.sample(net, cfg)
            with self.subTest(cfg=cfg):
                torch.testing.assert_close(actual, expected)
        net.cfg_b = 1.
        self.assertFalse(torch.equal(self.sample(net, 3.), expected))

    def test_stage_a_loss_is_local_and_residual_does_not_update_teacher(self):
        from ldm.models.diffusion.bprc import bprc_residual_loss
        teacher = torch.randn(1, 4, 4, 4, requires_grad=True)
        pred = torch.randn_like(teacher, requires_grad=True)
        mask = torch.zeros(1, 1, 4, 4)
        mask[:, :, 0, 0] = 1
        bprc_residual_loss(pred, torch.ones_like(pred), teacher, mask).backward()
        self.assertIsNone(teacher.grad)
        self.assertEqual(torch.count_nonzero(pred.grad), 4)
        net = self.make_net()
        x = torch.randn(1, 3, 4, 4)
        t = torch.tensor([2])
        net.apply_model = lambda *args, **kwargs: pred[:, :3].detach()
        noise = torch.zeros_like(x)
        loss, _ = net.p_losses(x, None, t, mask=mask, noise=noise)
        self.assertAlmostEqual(loss.item(), (pred[:, :3, 0, 0].square().sum()/48).item(), places=6)


class AdapterResumeTests(unittest.TestCase):
    def test_resume_preserves_already_merged_base_without_double_add(self):
        from ldm.modules.lora import merge_lora_bank0
        net = model()
        net.enable_lora(rank=2)
        with torch.no_grad():
            net.model.diffusion_model.to_q.lora_B.fill_(0.5)
        net.enable_stage_a_lora(rank=2)
        merge_lora_bank0(net.model.diffusion_model)
        net.eval()
        x = torch.randn(5,4)
        expected = net.model.diffusion_model.to_q(x)
        ckpt = {"state_dict": net.state_dict()}
        with tempfile.TemporaryDirectory() as tmp:
            net.trainer = SimpleNamespace(checkpoint_callback=SimpleNamespace(dirpath=os.path.join(tmp,"unused")))
            net.on_save_checkpoint(ckpt)
        resumed = model()
        resumed.enable_lora(rank=2)
        resumed.enable_stage_a_lora(rank=2)
        resumed.on_load_checkpoint(ckpt)
        resumed.load_state_dict(ckpt["state_dict"], strict=True)
        resumed.eval()
        torch.testing.assert_close(resumed.model.diffusion_model.to_q(x), expected)
