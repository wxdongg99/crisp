"""Attention parity tests for the optional four-dimensional SDPA path."""
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from ldm.modules.attention import BasicTransformerBlock
from ldm.modules.lora import inject_lora


@unittest.skipUnless(hasattr(F, "scaled_dot_product_attention"), "needs torch 2 SDPA")
class AttentionLayoutTest(unittest.TestCase):
    def test_self_and_cross_with_spatial_loss_mask_keep_heads_and_gradients(self):
        torch.manual_seed(23)
        x = torch.randn(3, 64, 32, requires_grad=True)
        text = torch.randn(3, 12, 64, requires_grad=True)
        mask = torch.rand(3, 1, 8, 8)
        ref, fast = [BasicTransformerBlock(32, 4, 8, context_dim=64, checkpoint=False,
                                          use_sdpa=layout).requires_grad_(False)
                     for layout in (False, 2)]
        for block in (ref, fast):
            inject_lora(block, rank=2, alpha=2, dropout=0.)
        for name, param in ref.named_parameters():
            if name.endswith("lora_B"):
                torch.nn.init.normal_(param, std=0.01)
        fast.load_state_dict(ref.state_dict(), strict=True)

        def run(block):
            y = block(x, context=text, mask=mask)
            variables = [x, text] + [p for p in block.parameters() if p.requires_grad]
            return y, torch.autograd.grad(y.square().mean(), variables)

        expected, expected_grads = run(ref)
        with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
            actual, actual_grads = run(fast)
        self.assertEqual([tuple(c.args[1].shape) for c in sdpa.call_args_list],
                         [(3, 4, 64, 8), (3, 4, 12, 8)])
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
        for grad, want in zip(actual_grads, expected_grads):
            torch.testing.assert_close(grad, want, atol=1e-7, rtol=1e-5)

    def test_adaptive_weight_map_falls_back_to_custom_attention(self):
        torch.manual_seed(23)
        block = BasicTransformerBlock(32, 4, 8, context_dim=64, checkpoint=False, use_sdpa=2)
        x, ctx = torch.randn(2, 64, 32), torch.randn(2, 12, 64)
        kwargs = dict(context=ctx, weight_map=torch.ones(2, 8, 8) * 1.5,
                      embedding_position=torch.tensor([[2, 5], [3, 7]]))
        with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
            out = block.attn2(x, **kwargs)
        self.assertEqual(sdpa.call_count, 0)
        block.attn2.use_sdpa = False
        torch.testing.assert_close(out, block.attn2(x, **kwargs))
        self.assertFalse(torch.equal(out, block.attn2(x, context=ctx)))


class TrainingFastPaths(unittest.TestCase):
    def test_fused_adam_survives_loading_unfused_checkpoint(self):
        from tools.test_crisp_paths import model
        net = model()
        net.spatial_encoder_and_embedding = True
        net.learning_rate = 0.002
        net.enable_lora(rank=2)
        old = net.configure_optimizers()
        state = old.state_dict()
        net.fused_adam = True
        current = net.configure_optimizers()
        current.load_state_dict(state)
        self.assertEqual([g["lr"] for g in current.param_groups], [0.002, 0.0001])
        self.assertTrue(all(g.get("fused") for g in current.param_groups))

    def test_cached_posterior_preserves_fresh_sampling_and_batch_order(self):
        from tools.test_crisp_paths import model
        from ldm.modules.distributions.distributions import DiagonalGaussianDistribution
        net = model()
        net.scale_factor = 1.
        net.cache_image_posterior = True
        net.spatial_encoder_and_embedding = True
        net.resize256 = torch.nn.Identity()
        calls = []

        def encode(x):
            calls.append(len(x))
            return DiagonalGaussianDistribution(torch.cat((x, torch.zeros_like(x)), 1))

        net.first_stage_model.encode = encode
        batch = {"image": torch.arange(96.).reshape(2,4,4,3), "mask": torch.ones(2,4,4),
                 "data_uid": ["train:a", "train:b"], "caption": ["*", "*"]}
        torch.manual_seed(42)
        a = net.get_input(batch, "image")[0]
        b = net.get_input(batch, "image")[0]
        batch["image"] = batch["image"].flip(0)
        batch["data_uid"].reverse()
        c = net.get_input(batch, "image")[0]
        self.assertEqual(calls, [2])
        self.assertFalse(torch.equal(a, b))
        torch.manual_seed(42)
        net.cache_image_posterior = False
        batch["image"] = batch["image"].flip(0)
        batch["data_uid"].reverse()
        torch.testing.assert_close(a, net.get_input(batch, "image")[0], rtol=0, atol=0)
        torch.testing.assert_close(b, net.get_input(batch, "image")[0], rtol=0, atol=0)
        batch["image"] = batch["image"].flip(0)
        batch["data_uid"].reverse()
        torch.testing.assert_close(c, net.get_input(batch, "image")[0], rtol=0, atol=0)
        net.cache_image_posterior = True
        net.data_enhance = lambda x, m: (x + 1000, m)
        with patch("random.random",return_value=0.0):
            self.assertGreater(float(net.get_input(batch, "image")[0].min()), 900)

    def test_fused_adam_can_be_switched_off_on_resume(self):
        from tools.test_crisp_paths import model
        net = model()
        net.spatial_encoder_and_embedding = True
        net.learning_rate = 0.002
        net.fused_adam = True
        state = net.configure_optimizers().state_dict()
        net.fused_adam = False
        optimizer = net.configure_optimizers()
        optimizer.load_state_dict(state)
        self.assertFalse(optimizer.param_groups[0].get("fused"))

    def test_vae_fp32_keeps_moments_out_of_mixed_precision(self):
        from ldm.models.autoencoder import AutoencoderKL

        class TinyKL(AutoencoderKL):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.encoder = torch.nn.Conv2d(3, 4, 1)
                self.quant_conv = torch.nn.Conv2d(4, 8, 1)

        net = TinyKL().eval()
        x = torch.randn(2, 3, 4, 4)
        ref = net.encode(x).parameters
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertEqual(net.encode(x).parameters.dtype, torch.bfloat16)
            net.force_fp32_encode = True
            actual = net.encode(x).parameters
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
