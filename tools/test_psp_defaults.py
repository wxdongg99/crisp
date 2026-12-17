import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch

from ldm.psp import add_psp_arguments, prepare_training_psp, psp_options, read_spatial, saved_width
from ldm.util import validate_training_checkpoint


def heads(width):
    return {f"styles.{j}.convs.0.weight": torch.zeros(width, 1, 1, 1) for j in range(4)}


class PSPDefaults(unittest.TestCase):
    def options(self, *flags):
        parser = argparse.ArgumentParser()
        add_psp_arguments(parser)
        parser.set_defaults(spatial_encoder=True, spatial_encoder_embedding=False,
                            resume_psp_width=None)
        return parser.parse_args(flags)

    def test_new_runs_default_to_lite_and_allow_full(self):
        model = Mock()
        prepare_training_psp(model, self.options())
        model.prepare_spatial_encoder.assert_called_once_with(psp_lite=True, psp_inner_channels=512)
        prepare_training_psp(model, self.options("--psp_lite", "0"))
        self.assertFalse(model.prepare_spatial_encoder.call_args.kwargs["psp_lite"])

    def test_full_checkpoint_resume_and_custom_lite(self):
        for width in (1280, 512, 256):
            with self.subTest(width=width), tempfile.TemporaryDirectory() as d:
                path = Path(d) / "last.ckpt"
                state = {"embedding_manager.spatial_encoder_model." + k: v for k, v in heads(width).items()}
                torch.save(dict(state_dict=state, global_step=1, epoch=0, lr_schedulers=[],
                                optimizer_states=[dict(state={}, param_groups=[{}])]), path)
                args, model = self.options(), Mock()
                args.resume_psp_width = validate_training_checkpoint(path)
                prepare_training_psp(model, args)
                kw = model.prepare_spatial_encoder.call_args.kwargs
                self.assertEqual(kw["psp_lite"], width != 1280)
                self.assertEqual(kw["psp_inner_channels"] if kw["psp_lite"] else 1280, width)

    def test_stage_b_inherits_principal_and_checks_resume(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "checkpoints"
            folder.mkdir()
            torch.save(heads(1280), folder / "spatial_encoder.pt")
            self.assertEqual(saved_width(read_spatial(folder)), 1280)
            args, model = self.options(), Mock()
            args.stage, args.stage_a_ckpt_root = "B", root
            prepare_training_psp(model, args)
            self.assertFalse(model.prepare_spatial_encoder.call_args.kwargs["psp_lite"])
            args.resume_psp_width = 512
            with self.assertRaises(ValueError):
                prepare_training_psp(model, args)

    def test_reject_conflicting_heads_and_overrides(self):
        with self.assertRaises(ValueError):
            saved_width({**heads(512), "styles.3.convs.0.weight": torch.zeros(256, 1, 1, 1)})
        with self.assertRaises(ValueError):
            psp_options(1280, lite=1)
        with self.assertRaises(ValueError):
            psp_options(512, lite=0)
        with self.assertRaises(ValueError):
            psp_options(inner=0)
