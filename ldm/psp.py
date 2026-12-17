"""Shared PSP construction policy for new runs and existing CRISP weights."""
from pathlib import Path

LITE_WIDTH = 512
FULL_WIDTH = 1280


def add_psp_arguments(parser):
    parser.add_argument("--psp_lite", type=int, choices=[0, 1], default=None,
                        help="New runs use PSP Lite (1). Use 0 for full PSP. "
                             "By default, restored runs match their saved style heads.")
    parser.add_argument("--psp_inner_channels", type=int, default=None,
                        help=f"Lite style head width (default {LITE_WIDTH} for new runs).")


def saved_width(state):
    """Accept either the exported PSP or the primary branch of a full state_dict."""
    widths = set()
    prefix = "embedding_manager.spatial_encoder_model."
    for name, tensor in state.items():
        head = name[len(prefix):] if name.startswith(prefix) else name
        if head.startswith("styles.") and head.endswith(".convs.0.weight"):
            widths.add(tensor.shape[0])
    if len(widths) > 1:
        raise ValueError(f"Inconsistent saved PSP widths: {sorted(widths)}")
    return next(iter(widths), None)


def checkpoint_dir(root):
    path = Path(root)
    return path / "checkpoints" if (path / "checkpoints").is_dir() else path


def read_spatial(root, device="cpu"):
    import torch
    path = checkpoint_dir(root) / "spatial_encoder.pt"
    return torch.load(path, map_location=device)


def psp_options(width=None, *, lite=None, inner=None):
    """Explicit flags must agree with the weights. A full head always uses 1280."""
    if inner is not None and inner <= 0:
        raise ValueError("PSP inner channels must be positive")
    if lite is None:
        lite = inner is not None or width != FULL_WIDTH
    if inner is None:
        inner = width if width is not None and width != FULL_WIDTH else LITE_WIDTH
    requested = inner if lite else FULL_WIDTH
    if width is not None and requested != width:
        raise ValueError(f"Saved PSP width {width} conflicts with requested width {requested}")
    return dict(psp_lite=bool(lite), psp_inner_channels=inner)


def prepare_training_psp(model, opt):
    if not (opt.spatial_encoder_embedding or opt.spatial_encoder):
        return
    width = opt.resume_psp_width
    if getattr(opt, "stage", None) == "B" and opt.stage_a_ckpt_root:
        principal = saved_width(read_spatial(opt.stage_a_ckpt_root, "meta"))
        if width is not None and principal != width:
            raise ValueError("Stage-A and resumed Stage-B PSP widths disagree")
        width = principal
    options = psp_options(width, lite=opt.psp_lite, inner=opt.psp_inner_channels)
    if opt.spatial_encoder_embedding:
        options.update(optimze_together=True, data_enhance=opt.data_enhance)
    model.prepare_spatial_encoder(**options)
