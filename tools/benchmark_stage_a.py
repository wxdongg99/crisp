"""Replay short, paired optimizer runs from a trusted Stage-A snapshot on one CUDA device.

Run from the training directory containing name-anomaly.txt and bert-base-uncased.
Each variant starts from the same frozen model, Adam moments, data order and RNG
seed. No model, optimizer, or dataset changes are written back. Requires torch 2.1+.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import default_collate

from ldm.psp import psp_options, saved_width
from ldm.data.personalized import Personalized_mvtec_encoder
from ldm.modules.attention import BasicTransformerBlock, CrossAttention
from ldm.modules.diffusionmodules.openaimodel import ResBlock
from ldm.util import instantiate_from_config


MODES = ("baseline", "fused", "fused_cache", "sdpa", "sdpa_fused", "sdpa_fused_cache",
         "sdpa_fused_tf32", "sdpa_fused_bf16", "sdpa_fused_bf16_cache",
         "sdpa_fused_bf16_vae32_cache", "sdpa_fused_ckpt", "baseline_repeat")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Stage-A project YAML")
    parser.add_argument("--snapshot", type=Path, required=True, help="Directory containing last.ckpt")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modes", choices=MODES, nargs="+",
                        default=["baseline", "fused", "sdpa_fused_cache", "sdpa_fused_bf16_vae32_cache", "baseline_repeat"])
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--groups", type=int, default=5)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--seed", type=int, default=23)
    opts = parser.parse_args()
    if min(opts.warmup, opts.groups, opts.iters) < 1 or opts.out.exists():
        parser.error("Use positive step counts and a new JSON output path")
    if opts.modes[0] != "baseline" or len(set(opts.modes)) != len(opts.modes):
        parser.error("Start with baseline and specify each variant only once")
    return opts


def read_state(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False)


def build_model(config, folder):
    state = read_state(folder / "last.ckpt")
    if len(state["optimizer_states"]) != 1 or state["lr_schedulers"]:
        raise ValueError("Expected one fixed-rate Stage-A Adam optimizer")
    groups = state["optimizer_states"][0]["param_groups"]
    if len(groups) not in (1, 2):
        raise ValueError("Only Normal and Dual Stage-A are supported")
    # Use a strict full restore, not both the pretrained and fine-tuned weights.
    config.model.params.ckpt_path = None
    model = instantiate_from_config(config.model)
    model.prepare_spatial_encoder(optimze_together=True, data_enhance=True,
                                  **psp_options(saved_width(state["state_dict"])))
    if len(groups) == 2:
        # Original Stage-A dual profile, rank=alpha=16, dropout=0.05.
        model.enable_lora()
        model.load_lora(folder / "lora0.pt", bank="0")
        model.enable_stage_a_lora()
    em = model.embedding_manager
    em.prepare_bg_token_embeddings(k_bg=4)
    em.freeze_bg_token_embeddings(True)
    model.training_stage = em.training_stage = "A"
    model.learning_rate = groups[0]["lr"]
    return model.cuda().train(), int(state["global_step"])


def measure(model, dataset, indices, opts, mode, initial_step):
    for module in model.model.modules():
        if isinstance(module, CrossAttention):
            module.use_sdpa = 2 if "sdpa" in mode else 1
        if isinstance(module, ResBlock):
            module.use_checkpoint = "ckpt" in mode
        if isinstance(module, BasicTransformerBlock):
            # Match the original 320-channel UNet's ds <= 2 condition.
            module.checkpoint = "ckpt" in mode and module.norm1.normalized_shape[0] <= 640
    torch.backends.cuda.matmul.allow_tf32 = "tf32" in mode
    model.fused_adam = "fused" in mode
    model.cache_image_posterior = "cache" in mode
    model.first_stage_model.force_fp32_encode = "vae32" in mode
    model.zero_grad(set_to_none=True)
    state = read_state(opts.snapshot / "last.ckpt")
    model.on_load_checkpoint(state)
    model.load_state_dict(state["state_dict"], strict=True)
    optimizer = model.configure_optimizers()
    optimizer.load_state_dict(state["optimizer_states"][0])
    if any(bool(g.get("fused")) != model.fused_adam for g in optimizer.param_groups):
        raise RuntimeError("Restoration changed the selected Adam backend")
    if max(int(s["step"]) for s in optimizer.state.values()) != initial_step:
        raise RuntimeError("Unexpected initial Adam step")
    del state
    gc.collect()
    torch.cuda.empty_cache()
    random.seed(opts.seed)
    np.random.seed(opts.seed)
    torch.manual_seed(opts.seed)
    losses = []

    def step(i):
        batch = default_collate([dataset[j] for j in indices[i]])
        batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled="bf16" in mode):
            loss, _ = model.shared_step(batch)
        loss.backward()
        losses.append(loss.detach())
        if i == 0:
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            if not grads or not torch.stack([g.norm() for g in grads]).isfinite().all():
                raise FloatingPointError("Empty or non-finite gradients")
            sample = torch.cat([g.detach().flatten()[::4096] for g in grads]).float().cpu()
        optimizer.step()
        if i == 0:
            return sample

    sample = step(0)
    for i in range(1, opts.warmup):
        step(i)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for start in range(opts.warmup, len(indices), opts.iters):
        t0 = time.perf_counter()
        for i in range(start, start + opts.iters):
            step(i)
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - t0) / opts.iters)
    peak = torch.cuda.max_memory_allocated() / 2**20
    reserved = torch.cuda.max_memory_reserved() / 2**20
    values = torch.stack(losses).cpu()
    norms = [p.grad.norm() for p in model.parameters() if p.grad is not None]
    if not norms or not torch.stack(norms).isfinite().all():
        raise FloatingPointError("Empty or non-finite gradients")
    last = max(int(s["step"]) for s in optimizer.state.values())
    if last != initial_step + len(indices) or not values.isfinite().all():
        raise RuntimeError("Invalid optimizer progression or non-finite loss")
    median = statistics.median(times)
    # Untimed check of unaugmented projections, so precision changes that
    # alter the actual loss support are visible alongside the timings.
    support = {k[0]: hashlib.sha256(v.float().numpy().tobytes()).hexdigest()
               for k, v in model._lfp_cache.items()}
    return {"ms_groups": times, "median_ms": median, "samples_per_s": 4000 / median,
            "peak_mib": peak, "reserved_mib": reserved, "loss_series": values.tolist(),
            "loss_mean": float(values[opts.warmup:].mean()), "loss_first": values[0].item(),
            "max_adam_step": last, "adam_states": len(optimizer.state),
            "lr": [pg["lr"] for pg in optimizer.param_groups],
            "cached_images": len(model._image_posteriors), "mask_hashes": support}, sample


def main():
    opts = parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one idle GPU with CUDA_VISIBLE_DEVICES")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(opts.seed)
    model, initial = build_model(OmegaConf.load(opts.base), opts.snapshot)
    data = Personalized_mvtec_encoder(opts.data, size=256, data_enhance=True)
    if data.num_images != 24:
        raise ValueError("This comparison uses four ZJU classes with six support images each")
    rng = random.Random(opts.seed)
    indices = [rng.sample(range(len(data)), 4) for _ in range(opts.warmup + opts.groups * opts.iters)]
    indices[0] = [0,6,12,18]
    report = {"device": torch.cuda.get_device_name(0), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "torch": torch.__version__, "cudnn": torch.backends.cudnn.version(), "batch": 4,
              "warmup": opts.warmup, "groups": opts.groups, "iters": opts.iters, "seed": opts.seed,
              "indices_sha256": hashlib.sha256(json.dumps(indices).encode()).hexdigest(),
              "snapshot": str(opts.snapshot.resolve()), "global_step": initial, "runs": {}}
    for mode in opts.modes:
        result, sample = measure(model, data, indices, opts, mode, initial)
        if mode == "baseline":
            reference = sample
        result["grad_sample_n"] = len(sample)
        result["rel_grad_diff"] = float((sample-reference).norm() / reference.norm())
        report["runs"][mode] = result
        opts.out.write_text(json.dumps(report, indent=2) + "\n")
        print(mode, result["median_ms"], "ms/step", result["peak_mib"], "MiB", flush=True)


if __name__ == "__main__":
    main()
