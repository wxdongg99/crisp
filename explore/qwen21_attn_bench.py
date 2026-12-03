#!/usr/bin/env python3
"""Benchmark Qwen2.1 2K transformer attention backends.

This intentionally measures the full transformer forward+backward at 2048x2048
(128x128 latent tokens), not just the attention kernel.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from diffusers import QwenImage21Transformer2DModel
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21FlexAttnProcessor
from peft import LoraConfig

MODEL = "/data/solo/wxd/models/Qwen-Image-2.1"
DEV = "cuda"


def build_inputs(n_blocks=1):
    # 2048x2048 / 16 = 128x128 latents; Qwen2.1 consumes them unpatched.
    h = w = 128
    n_img = h * w
    text_len = 24
    hidden = torch.randn(1, n_blocks * n_img, 64, device=DEV, dtype=torch.bfloat16)
    text = torch.randn(1, text_len, 4096, device=DEV, dtype=torch.bfloat16)
    img_mask = torch.zeros(1, text_len + n_blocks * (n_img // 4), dtype=torch.bool, device=DEV)
    img_mask[:, text_len:] = True
    kwargs = dict(
        hidden_states=hidden,
        encoder_hidden_states=text,
        timestep=torch.tensor([0.5], device=DEV),
        img_shapes=[[(1, h, w)] * n_blocks],
        img_mask=img_mask,
        encoder_hidden_states_mask=torch.ones(1, text_len, dtype=torch.bool, device=DEV),
        return_dict=True,
    )
    return kwargs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sdpa", "flex", "flash4"], required=True)
    ap.add_argument("--blocks", type=int, default=1, choices=[1, 2])
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.cuda.set_device(0)
    print("mode", args.mode, "compile", args.compile, "gpu", torch.cuda.get_device_name(0), flush=True)
    t0 = time.time()
    model = QwenImage21Transformer2DModel.from_pretrained(
        MODEL, subfolder="transformer", dtype=torch.bfloat16
    ).to(DEV)
    print("load_s", round(time.time() - t0, 2), "params", sum(p.numel() for p in model.parameters()), flush=True)

    if args.mode == "flex":
        for block in model.transformer_blocks:
            block.attn.processor = QwenImage21FlexAttnProcessor()
    elif args.mode == "flash4":
        # Offline cache points at the exact downloaded commit, so avoid Hub
        # branch/version resolution in kernels._versions.
        import diffusers.models.attention_dispatch as ad
        cfg = ad._HUB_KERNELS_REGISTRY[ad.AttentionBackendName.FLASH_4_HUB]
        # Load the exact kernel from the locally synced HF snapshot. This avoids
        # snapshot_download's Hub tree lookup entirely.
        from pathlib import Path
        from kernels import get_local_kernel
        snap = os.environ["FA4_LOCAL_SNAPSHOT"]
        kernel_module = get_local_kernel(Path(snap), "flash_attn4")
        cfg.kernel_fn = getattr(kernel_module, cfg.function_attr)
        cfg.revision = os.environ.get("FA4_REVISION")
        cfg.version = None
        for block in model.transformer_blocks:
            block.attn.set_attention_backend("flash_4_hub")
    else:
        # default QwenImage21AttnProcessor -> SDPA
        pass

    if args.compile:
        t0 = time.time()
        model = torch.compile(model, mode="default", fullgraph=False)
        print("compile_wrap_s", round(time.time() - t0, 2), flush=True)

    model.train()
    model.enable_gradient_checkpointing()
    # Match the LoRA training regime: freeze the base and train only adapters,
    # so backward exercises the attention kernels without materializing full 7B gradients.
    for p in model.parameters():
        p.requires_grad_(False)
    model.add_adapter(LoraConfig(
        r=4, lora_alpha=4, lora_dropout=0.0,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    ))
    trainable = [p for p in model.parameters() if p.requires_grad]
    print("trainable_params", sum(p.numel() for p in trainable), flush=True)
    kwargs = build_inputs(args.blocks)
    times = []
    peak_alloc = []
    peak_reserved = []
    try:
        for i in range(args.warmup + args.iters):
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.time()
            out = model(**kwargs).sample
            torch.cuda.synchronize()
            fwd = time.time() - t0
            loss = out.float().pow(2).mean()
            t1 = time.time()
            loss.backward()
            torch.cuda.synchronize()
            bwd = time.time() - t1
            peak_alloc.append(torch.cuda.max_memory_allocated() / 2**30)
            peak_reserved.append(torch.cuda.max_memory_reserved() / 2**30)
            if i >= args.warmup:
                times.append({"forward_s": fwd, "backward_s": bwd})
            print(f"iter={i} fwd={fwd:.3f}s bwd={bwd:.3f}s peak_alloc={peak_alloc[-1]:.1f}GiB peak_reserved={peak_reserved[-1]:.1f}GiB", flush=True)
            del out, loss
        result = {
            "mode": args.mode, "compile": args.compile, "ok": True,
            "warmup": args.warmup, "iters": args.iters, "blocks": args.blocks,
            "times": times,
            "peak_alloc_gib": max(peak_alloc),
            "peak_reserved_gib": max(peak_reserved),
        }
    except Exception as e:
        result = {"mode": args.mode, "compile": args.compile, "ok": False,
                  "error_type": type(e).__name__, "error": str(e)[:2000]}
        print("BENCH_ERROR", json.dumps(result), flush=True)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
