#!/usr/bin/env python3
"""Preview inference for the two pattern16 Qwen2.1 LoRA runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from diffusers import QwenImage21Pipeline

ROOT = Path("/home/solo/qwen21_lora_smoke")
MODEL = "/data/solo/wxd/models/Qwen-Image-2.1"
IMG_LORA = ROOT / "runs/pattern16_img2img_500/pytorch_lora_weights.safetensors"
MASK_LORA = ROOT / "runs/pattern16_mask_t2i_500/pytorch_lora_weights.safetensors"
OUT = ROOT / "runs/pattern16_two_task_preview"
IMG_PROMPT = (
    "a photo of a pattern16 fabric. Replace the black masked region with its "
    "characteristic thin light scratch defect. Keep the unmasked fabric texture, "
    "color, lighting, shadows and camera view unchanged."
)
MASK_PROMPT = "a binary fabric defect mask for pattern16, white defect on black background"
SRC = Path("/data/solo/wxd/data/zju_leaper_native512/fabric")
OUT.mkdir(parents=True, exist_ok=True)


def make_cond(clean: Image.Image, mask_path: Path) -> Image.Image:
    mask = Image.open(mask_path).convert("L")
    if mask.size != clean.size:
        mask = mask.resize(clean.size, Image.Resampling.NEAREST)
    arr = np.asarray(clean.convert("RGB")).copy()
    arr[np.asarray(mask) > 127] = 0
    return Image.fromarray(arr, "RGB")


def main() -> None:
    # held-out anomaly image 007 (first 6 were training)
    target_path = SRC / "test/pattern16/007.jpg"
    mask_path = SRC / "ground_truth/pattern16/007.png"
    target = Image.open(target_path).convert("RGB")
    cond = make_cond(target, mask_path)
    cond.save(OUT / "heldout_007_condition_black.png")

    pipe = QwenImage21Pipeline.from_pretrained(MODEL, dtype=torch.bfloat16)
    pipe.load_lora_weights(str(IMG_LORA))
    pipe.to("cuda")
    gen = torch.Generator("cuda").manual_seed(7)
    edited = pipe(prompt=IMG_PROMPT, image=cond, width=512, height=512,
                  num_inference_steps=20, generator=gen).images[0]
    edited.save(OUT / "img2img_heldout_007.png")
    print("wrote", OUT / "img2img_heldout_007.png")

    pipe.unload_lora_weights()
    pipe.load_lora_weights(str(MASK_LORA))
    masks = []
    for seed in range(4):
        gen = torch.Generator("cuda").manual_seed(seed)
        m = pipe(prompt=MASK_PROMPT, width=512, height=512,
                 num_inference_steps=20, generator=gen).images[0].convert("L")
        arr = (np.asarray(m) > 127).astype(np.uint8) * 255
        path = OUT / f"mask_seed{seed}.png"
        Image.fromarray(arr, "L").save(path)
        masks.append({"seed": seed, "path": str(path), "foreground_pixels": int((arr > 0).sum())})
        print("wrote", path)

    (OUT / "manifest.json").write_text(json.dumps({
        "target": str(target_path), "mask": str(mask_path),
        "condition": str(OUT / "heldout_007_condition_black.png"),
        "img_lora": str(IMG_LORA), "mask_lora": str(MASK_LORA),
        "img_prompt": IMG_PROMPT, "mask_prompt": MASK_PROMPT, "masks": masks,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
