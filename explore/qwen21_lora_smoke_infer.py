"""Smoke inference for the official Qwen-Image-2.1 DreamBooth LoRA.

Run with the local diffusers main source:
  PYTHONPATH=/home/solo/qwen21_lora_smoke/diffusers_src/diffusers-main/src \
  CUDA_VISIBLE_DEVICES=0 python explore/qwen21_lora_smoke_infer.py
"""
import json
import os
from pathlib import Path

import torch
from diffusers import QwenImage21Pipeline

MODEL = "/data/solo/wxd/models/Qwen-Image-2.1"
LORA = "/home/solo/qwen21_lora_smoke/runs/pattern16_smoke/pytorch_lora_weights.safetensors"
OUT = Path("/home/solo/qwen21_lora_smoke/runs/pattern16_smoke/inference")
PROMPT = "a photo of a fabric anomaly pattern16"

OUT.mkdir(parents=True, exist_ok=True)
pipe = QwenImage21Pipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
pipe.load_lora_weights(LORA)
pipe.to("cuda")
pipe.set_progress_bar_config(disable=True)

records = []
for name, seed in [("lora_seed0", 0), ("lora_seed1", 1)]:
    generator = torch.Generator("cuda").manual_seed(seed)
    image = pipe(
        PROMPT,
        width=512,
        height=512,
        num_inference_steps=20,
        generator=generator,
    ).images[0]
    path = OUT / f"{name}.png"
    image.save(path)
    records.append({"name": name, "seed": seed, "path": str(path)})
    print("wrote", path, flush=True)

# Same prompt without LoRA, for a quick qualitative baseline.
pipe.unload_lora_weights()
generator = torch.Generator("cuda").manual_seed(0)
image = pipe(PROMPT, width=512, height=512, num_inference_steps=20, generator=generator).images[0]
path = OUT / "base_seed0.png"
image.save(path)
records.append({"name": "base_seed0", "seed": 0, "path": str(path)})
print("wrote", path, flush=True)

(OUT / "manifest.json").write_text(json.dumps({
    "model": MODEL,
    "lora": LORA,
    "prompt": PROMPT,
    "resolution": 512,
    "steps": 20,
    "records": records,
}, indent=2), encoding="utf-8")
print(OUT / "manifest.json")
