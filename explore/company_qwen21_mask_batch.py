#!/usr/bin/env python3
"""Generate N mask samples from the pattern16 mask T2I 5k LoRA (4-bit)."""
import argparse, json, time
from pathlib import Path
import torch
from PIL import Image
from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration
from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel

MODEL = "/home/train/qwen21_lora/models/Qwen-Image-2.1"
LORA = "/home/train/qwen21_lora/runs/pattern16_mask_t2i_4bit_5k"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--total", type=int, default=500)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    print(f"shard={args.shard}/{args.num_shards} loading text encoder", flush=True)
    te = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, subfolder="text_encoder", quantization_config=bnb, dtype=torch.bfloat16)
    print("loading transformer", flush=True)
    tr = QwenImage21Transformer2DModel.from_pretrained(MODEL, subfolder="transformer", quantization_config=bnb, dtype=torch.bfloat16)
    print("loading pipeline", flush=True)
    pipe = QwenImage21Pipeline.from_pretrained(MODEL, transformer=tr, text_encoder=te, torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(LORA, weight_name="pytorch_lora_weights.safetensors")
    pipe.enable_model_cpu_offload()
    prompt = "a binary fabric defect mask for pattern16, white defect on black background"
    neg = "color, fabric texture, photograph, gray background"
    idxs = list(range(args.shard, args.total, args.num_shards))
    print(f"shard={args.shard} samples={len(idxs)}", flush=True)
    meta = []
    t_start = time.time()
    for n, i in enumerate(idxs):
        g = torch.Generator(device="cpu").manual_seed(args.seed + i)
        t0 = time.time()
        img = pipe(prompt=prompt, negative_prompt=neg, width=args.size, height=args.size,
                   num_inference_steps=args.steps, true_cfg_scale=4.0,
                   generator=g, output_resolution=args.size).images[0]
        p = out / f"pattern16_mask_{i:04d}.png"
        img.save(p)
        meta.append({"index": i, "seed": args.seed + i, "path": str(p), "seconds": round(time.time()-t0, 3)})
        if (n+1) % 10 == 0:
            print(f"shard={args.shard} {n+1}/{len(idxs)} elapsed={time.time()-t_start:.0f}s", flush=True)
    (out / f"meta_shard_{args.shard}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"shard={args.shard} done {len(meta)} in {time.time()-t_start:.0f}s", flush=True)

if __name__ == "__main__":
    main()
