#!/usr/bin/env python3
"""Local 24GB 4-bit inference for the mask T2I LoRA smoke."""
import argparse, os, time
from pathlib import Path
import torch
from PIL import Image
from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration
from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel

MODEL = "/media/cc/U2-Server/crisp-storage/models/Qwen-Image-2.1"
LORA = "/home/cc/Documents/new_crisp_highres/local_smoke/run_500"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/cc/Documents/new_crisp_highres/local_smoke/infer_mask")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--num", type=int, default=4)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)

    print("loading text encoder 4bit", flush=True)
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, subfolder="text_encoder", quantization_config=bnb, dtype=torch.bfloat16
    )
    print("loading transformer 4bit", flush=True)
    transformer = QwenImage21Transformer2DModel.from_pretrained(
        MODEL, subfolder="transformer", quantization_config=bnb, dtype=torch.bfloat16
    )
    print("loading pipeline", flush=True)
    pipe = QwenImage21Pipeline.from_pretrained(
        MODEL, transformer=transformer, text_encoder=text_encoder, torch_dtype=torch.bfloat16
    )
    print("loading lora", flush=True)
    pipe.load_lora_weights(LORA, weight_name="pytorch_lora_weights.safetensors")
    pipe.enable_model_cpu_offload()
    print("ready", flush=True)

    prompt = "a binary fabric defect mask for pattern16, white defect on black background"
    neg = "color, fabric texture, photograph, gray background"
    for i in range(args.num):
        g = torch.Generator(device="cpu").manual_seed(args.seed + i)
        t0 = time.time()
        image = pipe(
            prompt=prompt, negative_prompt=neg,
            width=args.size, height=args.size,
            num_inference_steps=args.steps, true_cfg_scale=4.0,
            output_resolution=args.size,
            generator=g,
        ).images[0]
        p = out / f"mask_{i:02d}.png"
        image.save(p)
        print(f"saved {p} in {time.time()-t0:.1f}s", flush=True)

    ims = [Image.open(out / f"mask_{i:02d}.png").convert("RGB") for i in range(args.num)]
    w, h = ims[0].size
    grid = Image.new("RGB", (w*args.num, h))
    for i, im in enumerate(ims): grid.paste(im, (i*w, 0))
    grid.save(out / "grid.jpg", quality=92)
    print("grid", out / "grid.jpg", flush=True)

if __name__ == "__main__":
    main()
