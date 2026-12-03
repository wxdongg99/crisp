#!/usr/bin/env python3
"""Build pattern16 smoke data for Qwen2.1 img2img LoRA + mask T2I LoRA.

img2img sample:
  image      = original anomaly image
  cond_image = same image, GT mask region painted pure black
  caption    = class-specific instruction

mask T2I sample:
  mask PNG   = white defect on black RGB background
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from datasets import Dataset, Features, Image as HFImage, Value
from PIL import Image

ROOT = Path("/home/solo/qwen21_lora_smoke")
SRC_IMG = Path("/data/solo/wxd/data/zju_leaper_native512/fabric/test/pattern16")
SRC_MASK = Path("/data/solo/wxd/data/zju_leaper_native512/fabric/ground_truth/pattern16")
OUT = ROOT / "data" / "pattern16"
TARGET_DIR = OUT / "target"
COND_DIR = OUT / "cond_black"
MASK_DIR = OUT / "mask_white"
DS_DIR = OUT / "img2img_dataset"

CAPTION = (
    "a photo of a pattern16 fabric. Replace the black masked region with its "
    "characteristic thin light scratch defect. Keep the unmasked fabric texture, "
    "color, lighting, shadows and camera view unchanged."
)
MASK_PROMPT = (
    "a binary fabric defect mask for pattern16, white defect on black background"
)


def main() -> None:
    for p in (TARGET_DIR, COND_DIR, MASK_DIR, DS_DIR / "data"):
        p.mkdir(parents=True, exist_ok=True)

    images = sorted(SRC_IMG.glob("*.jpg"))[:6]
    if len(images) != 6:
        raise SystemExit(f"expected 6 images, found {len(images)}")

    rows = []
    for img_path in images:
        stem = img_path.stem
        mask_path = SRC_MASK / f"{stem}.png"
        if not mask_path.exists():
            raise SystemExit(f"missing mask: {mask_path}")

        target = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        if target.size != mask.size:
            mask = mask.resize(target.size, Image.Resampling.NEAREST)

        arr = np.asarray(target).copy()
        m = np.asarray(mask) > 127
        arr[m] = 0
        cond = Image.fromarray(arr, "RGB")

        target_out = TARGET_DIR / f"{stem}.png"
        cond_out = COND_DIR / f"{stem}.png"
        target.save(target_out)
        cond.save(cond_out)

        # T2I mask target: white defect on black, RGB, opaque
        mask_rgb = np.zeros((*m.shape, 3), dtype=np.uint8)
        mask_rgb[m] = 255
        mask_out = MASK_DIR / f"{stem}.png"
        Image.fromarray(mask_rgb, "RGB").save(mask_out)

        rows.append(
            {
                "image": str(target_out),
                "cond_image": str(cond_out),
                "caption": CAPTION,
            }
        )

    features = Features(
        {
            "image": HFImage(),
            "cond_image": HFImage(),
            "caption": Value("string"),
        }
    )
    ds = Dataset.from_dict(
        {
            "image": [r["image"] for r in rows],
            "cond_image": [r["cond_image"] for r in rows],
            "caption": [r["caption"] for r in rows],
        },
        features=features,
    )
    parquet = DS_DIR / "data" / "train-00000-of-00001.parquet"
    ds.to_parquet(str(parquet))

    info = {
        "dataset_name": "pattern16_qwen21_lora_smoke",
        "config_name": "default",
        "version": {"version_str": "0.0.0"},
        "splits": {"train": {"name": "train", "num_examples": len(rows), "num_bytes": parquet.stat().st_size}},
        "features": {
            "image": {"_type": "Image"},
            "cond_image": {"_type": "Image"},
            "caption": {"_type": "Value", "dtype": "string"},
        },
    }
    (DS_DIR / "dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (OUT / "manifest.json").write_text(
        json.dumps(
            {
                "source_images": [str(p) for p in images],
                "caption": CAPTION,
                "mask_prompt": MASK_PROMPT,
                "condition": "target image with GT mask region set to RGB (0,0,0)",
                "target": "original anomaly image",
                "mask_t2i": "white GT mask on black RGB",
                "n": len(rows),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} samples")
    print(f"img2img dataset: {DS_DIR}")
    print(f"mask t2i dir:    {MASK_DIR}")
    print(f"mask prompt:     {MASK_PROMPT}")


if __name__ == "__main__":
    main()
