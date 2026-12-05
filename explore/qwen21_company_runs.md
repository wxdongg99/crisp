# Qwen2.1 company-server runs

This note records the non-secret operational details of the Qwen2.1 runs moved
to the company Netbird server.  It intentionally contains no passwords, keys,
tokens, model weights, or generated datasets.

## Host / paths

- Host nickname: `u-wxd` (RTX 4090 48GB x8, Ada / SM 8.9)
- SSH entry: Netbird `10.10.20.50`, user `wxd` (password prompt)
- Base model: `/home/train/qwen21_lora/models/Qwen-Image-2.1`
- Diffusers source: `/home/train/qwen21_lora/code/diffusers-main`
  (copy of local `vendor/diffusers-main`, no custom patch)
- Extra Python libs: `/home/train/qwen21_lora/pylibs`
- Data: `/home/train/qwen21_lora/data/`
- Runs: `/home/train/qwen21_lora/runs/`
- Logs: `/home/train/qwen21_lora/logs/`
- Generated masks: `/home/train/qwen21_lora/masks_5k_500/`

## Code in this repository

- `explore/local_qwen21_mask_infer.py`: local 4bit LoRA inference diagnostic.
- `explore/company_qwen21_mask_batch.py`: sharded 500-mask generator.
- `explore/prepare_qwen_lora_data.py`: base dataset builder.  The company
  variant only changed source/output roots and rewrote parquet image paths to
  the remote paths; it is operational data prep, not model code.
- `explore/qwen21_attn_bench.py`: 2K attention-backend benchmark.

## Mask T2I

- LoRA: pattern16 mask T2I, rank 4, 4bit transformer, 512, 5000 steps.
- Output: `runs/pattern16_mask_t2i_4bit_5k/`.
- 5k generation: 4 images via `local_qwen21_mask_infer.py`.
- 500-mask batch: 4 shards on GPU 0/1/5/6, 512, 30 steps, seed 20261205.

## 2K img2img

- Dataset: pattern16 first 6 anomaly images.
- `image`: original anomaly image
- `cond_image`: same image with GT mask region set to black
- `caption`: fixed pattern16 instruction
- Resolution 2048, 4bit transformer, rank 4, batch 1, gradient checkpointing,
  cached latents, 5000 optimizer steps, checkpoint every 500.
- Official script used without modification:
  `train_dreambooth_lora_qwenimage21_img2img.py`
- Run directory: `runs/pattern16_img2img_2k_4bit_5k/`
- Log: `logs/pattern16_img2img_2k_4bit_5k.log`
- Single-GPU measured speed: about 35 s/step; ~47 h ETA.

## Git history relevant to this work

- `1f10272` — Qwen2.1 2K attention backends: SDPA/Flex/FA4 blockers
- `fd21773` — FlashAttention4 offline kernel and blockers
- This commit — company mask generation / run notes


## Staged 1024 -> 2K schedule

- Stage 1: `runs/pattern16_img2img_1024_4bit_5k/`, resolution 1024, 5000 steps.
- Stage 2: `runs/pattern16_img2img_2k_finetune_1000/`, resolution 2048,
  initialized from stage-1 `checkpoint-5000`, 1000 additional steps
  (steps 5001..6000), learning rate 5e-5.
- Stage-2 launcher: `explore/run_qwen21_img2img_stage2.sh`.
