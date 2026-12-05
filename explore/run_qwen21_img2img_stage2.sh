#!/bin/bash
# Run after the 1024 stage has produced checkpoint-5000.
set -euo pipefail
ROOT=/home/train/qwen21_lora
STAGE1="$ROOT/runs/pattern16_img2img_1024_4bit_5k"
STAGE2="$ROOT/runs/pattern16_img2img_2k_finetune_1000"
mkdir -p "$ROOT/logs" "$STAGE2"
for i in $(seq 1 240); do
  if [ -d "$STAGE1/checkpoint-5000" ]; then break; fi
  sleep 300
done
if [ ! -d "$STAGE1/checkpoint-5000" ]; then
  echo "stage1 checkpoint-5000 not found; abort" >&2
  exit 1
fi
if [ -d "$STAGE2/checkpoint-5000" ]; then
  echo "stage2 already initialized" >&2
  exit 0
fi
cp -a "$STAGE1/checkpoint-5000" "$STAGE2/checkpoint-5000"
cd "$ROOT"
PYTHONPATH="$ROOT/pylibs:$ROOT/code/diffusers-main/src" \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=2 \
/opt/venv/bin/python -m accelerate.commands.launch \
  --num_processes=1 --mixed_precision=bf16 --dynamo_backend=no \
  "$ROOT/code/diffusers-main/examples/dreambooth/train_dreambooth_lora_qwenimage21_img2img.py" \
  --pretrained_model_name_or_path="$ROOT/models/Qwen-Image-2.1" \
  --dataset_name="$ROOT/data/pattern16/img2img_dataset" \
  --image_column=image --cond_image_column=cond_image --caption_column=caption \
  --instance_prompt="a photo of a pattern16 fabric. Replace the black masked region with its characteristic thin light scratch defect. Keep the unmasked fabric texture, color, lighting, shadows and camera view unchanged." \
  --output_dir="$STAGE2" --resolution=2048 --train_batch_size=1 \
  --gradient_accumulation_steps=1 --gradient_checkpointing --cache_latents --offload \
  --rank=4 --lora_alpha=4 --learning_rate=5e-5 --lr_scheduler=constant --lr_warmup_steps=0 \
  --max_train_steps=6000 --checkpointing_steps=500 --mixed_precision=bf16 --seed=0 \
  --report_to=tensorboard --skip_final_inference --allow_tf32 \
  --bnb_quantization_config_path="$ROOT/bnb4.json" \
  --resume_from_checkpoint=latest \
  > "$ROOT/logs/pattern16_img2img_2k_finetune_1000.log" 2>&1
