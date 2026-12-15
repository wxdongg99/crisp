# Qwen2.1 L20X machine setup

## Host

- SSH wrapper: `ssh-l20x`
- Target: `root@139.224.222.61:8028`
- 8 x NVIDIA L20X (about 143GB each, shared host)

## Project layout

```text
/cpfs01/wxd/                         # personal folder
/cpfs01/wxd/new_crisp_highres/       # project / repository copy
  models/Qwen-Image-2.1/             # 33GB full model
  data/pattern16/                    # 6 img2img samples
  runs/                              # training outputs
  logs/                              # logs
  vendor/diffusers-main/             # official diffusers source
```

Conda environment:

```text
/cpfs01/wxd/conda_envs/qwen21_l20x
```

The environment clones the existing `hf_video` conda env (torch 2.11.0+cu128,
transformers 5.17.0, accelerate, safetensors), then adds diffusers 0.44.0.dev0
from the repository source, peft 0.22.0, datasets 4.7.0, tensorboard and
bitsandbytes 0.50.2.

## Model/data

- Model source: HF mirror `hf-mirror.com/Qwen/Qwen-Image-2.1`, same 29 files.
- Img2img data: `image` target, `cond_image` GT-mask region painted black,
  caption pattern16 instruction. Six images, 512 source resolution.
- Parquet paths are rewritten to the L20X project path.

## 2K img2img run

- GPU: GPU7 (shared host; 4bit transformer, bf16 compute).
- Why 4bit: full bf16 OOM on the currently free GPU memory; 4bit fits.
- Resolution 2048, rank 4, batch 1, gradient checkpointing, cached latents,
  offload, 5000 steps, checkpoint every 500.
- Output: `runs/pattern16_img2img_2k_4bit_5k/`
- Log: `logs/pattern16_img2img_2k_4bit_5k.log`
- Smoke: 1 step, 16.36 s/it, loss 0.0722.
- Full run: resumed from the smoke checkpoint-1 at 16.25 s/it.


## Native bf16 update

The earlier 4bit L20X run was stopped after checkpoint-500 to try the native
precision path.  After another user released GPU memory, a full bf16 smoke
(no 4bit, no offload) completed one 2K img2img step successfully with about
42GB used on a 143GB L20X.  The 5k native-bf16 run was then launched from the
smoke checkpoint-1:

- output: `runs/pattern16_img2img_2k_bf16_5k/`
- log: `logs/pattern16_img2img_2k_bf16_5k.log`
- config: 2048, bf16, rank 4, batch 1, gradient checkpointing, cached latents,
  5000 steps, checkpoint every 500, no quantization / no offload.
- initial measured speed: about 7.8 s/it, memory about 42GB.
