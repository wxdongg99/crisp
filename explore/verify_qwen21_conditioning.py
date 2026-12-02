"""Real-code probe: Qwen-Image 2.1 has no per-block cross-attention (attn2).

Text is projected once by txt_in, concatenated with image tokens into one joint
sequence, and every one of the 32 blocks runs ONE self-attention over that
joint sequence. This prints module names, attention counts, and the token
length seen by every block's attention module.

Run on the B300 qwen env:
  CUDA_VISIBLE_DEVICES=0 /data/solo/wxd/envs/qwen21_py310/bin/python \
      explore/verify_qwen21_conditioning.py
"""
import torch
from diffusers import QwenImage21Transformer2DModel
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Attention

MODEL = "/data/solo/wxd/models/Qwen-Image-2.1"
cfg = QwenImage21Transformer2DModel.load_config(MODEL, subfolder="transformer")
model = QwenImage21Transformer2DModel.from_config(cfg).to("cuda", dtype=torch.bfloat16).eval()

print("BLOCK0 CHILDREN:", [n for n, _ in model.transformer_blocks[0].named_children()])
print("ATTN2/CROSS NAMES:", [n for n, _ in model.named_modules() if "attn2" in n.lower() or "cross" in n.lower()])
print("N attention modules:", sum(isinstance(m, QwenImage21Attention) for _, m in model.named_modules()))
print("N transformer blocks:", len(model.transformer_blocks))

B, L, HW = 1, 5, 4
text = torch.randn(B, L, 4096, device="cuda", dtype=torch.bfloat16)
hidden = torch.randn(B, HW, 64, device="cuda", dtype=torch.bfloat16)
img_mask = torch.tensor([[False] * L + [True]], device="cuda")  # 4 target tokens = 1 VLM slot
img_shapes = [[(1, 2, 2)]]
seen = []

def pre_hook(_mod, args, kwargs):
    x = kwargs.get("hidden_states", args[0] if args else None)
    seen.append(tuple(x.shape))

hooks = [m.attn.register_forward_pre_hook(pre_hook, with_kwargs=True) for m in model.transformer_blocks]
with torch.no_grad():
    out = model(
        hidden_states=hidden,
        encoder_hidden_states=text,
        timestep=torch.tensor([0.5], device="cuda"),
        img_shapes=img_shapes,
        img_mask=img_mask,
        encoder_hidden_states_mask=torch.ones(B, L, dtype=torch.bool, device="cuda"),
        return_dict=True,
    ).sample
for hook in hooks:
    hook.remove()

print("OUTPUT:", tuple(out.shape))
print("SELF-ATTN INPUT SHAPES first/mid/last:", seen[:3], seen[15:18], seen[-2:])
print("N hooks:", len(seen), "unique token lengths:", sorted({s[1] for s in seen}))
print("expected joint length:", L + HW)
