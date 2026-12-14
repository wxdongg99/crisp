#!/usr/bin/env python3
"""CPU checks: frozen LoRA has no dropout; merging bank0 is exact."""
import torch
from ldm.modules.lora import LoRALinear, freeze_lora_bank, merge_lora_bank0

lora_path = "/home/cc/crisp_rerun_20261214/logs/stage0_lora_fixed/anomaly-checkpoints/checkpoints/lora.pt"
raw = torch.load(lora_path, map_location="cpu", weights_only=True)
prefix = "input_blocks.1.1.transformer_blocks.0.attn2.to_q."
a = raw[prefix + "lora_A"]
b = raw[prefix + "lora_B"]

torch.manual_seed(0)
base = torch.nn.Linear(a.shape[1], b.shape[0], bias=False)
layer = LoRALinear(base, rank=16, alpha=16.0, dropout=1.0)
with torch.no_grad():
    layer.lora_A.copy_(a)
    layer.lora_B.copy_(b)

# Frozen background bank must be deterministic even in train() mode.
freeze_lora_bank(layer, bank="0", freeze=True)
layer.train()
x = torch.randn(4, a.shape[1])
y1 = layer(x)
y2 = layer(x)
print("frozen_train_dropout_output_diff", (y1 - y2).abs().max().item())
assert torch.equal(y1, y2)

# Eval/merge equivalence for the bank-0 update.
layer.eval()
y_before = layer(x).detach()
merge_lora_bank0(layer)
y_after = layer(x).detach()
print("merge_output_max_abs_diff", (y_before - y_after).abs().max().item())
assert torch.allclose(y_before, y_after, atol=1e-6, rtol=1e-5)
print("FROZEN_DROPOUT_AND_MERGE_OK")
