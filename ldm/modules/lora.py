"""Minimal LoRA layers for attention linears, PEFT/Qwen-Image style.

The injected layer is frozen; only A/B matrices are trainable.
Scaling follows PEFT: alpha / rank.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0,
                 dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / max(1, self.rank)
        self.dropout = nn.Dropout(float(dropout))

        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        # x: [..., in_features]
        base_output = self.base(x)  # [..., out_features]
        # A projects x to rank r: [..., in_features] -> [..., r]
        lora_hidden = F.linear(self.dropout(x), self.lora_A)
        # B projects rank r back to out_features: [..., r] -> [..., out_features]
        lora_delta = F.linear(lora_hidden, self.lora_B)
        return base_output + self.scale * lora_delta


def inject_lora(module, rank=16, alpha=16.0, dropout=0.05,
                targets=("to_q", "to_k", "to_v", "to_out.0")):
    """Replace matching ``nn.Linear`` children with ``LoRALinear`` in-place."""
    replaced = []
    targets = tuple(targets)
    for name, child in list(module.named_modules()):
        if not isinstance(child, nn.Linear):
            continue
        if not any(name == t or name.endswith("." + t) for t in targets):
            continue
        # Locate the direct parent and attribute name.
        parent_name, _, attr = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        lora = LoRALinear(child, rank, alpha, dropout)
        # Newly created Parameters default to CPU; match the frozen base layer.
        lora = lora.to(device=child.weight.device, dtype=child.weight.dtype)
        setattr(parent, attr, lora)
        replaced.append(name)
    return replaced


def lora_parameters(module):
    return [p for n, p in module.named_parameters()
            if ".lora_A" in n or ".lora_B" in n]


def lora_state_dict(module):
    return {n: p.detach().cpu() for n, p in module.named_parameters()
            if ".lora_A" in n or ".lora_B" in n}


def load_lora_state_dict(module, state):
    missing, unexpected = module.load_state_dict(state, strict=False)
    return missing, unexpected
