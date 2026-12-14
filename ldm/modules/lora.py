"""Dual-bank LoRA layers for attention linears (PEFT/Qwen style).

Bank ``0`` is the background adapter trained in Stage-0 and frozen in
Stage-A.  Bank ``A`` is the anomaly adapter trained in Stage-A.

        y = W0 x + scale0 * B0 A0 x + scaleA * BA AA x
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

        # Stage-0 / background bank.
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # Stage-A / anomaly bank, created later.
        self.has_stage_a = False
        self.lora_A_stage_a = None
        self.lora_B_stage_a = None
        self.scale_stage_a = 0.0
        self.dropout_stage_a = None

    def add_stage_a_adapter(self, rank=16, alpha=16.0, dropout=0.05):
        if self.has_stage_a:
            return
        self.rank_stage_a = int(rank)
        self.alpha_stage_a = float(alpha)
        self.scale_stage_a = self.alpha_stage_a / max(1, self.rank_stage_a)
        self.dropout_stage_a = nn.Dropout(float(dropout))
        self.lora_A_stage_a = nn.Parameter(
            torch.empty(self.rank_stage_a, self.base.in_features))
        self.lora_B_stage_a = nn.Parameter(
            torch.zeros(self.base.out_features, self.rank_stage_a))
        nn.init.kaiming_uniform_(self.lora_A_stage_a, a=math.sqrt(5))
        self.has_stage_a = True
        self.to(device=self.base.weight.device, dtype=self.base.weight.dtype)

    def forward(self, x):
        # x: [..., in_features]
        base_output = self.base(x)
        h = F.linear(self.dropout(x), self.lora_A)
        out = base_output + self.scale * F.linear(h, self.lora_B)
        if self.has_stage_a:
            h_a = F.linear(self.dropout_stage_a(x), self.lora_A_stage_a)
            out = out + self.scale_stage_a * F.linear(
                h_a, self.lora_B_stage_a)
        return out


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
        parent_name, _, attr = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        lora = LoRALinear(child, rank, alpha, dropout)
        # Newly created Parameters default to CPU; match the frozen base layer.
        lora = lora.to(device=child.weight.device, dtype=child.weight.dtype)
        setattr(parent, attr, lora)
        replaced.append(name)
    return replaced


def add_stage_a_adapters(module, rank=16, alpha=16.0, dropout=0.05):
    """Add the trainable Stage-A bank to every injected LoRALinear."""
    added = []
    for name, child in module.named_modules():
        if isinstance(child, LoRALinear):
            child.add_stage_a_adapter(rank, alpha, dropout)
            added.append(name)
    return added


def _param_names(bank):
    if str(bank).lower() == "a":
        return (".lora_A_stage_a", ".lora_B_stage_a")
    return (".lora_A", ".lora_B")


def lora_parameters(module, bank="0"):
    suffixes = _param_names(bank)
    return [p for n, p in module.named_parameters()
            if n.endswith(suffixes[0]) or n.endswith(suffixes[1])]


def lora_state_dict(module, bank="0"):
    suffixes = _param_names(bank)
    return {n: p.detach().cpu() for n, p in module.named_parameters()
            if n.endswith(suffixes[0]) or n.endswith(suffixes[1])}


def freeze_lora_bank(module, bank="0", freeze=True):
    for p in lora_parameters(module, bank):
        p.requires_grad_(not freeze)


def load_lora_state_dict(module, state):
    missing, unexpected = module.load_state_dict(state, strict=False)
    return missing, unexpected
