#!/usr/bin/env python3
"""CPU parity test for checkpointed vs non-checkpointed attention + LoRA."""
import argparse
import torch

from ldm.modules.attention import BasicTransformerBlock
from ldm.modules.lora import inject_lora


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True)
    ap.add_argument("--prefix", default="input_blocks.1.1.transformer_blocks.0.")
    ap.add_argument("--dim", type=int, default=320)
    ap.add_argument("--context_dim", type=int, default=1280)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=64)
    args = ap.parse_args()

    torch.manual_seed(0)
    block = BasicTransformerBlock(
        args.dim, args.heads, args.dim // args.heads,
        context_dim=args.context_dim, checkpoint=False).eval()
    inject_lora(block, rank=16, alpha=16.0, dropout=0.0)

    raw = torch.load(args.lora, map_location="cpu", weights_only=True)
    state = {k[len(args.prefix):]: v for k, v in raw.items()
             if k.startswith(args.prefix)}
    missing, unexpected = block.load_state_dict(state, strict=False)
    assert not unexpected, unexpected
    print(f"loaded actual LoRA tensors={len(state)} missing={len(missing)}")

    x = torch.randn(2, args.tokens, args.dim, requires_grad=True)
    ctx = torch.randn(2, 77, args.context_dim, requires_grad=True)

    def run(checkpoint):
        block.zero_grad(set_to_none=True)
        x.grad = None
        ctx.grad = None
        block.checkpoint = checkpoint
        y = block(x, context=ctx)
        y.square().mean().backward()
        grads = {n: p.grad.detach().clone() for n, p in block.named_parameters()
                 if p.grad is not None and ("lora_A" in n or "lora_B" in n)}
        return y.detach(), grads

    y0, g0 = run(False)
    y1, g1 = run(True)
    print("output max abs diff", (y0 - y1).abs().max().item())
    print("output allclose", torch.allclose(y0, y1, atol=1e-6, rtol=1e-5))
    worst = 0.0
    for n in g0:
        d = (g0[n] - g1[n]).abs().max().item()
        worst = max(worst, d)
    print("grad tensors", len(g0), "worst grad diff", worst)
    assert torch.allclose(y0, y1, atol=1e-6, rtol=1e-5)
    assert worst < 1e-5
    print("CHECKPOINT_CPU_PARITY_OK")


if __name__ == "__main__":
    main()
