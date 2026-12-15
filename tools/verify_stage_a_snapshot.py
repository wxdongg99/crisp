"""Check a trusted local CRISP Stage-A snapshot against its Lightning checkpoint."""
import argparse
import json
from pathlib import Path

import torch


def _read(path):
    # EmbeddingManager.save serializes a ParameterDict. Only load trusted runs.
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False)


def _match(label, expected, actual):
    if not expected or set(expected) != set(actual):
        raise ValueError(f"{label} keys differ or are empty")
    for key, tensor in expected.items():
        if tensor.dtype != actual[key].dtype or not torch.equal(tensor, actual[key]):
            raise ValueError(f"{label} differs from checkpoint at {key}")
    return len(expected)


def verify_snapshot(root, mode, step):
    root = Path(root)
    ckpt = _read(root / "last.ckpt")
    if ckpt.get("global_step") != step or step <= 0:
        raise ValueError(f"expected step {step}, got {ckpt.get('global_step')}")
    if not {"epoch", "callbacks", "lr_schedulers", "state_dict"} <= ckpt.keys():
        raise ValueError("incomplete Lightning checkpoint")
    if len(ckpt.get("optimizer_states", [])) != 1:
        raise ValueError("expected one Adam optimizer")
    opt = ckpt["optimizer_states"][0]
    state = opt["state"]
    groups = opt["param_groups"]
    if len(groups) != {"normal": 1, "dual": 2}[mode]:
        raise ValueError(f"wrong optimizer groups for {mode}")
    for group in groups:
        # Class tokens can be absent in a batch. PSP and active LoRA update every step.
        steps = []
        for key in group["params"]:
            item = state.get(key, {})
            if not {"exp_avg", "exp_avg_sq", "step"} <= item.keys():
                raise ValueError(f"incomplete Adam state at parameter {key}")
            steps.append(int(item["step"]))
        if not steps or max(steps) != step or min(steps) < 1:
            raise ValueError(f"Adam steps disagree with global_step {step}")

    sd = ckpt["state_dict"]

    def subset(prefix, suffixes=None):
        return {k[len(prefix):]: v for k, v in sd.items()
                if k.startswith(prefix) and (not suffixes or k.endswith(suffixes))}

    bank0 = subset("model.diffusion_model.", (".lora_A", ".lora_B"))
    bank_a = subset("model.diffusion_model.", (".lora_A_stage_a", ".lora_B_stage_a"))
    if mode == "normal" and (bank0 or bank_a or list(root.glob("lora*.pt"))):
        raise ValueError("unexpected LoRA in normal snapshot")
    counts = {}
    if mode == "dual":
        if {k + "_stage_a" for k in bank0} != set(bank_a):
            raise ValueError("LoRA banks have different target layers")
        for filename, bank in (("lora0.pt", bank0), ("loraA.pt", bank_a), ("lora.pt", bank_a)):
            counts[filename] = _match(filename, bank, _read(root / filename))

    em = _read(root / "embeddings.pt")
    for key, name in (("string_to_param", "string_to_param_dict"),
                      ("bg_token_embeddings", "bg_token_embeddings")):
        counts[key] = _match(key, subset("embedding_manager." + name + "."), em[key])
    if any(t.shape[0] != em["bg_token_k"] for t in em["bg_token_embeddings"].values()):
        raise ValueError("inconsistent bg_token_k")
    counts["spatial_encoder.pt"] = _match(
        "PSP", subset("embedding_manager.spatial_encoder_model."), _read(root / "spatial_encoder.pt"))
    return {"mode": mode, "global_step": step, "epoch": ckpt["epoch"],
            "model_tensors": len(sd), "adam_states": len(state),
            "matched_tensors": counts, "lightning": ckpt.get("pytorch-lightning_version")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=["normal", "dual"])
    parser.add_argument("step", type=int)
    args = parser.parse_args()
    print(json.dumps(verify_snapshot(args.root, args.mode, args.step), indent=2))
