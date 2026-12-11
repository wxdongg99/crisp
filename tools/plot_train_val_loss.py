#!/usr/bin/env python3
"""Plot train/validation diffusion loss from a Lightning metrics.csv."""
import argparse
import csv
import os
import matplotlib.pyplot as plt


def pick(fieldnames, candidates):
    for c in candidates:
        if c in fieldnames:
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("metrics_csv")
    ap.add_argument("--out", default="loss_curve.png")
    args = ap.parse_args()

    with open(args.metrics_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("empty metrics.csv")

    fields = rows[0].keys()
    train_key = pick(fields, [
        "train/loss_simple_epoch", "train/loss_simple",
        "loss_simple_epoch", "loss_simple",
    ])
    val_key = pick(fields, [
        "val/loss_simple_ema", "val/loss_simple",
        "val_loss_simple_ema", "val_loss_simple",
    ])
    epoch_key = pick(fields, ["epoch", "step"])

    if train_key is None:
        raise SystemExit(f"no train loss column in {list(fields)}")
    if val_key is None:
        raise SystemExit(f"no val loss column in {list(fields)}")

    def num(row):
        try:
            return float(row[train_key])
        except (ValueError, TypeError, KeyError):
            return None

    xs, tr, va = [], [], []
    for i, row in enumerate(rows):
        y = num(row)
        if y is None:
            continue
        xs.append(float(row[epoch_key]) if epoch_key and row.get(epoch_key) else i + 1)
        tr.append(y)
        try:
            va.append(float(row[val_key]))
        except (ValueError, TypeError, KeyError):
            va.append(float("nan"))

    plt.figure(figsize=(8, 4.5))
    plt.plot(xs, tr, label="train", linewidth=1.5)
    plt.plot(xs, va, label="val (EMA)", linewidth=1.5)
    plt.xlabel("epoch / step")
    plt.ylabel("loss")
    plt.title("Diffusion train / validation loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    plt.savefig(args.out, dpi=160)
    print(f"saved {args.out} (train={train_key}, val={val_key})")


if __name__ == "__main__":
    main()
