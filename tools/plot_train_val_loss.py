#!/usr/bin/env python3
"""Plot train/validation diffusion loss from a Lightning metrics.csv."""
import argparse
import csv
import os
import matplotlib.pyplot as plt


def smooth_series(xs, ys, weight):
    """TensorBoard-style debiased exponential moving average."""
    weight = max(0.0, min(0.999, float(weight)))
    if weight <= 0:
        return list(ys)
    out = []
    last = 0.0
    num = 0
    for y in ys:
        if y is None:
            out.append(None)
            continue
        last = last * weight + (1.0 - weight) * float(y)
        num += 1
        out.append(last / (1.0 - weight ** num))
    return out


def pick(fieldnames, candidates):
    for c in candidates:
        if c in fieldnames:
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("metrics_csv", nargs="?", default=None)
    ap.add_argument("--log", default=None,
                    help="Optional training stdout log for step-level curves")
    ap.add_argument("--tensorboard-dir", default=None,
                    help="TensorBoard event directory; preferred for exact step alignment")
    ap.add_argument("--val-key", default="val/loss_simple",
                    choices=["val/loss_simple", "val/loss_simple_ema"],
                    help="Validation scalar to plot (default: no-EMA)")
    ap.add_argument("--smooth", type=float, default=0.6,
                    help="TensorBoard-style EMA smoothing; 0 disables")
    ap.add_argument("--out", default="loss_curve.png")
    args = ap.parse_args()

    if args.tensorboard_dir:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea = EventAccumulator(args.tensorboard_dir, size_guidance={"scalars": 0})
        ea.Reload()
        tags = ea.Tags()["scalars"]
        tkey = "train/loss_simple_step"
        vkey = args.val_key
        if tkey not in tags:
            raise SystemExit(f"missing {tkey}; tags={tags}")
        if vkey not in tags:
            raise SystemExit(f"missing {vkey}; tags={tags}")
        train = {e.step: e.value for e in ea.Scalars(tkey)}
        val = {e.step: e.value for e in ea.Scalars(vkey)}
        tx = sorted(train)
        vx = sorted(val)
        vy = [val[x] for x in vx]
        ty = [train[x] for x in tx]
        vs = smooth_series(vx, vy, args.smooth)
        ts = smooth_series(tx, ty, args.smooth)
        plt.figure(figsize=(9, 5))
        if args.smooth > 0:
            plt.plot(vx, vy, color="tab:orange", alpha=0.18, linewidth=0.7,
                     label=vkey + " raw")
            plt.plot(tx, ty, color="tab:blue", alpha=0.18, linewidth=0.7,
                     label="train raw")
        plt.plot(vx, vs, label=vkey + " (smoothed)", linewidth=1.8,
                 color="tab:orange")
        plt.plot(tx, ts, label="train (no-EMA, smoothed)", linewidth=2.0,
                 color="tab:blue")
        plt.xlabel("optimizer step")
        plt.ylabel("loss")
        plt.title("Diffusion train / validation loss")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        plt.savefig(args.out, dpi=160)
        print(f"saved {args.out} (train={len(train)}, val={len(val)}, val_key={vkey})")
        return

    if args.log:
        import re
        step_re = re.compile(r"global_step=([0-9]+)")
        tpat = re.compile(r"train/loss_simple_step=([0-9.eE+-]+)")
        vkey = args.val_key
        vpat = re.compile(re.escape(vkey) + r"=([0-9.eE+-]+)")
        train, val = {}, {}
        with open(args.log, "r", errors="ignore") as f:
            text = f.read().replace("\r", "\n")
        for line in text.splitlines():
                sm = step_re.search(line)
                if not sm:
                    continue
                step = int(sm.group(1))
                m = tpat.search(line)
                if m:
                    train[step] = float(m.group(1))
                m = vpat.search(line)
                if m:
                    val[step] = float(m.group(1))
        if not train:
            raise SystemExit("no step-level train loss found in --log")
        tx = sorted(train)
        vx = sorted(val)
        vy = [val[x] for x in vx]
        ty = [train[x] for x in tx]
        vs = smooth_series(vx, vy, args.smooth)
        ts = smooth_series(tx, ty, args.smooth)
        plt.figure(figsize=(9, 5))
        if args.smooth > 0:
            plt.plot(vx, vy, color="tab:orange", alpha=0.18, linewidth=0.7,
                     label=vkey + " raw")
            plt.plot(tx, ty, color="tab:blue", alpha=0.18, linewidth=0.7,
                     label="train raw")
        plt.plot(vx, vs, label=vkey + " (smoothed)", linewidth=1.8,
                 color="tab:orange")
        plt.plot(tx, ts, label="train (smoothed)", linewidth=2.0,
                 color="tab:blue")
        plt.xlabel("optimizer step")
        plt.ylabel("loss")
        plt.title("Diffusion train / validation loss")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        plt.savefig(args.out, dpi=160)
        print(f"saved {args.out} (train={len(train)}, val={len(val)})")
        return

    if not args.metrics_csv:
        raise SystemExit("provide metrics_csv or --log")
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
        args.val_key,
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
    plt.plot(xs, va, label=val_key, linewidth=1.5)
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
