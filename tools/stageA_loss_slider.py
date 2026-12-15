#!/usr/bin/env python3
"""Interactive Stage-A train/val loss curves with a fine smoothing slider."""
import argparse
import json
import os

import plotly.graph_objects as go
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def ema(values, alpha):
    alpha = max(0.0, min(0.999, float(alpha)))
    if alpha <= 0:
        return list(values)
    out, last, n = [], 0.0, 0
    for v in values:
        last = last * alpha + (1.0 - alpha) * float(v)
        n += 1
        out.append(last / (1.0 - alpha ** n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="label=event_dir; may be repeated")
    ap.add_argument("--out", default="stageA_loss_slider.html")
    ap.add_argument("--smooth", type=float, default=0.6)
    args = ap.parse_args()

    runs = []
    for spec in args.run:
        label, path = spec.split("=", 1)
        ea = EventAccumulator(path, size_guidance={"scalars": 0})
        ea.Reload()
        tags = ea.Tags()["scalars"]
        tr = {e.step: e.value for e in ea.Scalars("train/loss_simple_step")}
        va = {e.step: e.value for e in ea.Scalars("val/loss_simple")}
        runs.append((label,
                     sorted(tr), [tr[s] for s in sorted(tr)],
                     sorted(va), [va[s] for s in sorted(va)]))

    fig = go.Figure()
    for label, tx, ty, vx, vy in runs:
        fig.add_trace(go.Scatter(x=tx, y=ty, name=f"{label} train raw",
                                 mode="lines",
                                 line=dict(color="rgba(31,119,180,0.14)", width=0.7)))
        fig.add_trace(go.Scatter(x=vx, y=vy, name=f"{label} val raw",
                                 mode="lines",
                                 line=dict(color="rgba(255,127,14,0.14)", width=0.7)))
    for label, tx, ty, vx, vy in runs:
        fig.add_trace(go.Scatter(x=tx, y=ema(ty, args.smooth),
                                 name=f"{label} train", mode="lines",
                                 line=dict(width=2)))
        fig.add_trace(go.Scatter(x=vx, y=ema(vy, args.smooth),
                                 name=f"{label} val", mode="lines",
                                 line=dict(width=2, dash="dot")))
    fig.update_layout(template="plotly_white", height=720,
                      margin=dict(l=60, r=20, t=45, b=70),
                      xaxis_title="optimizer step", yaxis_title="loss",
                      legend=dict(orientation="h", y=1.03))
    html = fig.to_html(include_plotlyjs="inline", full_html=True,
                       div_id="stageA_loss")
    payload = json.dumps([
        {"label": label, "tx": tx, "ty": ty, "vx": vx, "vy": vy}
        for label, tx, ty, vx, vy in runs])
    slider = """
    <div style="font-family: sans-serif; padding: 12px 60px;">
      <label>平滑系数 smoothing: <b id="aval">%(smooth).3f</b></label>
      <input id="smooth" type="range" min="0" max="0.999" step="0.001"
             value="%(smooth).3f" style="width: 460px; vertical-align: middle;">
      <span style="color:#666">（0=raw，越接近 1 越平滑；间隔 0.001）</span>
    </div>
    <script>
    const RUNS = %(data)s;
    function ema(values, alpha) {
      if (alpha <= 0) return values;
      let out = [], last = 0.0, n = 0;
      for (const v of values) {
        last = last * alpha + (1.0 - alpha) * v;
        n += 1;
        out.push(last / (1.0 - Math.pow(alpha, n)));
      }
      return out;
    }
    const gd = document.getElementById('stageA_loss');
    const slider = document.getElementById('smooth');
    const aval = document.getElementById('aval');
    function update() {
      const a = parseFloat(slider.value);
      aval.textContent = a.toFixed(3);
      // Raw traces are indices 0 .. 2*R-1; smoothed traces follow.
      const y = [];
      for (const r of RUNS) {
        y.push(ema(r.ty, a));
        y.push(ema(r.vy, a));
      }
      const idx = [];
      for (let i = 2 * RUNS.length; i < 4 * RUNS.length; i++) idx.push(i);
      Plotly.restyle(gd, {y: y}, idx);
    }
    slider.addEventListener('input', update); update();
    </script>
    """ % {"smooth": args.smooth, "data": payload}
    html = html.replace("</body>", slider + "</body>")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    print("saved", args.out)


if __name__ == "__main__":
    main()
