#!/usr/bin/env python3
"""Interactive train/val loss curve with a fine-grained smoothing slider."""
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
    ap.add_argument("--tensorboard-dir", required=True)
    ap.add_argument("--val-key", default="val/loss_simple")
    ap.add_argument("--out", default="loss_curve_slider.html")
    ap.add_argument("--smooth", type=float, default=0.6)
    args = ap.parse_args()

    ea = EventAccumulator(args.tensorboard_dir, size_guidance={"scalars": 0})
    ea.Reload()
    train = {e.step: e.value for e in ea.Scalars("train/loss_simple_step")}
    val = {e.step: e.value for e in ea.Scalars(args.val_key)}
    tx, ty = sorted(train), [train[x] for x in sorted(train)]
    vx, vy = sorted(val), [val[x] for x in sorted(val)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tx, y=ty, name="train raw", mode="lines",
                             line=dict(color="rgba(31,119,180,0.16)", width=1)))
    fig.add_trace(go.Scatter(x=vx, y=vy, name=f"{args.val_key} raw",
                             mode="lines",
                             line=dict(color="rgba(255,127,14,0.16)", width=1)))
    fig.add_trace(go.Scatter(x=tx, y=ema(ty, args.smooth), name="train smoothed",
                             mode="lines",
                             line=dict(color="rgb(31,119,180)", width=2)))
    fig.add_trace(go.Scatter(x=vx, y=ema(vy, args.smooth),
                             name=f"{args.val_key} smoothed", mode="lines",
                             line=dict(color="rgb(255,127,14)", width=2)))
    fig.update_layout(template="plotly_white", height=650,
                      margin=dict(l=60, r=20, t=40, b=60),
                      xaxis_title="optimizer step", yaxis_title="loss",
                      legend=dict(orientation="h", y=1.02))
    html = fig.to_html(include_plotlyjs="inline", full_html=True,
                       div_id="loss_plot")

    data_js = json.dumps({"tx": tx, "ty": ty, "vx": vx, "vy": vy})
    slider_html = """
    <div style="font-family: sans-serif; padding: 10px 60px;">
      <label>平滑系数 smoothing: <b id="aval">%(smooth).3f</b></label>
      <input id="smooth" type="range" min="0" max="0.999" step="0.001"
             value="%(smooth).3f"
             style="width: 440px; vertical-align: middle;">
      <span style="color:#666">（0=raw，越接近1越平滑；间隔 0.001）</span>
    </div>
    <script>
    const DATA = %(data)s;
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
    const gd = document.getElementById('loss_plot');
    const slider = document.getElementById('smooth');
    const aval = document.getElementById('aval');
    function update() {
      const a = parseFloat(slider.value);
      aval.textContent = a.toFixed(3);
      Plotly.restyle(gd, {y: [ema(DATA.ty, a), ema(DATA.vy, a)]}, [2, 3]);
    }
    slider.addEventListener('input', update); update();
    </script>
    """ % {"smooth": args.smooth, "data": data_js}
    html = html.replace("</body>", slider_html + "</body>")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    print("saved", args.out, "slider step=0.001")


if __name__ == "__main__":
    main()
