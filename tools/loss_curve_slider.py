#!/usr/bin/env python3
"""Interactive train/val loss curve with a smoothing slider (standalone HTML)."""
import argparse
import os

import plotly.graph_objects as go
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def ema(xs, alpha):
    alpha = max(0.0, min(0.999, float(alpha)))
    if alpha <= 0:
        return list(xs)
    out, last, n = [], 0.0, 0
    for x in xs:
        last = last * alpha + (1.0 - alpha) * float(x)
        n += 1
        out.append(last / (1.0 - alpha ** n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tensorboard-dir", required=True)
    ap.add_argument("--val-key", default="val/loss_simple")
    ap.add_argument("--out", default="loss_curve_slider.html")
    ap.add_argument("--alphas", default="0,0.2,0.4,0.5,0.6,0.7,0.8,0.9,0.95")
    args = ap.parse_args()

    ea = EventAccumulator(args.tensorboard_dir, size_guidance={"scalars": 0})
    ea.Reload()
    train = {e.step: e.value for e in ea.Scalars("train/loss_simple_step")}
    val = {e.step: e.value for e in ea.Scalars(args.val_key)}
    tx, ty = sorted(train), [train[x] for x in sorted(train)]
    vx, vy = sorted(val), [val[x] for x in sorted(val)]

    alphas = [float(a) for a in args.alphas.split(",")]
    fig = go.Figure()
    # Raw traces (faint)
    fig.add_trace(go.Scatter(x=tx, y=ty, name="train raw", mode="lines",
                             line=dict(color="rgba(31,119,180,0.16)", width=1),
                             visible=True))
    fig.add_trace(go.Scatter(x=vx, y=vy, name=f"{args.val_key} raw",
                             mode="lines",
                             line=dict(color="rgba(255,127,14,0.16)", width=1),
                             visible=True))
    # Smoothed traces
    for a in alphas:
        fig.add_trace(go.Scatter(x=tx, y=ema(ty, a), name=f"train α={a:.2f}",
                                 mode="lines",
                                 line=dict(color="rgb(31,119,180)", width=2),
                                 visible=True))
        fig.add_trace(go.Scatter(x=vx, y=ema(vy, a), name=f"{args.val_key} α={a:.2f}",
                                 mode="lines",
                                 line=dict(color="rgb(255,127,14)", width=2),
                                 visible=True))

    fig.update_layout(template="plotly_white", height=650,
                      margin=dict(l=60, r=20, t=40, b=60),
                      xaxis_title="optimizer step", yaxis_title="loss",
                      legend=dict(orientation="h", y=1.02))
    html = fig.to_html(include_plotlyjs="inline", full_html=True)
    slider_html = """
    <div style="font-family: sans-serif; padding: 10px 60px;">
      <label>平滑系数 smoothing: <b id="aval">0.60</b></label>
      <input id="smooth" type="range" min="0" max="0.95" step="0.05" value="0.60"
             style="width: 420px; vertical-align: middle;">
      <span style="color:#666">（0=raw，越接近1越平滑；与 TensorBoard 的 Smoothing 类似）</span>
    </div>
    <script>
    const alphas = %s;
    const plot = document.querySelector('.plotly-graph-div');
    const slider = document.getElementById('smooth');
    const aval = document.getElementById('aval');
    function update() {
      const a = parseFloat(slider.value);
      aval.textContent = a.toFixed(2);
      // nearest precomputed alpha
      let idx = 0, best = 1e9;
      for (let i=0;i<alphas.length;i++) { const d=Math.abs(alphas[i]-a); if(d<best){best=d;idx=i;} }
      const vis = [true, true];  // raw
      for (let i=0;i<alphas.length;i++) { vis.push(i===idx, i===idx); }
      Plotly.restyle(plot, {visible: vis});
    }
    slider.addEventListener('input', update); update();
    </script>
    """ % (str(alphas).replace("'", '"'),)
    html = html.replace("</body>", slider_html + "</body>")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    print("saved", args.out)


if __name__ == "__main__":
    main()
