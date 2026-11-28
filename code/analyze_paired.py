"""
Stage 7 前置：配对检验 + BH-FDR 多重比较校正。

单位：同一 (data, arch, bits, prune, seed) 下 A = F1(剪→量) − F1(量→剪) 是配对差，
      以 seed 为配对单位做单样本 t 检验（H0: mean A = 0）。
多重比较：全部 cell 一起做 BH-FDR（q），显著性看 q 不看裸 p。
输出：experiments/paired_stats.json（供 stat_rigor_gate 构造 stat_spec）
"""
import glob
import json
import math
import os
import statistics

from scipy import stats

BASE = os.path.expanduser("~/pqqp-overlap/experiments/med")
rows = []
for f in sorted(glob.glob(os.path.join(BASE, "*.json"))):
    try:
        r = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    if "A" not in r:
        continue
    for a in r["A"]:
        rows.append({
            "data": r["data"], "arch": r["arch"], "seed": r["seed"],
            "bits": a["bits"], "prune": a["prune"], "A": a["A"],
            "base_f1": r["base"]["macro_f1"],
        })

cells = {}
for r in rows:
    cells.setdefault((r["data"], r["arch"], r["bits"], r["prune"]), {})[r["seed"]] = r["A"]

out = []
for k, seedmap in cells.items():
    vals = [v for _, v in sorted(seedmap.items())]
    n = len(vals)
    if n < 2:
        continue
    mu = statistics.mean(vals)
    sd = statistics.stdev(vals)
    se = sd / math.sqrt(n)
    if se > 0:
        t, p = stats.ttest_1samp(vals, 0.0)
    else:
        t, p = float("nan"), 1.0
    if n >= 5:
        try:
            _, p_w = stats.wilcoxon(vals)
        except Exception:
            p_w = float("nan")
    else:
        p_w = float("nan")
    ci = stats.t.interval(0.95, n - 1, loc=mu, scale=se) if se > 0 else (float("nan"),) * 2
    out.append({"data": k[0], "arch": k[1], "bits": k[2], "prune": k[3],
                "n": n, "mean_A": mu, "sd": sd, "t": float(t), "p": float(p),
                "p_wilcoxon": float(p_w), "ci_lo": float(ci[0]), "ci_hi": float(ci[1]),
                "sign_pos": sum(1 for v in vals if v > 0),
                "sign_neg": sum(1 for v in vals if v < 0)})

# BH-FDR
m = len(out)
order = sorted(range(m), key=lambda i: out[i]["p"])
for rank, i in enumerate(order, start=1):
    out[i]["q_bh"] = out[i]["p"] * m / rank
prev = 1.0
for i in reversed(order):
    prev = min(prev, out[i]["q_bh"])
    out[i]["q_bh"] = min(prev, 1.0)

print(f"cells={m}")
hdr = f"{'data':11s} {'arch':8s} {'cfg':9s} {'n':>2s} {'mean':>8s} {'sd':>7s} {'p':>8s} {'q_bh':>8s} {'CI':>20s} {'+/-':>5s}"
print(hdr)
for r in sorted(out, key=lambda x: x["q_bh"]):
    cfg = f"{r['bits']}b/p{r['prune']}"
    print(f"{r['data']:11s} {r['arch']:8s} {cfg:9s} {r['n']:>2d} {r['mean_A']:+8.4f} "
          f"{r['sd']:7.4f} {r['p']:8.4g} {r['q_bh']:8.4g} "
          f"[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] {r['sign_pos']}/{r['sign_neg']}")

sig = [r for r in out if r["q_bh"] < 0.05]
print(f"\nBH-FDR q<0.05 的 cell 数 = {len(sig)} / {m}")
for r in sig:
    print(f"  SIG: {r['data']} {r['arch']} {r['bits']}b/p{r['prune']} mean={r['mean_A']:+.4f} q={r['q_bh']:.4g}")

with open(os.path.expanduser("~/pqqp-overlap/experiments/paired_stats.json"), "w", encoding="utf-8") as f:
    json.dump({"cells": out, "n_cells": m, "n_sig_q05": len(sig)}, f, ensure_ascii=False, indent=1)
print("\nwrote experiments/paired_stats.json")
