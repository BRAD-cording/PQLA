"""配对比较：sweep30（per-split 归一化）vs sweep30n（train-only 归一化）的 base 精度。"""
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load(d):
    out = {}
    for p in glob.glob(os.path.join(d, "*.json")):
        if os.path.basename(p).startswith("manifest"):
            continue
        with open(p, encoding="utf-8") as fh:
            r = json.load(fh)
        if r.get("variant", "dense") != "dense" or "base" not in r:
            continue
        out[(r["data"], r["arch"], r["seed"])] = r["base"]["acc"]
    return out


old = load("experiments/sweep30")
new = load("experiments/sweep30n")
keys = sorted(set(old) & set(new))
deltas = [new[k] - old[k] for k in keys]

print(f"配对配置数 {len(keys)}\n")
print("| 数据集 | 架构 | seed | per-split | train-only | Δ |")
print("| --- | --- | ---: | ---: | ---: | ---: |")
for k in keys:
    print(f"| {k[0]} | {k[1]} | {k[2]} | {old[k]:.4f} | {new[k]:.4f} | {new[k]-old[k]:+.4f} |")

if deltas:
    d = np.array(deltas)
    lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d)) if len(d) > 1 else (d.mean(), d.mean())
    t, p = stats.ttest_1samp(d, 0.0) if len(d) > 1 else (float("nan"), 1.0)
    print(f"\n**Δacc 均值 {d.mean():+.4f}，95%CI [{lo:+.4f}, {hi:+.4f}]，p={p:.3g}，n={len(d)}**")
    by_arch = {}
    for k in keys:
        by_arch.setdefault(k[1], []).append(new[k] - old[k])
    print("\n按架构：")
    for a, v in sorted(by_arch.items()):
        print(f"- {a}: {np.mean(v):+.4f}（n={len(v)}）")
