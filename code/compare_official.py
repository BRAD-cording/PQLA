"""R1.4：把我们的 base 精度与 MedMNIST 官方榜单（ResNet-18/50 @28）对比。

官方数字来自 medmnist.com Benchmarking 表（ResNet-18 (28) / ResNet-50 (28) 的 ACC 列）。
"""
import glob
import json
import os
import sys

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OFFICIAL = {
    ("pathmnist", "r18"): 0.907, ("dermamnist", "r18"): 0.735, ("octmnist", "r18"): 0.743,
    ("bloodmnist", "r18"): 0.958, ("breastmnist", "r18"): 0.863, ("pneumoniamnist", "r18"): 0.854,
    ("retinamnist", "r18"): 0.524, ("tissuemnist", "r18"): 0.676, ("organcmnist", "r18"): 0.900,
    ("pathmnist", "r50"): 0.911, ("dermamnist", "r50"): 0.735, ("octmnist", "r50"): 0.762,
    ("bloodmnist", "r50"): 0.956, ("breastmnist", "r50"): 0.812, ("pneumoniamnist", "r50"): 0.854,
    ("retinamnist", "r50"): 0.528, ("tissuemnist", "r50"): 0.680, ("organcmnist", "r50"): 0.905,
}

acc = {}
for p in glob.glob("experiments/sweep30n/*.json"):
    with open(p, encoding="utf-8") as fh:
        d = json.load(fh)
    if d.get("variant", "dense") != "dense" or "base" not in d:
        continue
    acc.setdefault((d["data"], d["arch"]), []).append(d["base"]["acc"])

print("| 数据集 | 架构 | 我们 (均值, n=3) | 官方基准 | 差值 |")
print("| --- | --- | ---: | ---: | ---: |")
diffs = []
for k in sorted(acc):
    if k not in OFFICIAL:
        continue
    mine = float(np.mean(acc[k]))
    off = OFFICIAL[k]
    diffs.append(mine - off)
    print(f"| {k[0]} | {k[1]} | {mine:.4f} | {off:.4f} | {mine-off:+.4f} |")

if diffs:
    d = np.array(diffs)
    print(f"\n**与官方差值：均值 {d.mean():+.4f}，范围 [{d.min():+.4f}, {d.max():+.4f}]，n={len(d)}**")
    print(f"绝对值平均 {np.abs(d).mean():.4f}")
