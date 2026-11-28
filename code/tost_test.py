"""TOST 等价性检验：预指定 margin = 0.01（1 个百分点）。

回应统计审稿人：稿件只做了"未检出差异"，未做等价性检验。
TOST 的 H0 是 |mean Δacc| >= margin，拒绝 H0 即支持"差异小于 margin"。
"""
import glob
import json
import sys

import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MARGIN = 0.01  # 1 个百分点，预先指定
NOOP = {"vit"}

# 收集 (dataset, precision) -> [deltas]
cells = {}
for p in sorted(glob.glob("experiments/sweep30n/*.json")):
    with open(p, encoding="utf-8") as fh:
        r = json.load(fh)
    if r.get("variant", "dense") != "dense" or "base" not in r:
        continue
    arch = r["arch"]
    base = r["base"]["acc"]
    for prec in ("fp16", "int8"):
        v = r["results"].get(prec, {})
        if "error" in v or "acc" not in v:
            continue
        if prec == "int8" and arch in NOOP:
            continue
        cells.setdefault((r["data"], prec), []).append(v["acc"] - base)

rows = []
for (data, prec), ds in sorted(cells.items()):
    d = np.asarray(ds, float)
    n = len(d)
    if n < 2:
        continue
    mean, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    df = n - 1
    # H0_1: mean <= -margin ；H0_2: mean >= +margin
    p1 = 1 - stats.t.cdf((mean + MARGIN) / se, df)
    p2 = stats.t.cdf((mean - MARGIN) / se, df)
    p_tost = max(p1, p2)
    rows.append((data, prec, n, mean, se, p_tost, p_tost < 0.05))

print("| 数据集 | 精度 | n | 均值 Δacc | TOST p (margin=1pp) | 判定 |")
print("| --- | --- | ---: | ---: | ---: | --- |")
for data, prec, n, mean, se, p, ok in rows:
    print(f"| {data} | {prec.upper()} | {n} | {mean:+.4f} | {p:.4g} | "
          f"{'**等价**（<1pp）' if ok else '不能断言等价'} |")

n_ok = sum(1 for r in rows if r[6])
print(f"\n**TOST 通过 {n_ok}/{len(rows)}**（margin = 1 个百分点，alpha = 0.05）")

out = {
    "margin": MARGIN,
    "alpha": 0.05,
    "n_cells": len(rows),
    "n_equivalent": n_ok,
    "cells": [
        {"dataset": r[0], "precision": r[1], "n": r[2], "mean_delta": r[3],
         "se": r[4], "tost_p": r[5], "equivalent_at_1pp": bool(r[6])}
        for r in rows
    ],
}
with open("experiments/post/tost.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print("\nwrote experiments/post/tost.json")
