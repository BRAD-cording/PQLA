"""通用目录分析：对任意 run 目录做配对 t + BH-FDR。用法：--dir experiments/med_audit"""
import argparse
import glob
import json
import math
import os
import statistics

from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--out", default="")
args = ap.parse_args()

BASE = os.path.expanduser("~/pqqp-overlap/" + args.dir if not args.dir.startswith("/") else args.dir)
rows = []
for f in sorted(glob.glob(os.path.join(BASE, "*.json"))):
    try:
        r = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    if "A" not in r:
        continue
    for a in r["A"]:
        rows.append({"data": r["data"], "arch": r["arch"], "seed": r["seed"],
                     "bits": a["bits"], "prune": a["prune"], "A": a["A"]})

cells = {}
for r in rows:
    cells.setdefault((r["data"], r["arch"], r["bits"], r["prune"]), {})[r["seed"]] = r["A"]

out = []
for k, sm in cells.items():
    vals = [v for _, v in sorted(sm.items())]
    n = len(vals)
    if n < 2:
        continue
    mu, sd = statistics.mean(vals), statistics.stdev(vals)
    se = sd / math.sqrt(n) if sd > 0 else 0.0
    if se > 0:
        t, p = stats.ttest_1samp(vals, 0.0)
    else:
        t, p = float("nan"), 1.0
    ci = stats.t.interval(0.95, n - 1, loc=mu, scale=se) if se > 0 else (float("nan"),) * 2
    out.append({"data": k[0], "arch": k[1], "bits": k[2], "prune": k[3], "n": n,
                "mean_A": mu, "sd": sd, "p": float(p),
                "ci_lo": float(ci[0]), "ci_hi": float(ci[1]),
                "pos": sum(1 for v in vals if v > 0), "neg": sum(1 for v in vals if v < 0)})

m = len(out)
order = sorted(range(m), key=lambda i: out[i]["p"])
for rank, i in enumerate(order, 1):
    out[i]["q"] = min(1.0, out[i]["p"] * m / rank)
prev = 1.0
for i in reversed(order):
    prev = min(prev, out[i]["q"])
    out[i]["q"] = min(prev, 1.0)

print(f"dir={BASE}  cells={m}")
print(f"{'data':14s} {'arch':8s} {'cfg':9s} {'n':>2s} {'mean':>8s} {'sd':>7s} {'p':>8s} {'q':>8s} {'+/-':>5s}")
for r in sorted(out, key=lambda x: x["q"]):
    cfg = f"{r['bits']}b/p{r['prune']}"
    print(f"{r['data']:14s} {r['arch']:8s} {cfg:9s} {r['n']:>2d} {r['mean_A']:+8.4f} "
          f"{r['sd']:7.4f} {r['p']:8.4g} {r['q']:8.4g} {r['pos']}/{r['neg']}")
sig = [r for r in out if r["q"] < 0.05]
print(f"\nq<0.05: {len(sig)}/{m}")
for r in sig:
    print(f"  SIG {r['data']} {r['arch']} {r['bits']}b/p{r['prune']} mean={r['mean_A']:+.4f} q={r['q']:.4g}")

if args.out:
    json.dump({"dir": BASE, "cells": out, "k": m, "n_sig": len(sig)},
              open(os.path.expanduser(args.out), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", args.out)
