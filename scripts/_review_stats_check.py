"""Reviewer-side re-analysis of retained stats artifacts (read-only checks).

Checks performed:
 1. Recover the test-set size N of each MedMNIST split from the 4-dp accuracies
    (accuracy must be an integer multiple of 1/N).
 2. Reproduce the n=81 normalization test from norm_compare.md.
 3. Sensitivity: unit = (dataset, arch) cell mean (27 cells) instead of 81 runs.
 4. Convert each reported accuracy CI half-width in stats_sweep30n.md to pp and images.
 5. Test whether the draft's Table 3 INT8 rows equal (6/9) x the artifact's n=6 means
    (i.e. whether the three ViT no-op INT8 pairs were re-included).
 6. Re-run BH on the artifact's 18 p-values to confirm the reported q column.
"""
import re
import numpy as np
from scipy import stats
from fractions import Fraction

ROOT = r"D:\Harness\pqqp-overlap"
norm = open(ROOT + r"\experiments\post\norm_compare.md", encoding="utf-8").read()
stats_md = open(ROOT + r"\experiments\post\stats_sweep30n.md", encoding="utf-8").read()

rows = []
for line in norm.splitlines():
    m = re.match(r"\|\s*(\w+)\s*\|\s*(\w+)\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([+-][\d.]+)\s*\|", line)
    if m:
        rows.append((m.group(1), m.group(2), int(m.group(3)),
                     float(m.group(4)), float(m.group(5)), float(m.group(6))))
print("norm rows:", len(rows))

# ---- 1. recover N per dataset -------------------------------------------------
datasets = sorted({r[0] for r in rows})
print("\n== test-set size recovery (acc must be k/N) ==")
Ns = {}
for d in datasets:
    accs = [r[3] for r in rows if r[0] == d] + [r[4] for r in rows if r[0] == d]
    best = None
    for N in range(50, 60000):
        err = max(abs(a * N - round(a * N)) for a in accs)
        if err < 0.02:  # 4-dp rounding tolerance
            best = N
            break  # smallest N that fits
    Ns[d] = best
    print(f"  {d:14s} N={best}  one image = {100.0/best:.3f} pp")

# ---- 2. reproduce the n=81 test ----------------------------------------------
d_all = np.array([r[5] for r in rows])
n = len(d_all)
mean = d_all.mean()
h = stats.t.ppf(0.975, n - 1) * d_all.std(ddof=1) / np.sqrt(n)
t, p = stats.ttest_1samp(d_all, 0.0)
print(f"\n== n=81 (as published) ==")
print(f"  mean {mean:+.4f} pp={100*mean:+.2f}  CI [{mean-h:+.4f},{mean+h:+.4f}] pp=[{100*(mean-h):+.2f},{100*(mean+h):+.2f}]")
print(f"  t={t:.3f} p={p:.3g}  sd={d_all.std(ddof=1):.4f}  median={np.median(d_all):+.4f}")
print("  per-dataset mean / median (pp):")
for d in datasets:
    v = np.array([r[5] for r in rows if r[0] == d])
    print(f"    {d:14s} n={len(v):2d} mean {100*v.mean():+7.2f}  median {100*np.median(v):+7.2f}  min {100*v.min():+7.2f}  max {100*v.max():+7.2f}")

# ---- 3. sensitivity: unit = (dataset, arch) cell -----------------------------
cells = {}
for r in rows:
    cells.setdefault((r[0], r[1]), []).append(r[5])
cm = np.array([np.mean(v) for v in cells.values()])
mean_c = cm.mean()
h_c = stats.t.ppf(0.975, len(cm) - 1) * cm.std(ddof=1) / np.sqrt(len(cm))
t_c, p_c = stats.ttest_1samp(cm, 0.0)
print(f"\n== sensitivity: 27 (dataset,arch) cell means ==")
print(f"  mean {100*mean_c:+.2f} pp  CI [{100*(mean_c-h_c):+.2f},{100*(mean_c+h_c):+.2f}]  t={t_c:.3f} p={p_c:.3g}")
print(f"  cells with |mean|>0.5pp: {sum(abs(cm)>0.005)}/{len(cm)}")

# leave-one-dataset-out on the normalization claim
print("\n== normalization claim: leave-one-dataset-out ==")
for d in datasets:
    v = np.array([r[5] for r in rows if r[0] != d])
    t_, p_ = stats.ttest_1samp(v, 0.0)
    print(f"  drop {d:14s} mean {100*v.mean():+6.2f} pp  p={p_:.3g}  n={len(v)}")


# ---- 4. CI widths in the stats artifact --------------------------------------
print("\n== stats_sweep30n.md: CI half-widths in pp and images ==")
pat = re.compile(r"\|\s*(\w+)\s*\|\s*(FP16|INT8)\s*\|\s*(\d+)\s*\|\s*([+-][\d.]+)\s*\|\s*\[([+-][\d.]+),\s*([+-][\d.]+)\]\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|")
tab = []
for line in stats_md.splitlines():
    m = pat.match(line)
    if m:
        ds, prec, nn, mean_, lo, hi, p_, q_ = m.groups()
        tab.append((ds, prec, int(nn), float(mean_), float(lo), float(hi), float(p_), float(q_)))
print(f"  parsed {len(tab)} rows; max |mean| = {max(abs(r[3]) for r in tab):.4f} (dataset {max(tab, key=lambda r: abs(r[3]))[0]})")
for ds, prec, nn, mean_, lo, hi, p_, q_ in tab:
    half = 100 * (hi - lo) / 2
    N = Ns[ds]
    print(f"  {ds:14s} {prec:4s} n={nn} mean {100*mean_:+6.2f} pp CI [{100*lo:+6.2f},{100*hi:+6.2f}] half={half:5.2f} pp = {half*N/100:5.1f} images")

# ---- 5. dilution test: draft INT8 rows vs (6/9) x artifact -------------------
print("\n== dilution test: draft Table 3 INT8 = (6/9)*n=6 mean? ==")
draft_int8 = {"pathmnist": (-0.0010, 9, 0.407, 0.814), "octmnist": (-0.0020, 9, 0.181, 0.780),
              "bloodmnist": (0.0005, 9, 0.146, 0.780)}
for ds, (m9, n9, p9, q9) in draft_int8.items():
    row = [r for r in tab if r[0] == ds and r[1] == "INT8"][0]
    pred = 6 / 9 * row[3]
    print(f"  {ds:12s} artifact n=6 mean {row[3]:+.4f} -> diluted {pred:+.4f}; draft n={n9} mean {m9:+.4f}; p {row[6]:.3f}->{p9:.3f}, q {row[7]:.3f}->{q9:.3f}")
# hidden-row claim check
hidden = [r for r in tab if r[0] not in ("pathmnist", "octmnist", "bloodmnist")]
print("  hidden-row claim '|d|<=0.0014, q>=0.473' vs artifact:")
print("   max |mean| among hidden:", f"{max(abs(r[3]) for r in hidden):+.4f}",
      "argmax:", [r[0] for r in hidden if abs(r[3]) == max(abs(x[3]) for x in hidden)],
      " min q:", f"{min(r[7] for r in hidden):.3f}",
      " nominal p<0.05:", [(r[0], r[1], r[6]) for r in hidden if r[6] < 0.05])

# ---- 6. BH reproduction ------------------------------------------------------
ps = np.array([r[6] for r in tab])
order = np.argsort(ps)
K = len(ps)
q = np.empty(K)
prev = 1.0
for rank in range(K - 1, -1, -1):
    idx = order[rank]
    prev = min(prev, ps[idx] * K / (rank + 1))
    q[idx] = prev
print("\n== BH reproduction ==")
print("  reported q vs recomputed max abs diff:",
      max(abs(q[i] - [r[7] for r in tab][i]) for i in range(K)))
print("  min q:", f"{q.min():.3f}", " n q<0.05:", int((q < 0.05).sum()))
print("  smallest p:", f"{ps.min():.4f}", "-> q:", f"{q[ps.argmin()]:.3f}")
