"""R2.1 + R2.2：为部署结果补置信区间、效应量与 BH-FDR 多重比较校正。

比较族（family）定义：
  - 精度效应：每个 (dataset, arch) 上 INT8/FP16 相对 FP32 的 per-sample 加速比；
  - 准确性效应：每个 (dataset, arch, seed) 上 engine acc 与 PyTorch acc 的配对差。
统计：均值±95%CI（t 分布）、Welch t 检验（ViT vs CNN）、Cohen's d、Benjamini-Hochberg。
"""
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

D = sys.argv[1] if len(sys.argv) > 1 else "experiments/sweep30n"


def ci95(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return (float("nan"), float("nan"))
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return float(x.mean() - h), float(x.mean() + h)


def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else float("nan")


def bh(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        idx = order[rank]
        val = p[idx] * n / (rank + 1)
        prev = min(prev, val)
        q[idx] = prev
    return q


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(D, "*.json"))):
        if os.path.basename(p).startswith("manifest"):
            continue
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("variant", "dense") != "dense" or "base" not in d:
            continue
        rows.append(d)

    recs = []
    for r in rows:
        res = r.get("results", {})
        f32, f16, i8 = res.get("fp32", {}), res.get("fp16", {}), res.get("int8", {})
        if "error" in f32 or "error" in f16:
            continue
        base = r["base"]["acc"]
        rec = {"data": r["data"], "arch": r["arch"], "seed": r["seed"], "base": base,
               "sp16": f32["p50_ms"] / f16["p50_ms"],
               "d16": f16["acc"] - base}
        if i8 and "error" not in i8:
            rec["sp8"] = f32["p50_ms"] / i8["p50_ms"]
            rec["d8"] = i8["acc"] - base
        recs.append(rec)

    print(f"# 统计严格化（{D}）\n")
    print(f"有效记录 {len(recs)} 条\n")

    # ---- 1. 加速比：按架构汇总 + CI ----
    print("## 1. 加速比（均值 ± 95%CI，n=每架构的记录数）\n")
    print("| 架构 | n | FP16 加速 | 95%CI | INT8 加速 | 95%CI |")
    print("| --- | ---: | ---: | --- | ---: | --- |")
    by_arch = {}
    for r in recs:
        by_arch.setdefault(r["arch"], []).append(r)
    for arch, rs in sorted(by_arch.items()):
        s16 = [r["sp16"] for r in rs]
        s8 = [r["sp8"] for r in rs if "sp8" in r]
        l16, u16 = ci95(s16)
        l8, u8 = ci95(s8)
        print(f"| {arch} | {len(rs)} | {np.mean(s16):.2f}× | [{l16:.2f}, {u16:.2f}] "
              f"| {np.mean(s8):.2f}× | [{l8:.2f}, {u8:.2f}] |")

    # ---- 2. ViT vs CNN 的 INT8 效应 ----
    print("\n## 2. ViT vs CNN：INT8 加速比差异\n")
    vit = [r["sp8"] for r in recs if r["arch"] == "vit" and "sp8" in r]
    cnn = [r["sp8"] for r in recs if r["arch"] in ("r18", "r50") and "sp8" in r]
    if len(vit) >= 2 and len(cnn) >= 2:
        t, p = stats.ttest_ind(vit, cnn, equal_var=False)
        d = cohen_d(cnn, vit)
        print(f"- ViT n={len(vit)} 均值 {np.mean(vit):.2f}×；CNN n={len(cnn)} 均值 {np.mean(cnn):.2f}×")
        print(f"- Welch t={t:.2f}, p={p:.3e}；Cohen's d (CNN−ViT) = {d:.2f}")
        print(f"- 结论：{'差异显著' if p < 0.05 else '未见显著差异'}（q 见下表）")
        print("\n> ⚠️ 解读警示：ViT 的 INT8 引擎经体积比核查为 **1.00（未量化，no-op）**，"
              "因此上述差异**不能**解释为“架构决定 INT8 收益”；它反映的是 TensorRT 未对 ViT 量化。"
              "参见 `experiments/verify/noop_*.json`。")

    # ---- 3. 准确性：配对差 + BH-FDR ----
    # 注意：no-op 架构（ViT）的 INT8 未真正量化，其 Δacc 不构成"INT8 保精度"的证据，必须排除
    NOOP_ARCHS = {"vit"}
    print("\n## 3. 准确性变化（engine − PyTorch），BH-FDR 校正\n")
    print("> 已排除 no-op 架构（ViT）的 INT8 配对：其引擎未量化，Δacc 无解释力。\n")
    fam = []
    for r in recs:
        fam.append((r["data"], r["arch"], r["seed"], "fp16", r["d16"]))
        if "d8" in r and r["arch"] not in NOOP_ARCHS:
            fam.append((r["data"], r["arch"], r["seed"], "int8", r["d8"]))

    # 每个 (data, precision) 聚合跨架构/种子
    groups = {}
    for data, arch, seed, prec, d in fam:
        groups.setdefault((data, prec), []).append(d)

    keys = sorted(groups)
    pvals, tests = [], []
    for k in keys:
        vals = groups[k]
        if len(vals) >= 2:
            t, p = stats.ttest_1samp(vals, 0.0)
        else:
            t, p = float("nan"), 1.0
        pvals.append(p)
        tests.append((k, vals, t, p))
    qs = bh(pvals) if pvals else []

    print("| 数据集 | 精度 | n | 均值 Δacc | 95%CI | p | q(BH) | 判定 |")
    print("| --- | --- | ---: | ---: | --- | ---: | ---: | --- |")
    for (k, vals, t, p), q in zip(tests, qs):
        lo, hi = ci95(vals)
        verdict = "显著" if q < 0.05 else "不显著"
        print(f"| {k[0]} | {k[1].upper()} | {len(vals)} | {np.mean(vals):+.4f} | "
              f"[{lo:+.4f}, {hi:+.4f}] | {p:.3g} | {q:.3g} | {verdict} |")

    n_sig = int(sum(1 for q in qs if q < 0.05))
    print(f"\n**BH-FDR 后显著 {n_sig}/{len(qs)}**（family = 数据集×精度 × 架构×种子 的全部配对差）")

    out = {"dir": D, "n_records": len(recs), "n_comparisons": len(qs), "n_significant": n_sig,
           "arch_summary": {a: {"n": len(rs),
                                "fp16_mean": float(np.mean([r["sp16"] for r in rs])),
                                "int8_mean": float(np.mean([r["sp8"] for r in rs if "sp8" in r])) if any("sp8" in r for r in rs) else None}
                            for a, rs in by_arch.items()}}
    with open(os.path.join(D, "stats_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("\nwrote", os.path.join(D, "stats_summary.json"))


if __name__ == "__main__":
    main()
