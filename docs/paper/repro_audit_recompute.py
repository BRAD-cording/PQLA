"""复现性审稿用重算脚本（只读 experiments/ 下的原始 JSON，不写项目目录）。

用途：把 docs/paper/01-draft.md 的表 1 / 表 3 / 表 5 从交付树里实际存在的原始工件重算一遍，
用来判断"稿件数字能否由交付物重建"。

口径与 code/analyze_stats.py 一致：
  sp16 = fp32.p50_ms / fp16.p50_ms ; sp8 = fp32.p50_ms / int8.p50_ms
  d    = engine.acc - base.acc    ; INT8 family excludes arch == "vit" (no-op engine)
  CI   = t 95% ; group test = one-sample t ; multiplicity = Benjamini-Hochberg

用法（Windows 控制台安全：全部输出为 ASCII）：
  python docs/paper/repro_audit_recompute.py [experiments dir]
默认 experiments/sweep30（交付树里唯一存在的 81+9 原始扫描；注意它是 per-split 旧管线）。
"""
import glob
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from scipy import stats

ROOT = os.environ.get(
    "PQQP_ROOT",
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
)
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "experiments", "sweep30")


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def bh(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        idx = order[rank]
        prev = min(prev, p[idx] * n / (rank + 1))
        q[idx] = prev
    return q


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(D, "*.json"))):
        name = os.path.basename(p)
        if name.startswith("manifest") or "stats_summary" in name:
            continue
        with open(p, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    dense = [r for r in rows if r.get("variant", "dense") == "dense"]
    s24 = [r for r in rows if r.get("variant") == "s24"]
    print("dir=%s" % D)
    print("dense=%d s24=%d" % (len(dense), len(s24)))
    if dense:
        r0 = dense[0]
        print("first record: gpu=%r trt=%r torch=%r" % (r0.get("gpu"), r0.get("trt"), r0.get("torch")))

    by = {}
    for r in dense:
        res = r["results"]
        f32, f16, i8 = res.get("fp32", {}), res.get("fp16", {}), res.get("int8", {})
        if "error" in f32 or "error" in f16:
            continue
        rec = {
            "arch": r["arch"],
            "data": r["data"],
            "seed": r["seed"],
            "sp16": f32["p50_ms"] / f16["p50_ms"],
            "d16": f16["acc"] - r["base"]["acc"],
        }
        if i8 and "error" not in i8:
            rec["sp8"] = f32["p50_ms"] / i8["p50_ms"]
            rec["d8"] = i8["acc"] - r["base"]["acc"]
        by.setdefault(r["arch"], []).append(rec)

    print("")
    print("== Table-1 equivalent: speedup, mean [95% CI] ==")
    for arch, rs in sorted(by.items()):
        s16 = [x["sp16"] for x in rs]
        s8 = [x["sp8"] for x in rs if "sp8" in x]
        lo, hi = ci95(s16)
        lo8, hi8 = ci95(s8) if s8 else (float("nan"), float("nan"))
        print(
            "%-4s n=%2d  fp16=%.2f [%.2f,%.2f]  int8=%.2f [%.2f,%.2f]"
            % (arch, len(rs), np.mean(s16), lo, hi, np.mean(s8), lo8, hi8)
        )

    fam = {}
    for rs in by.values():
        for r in rs:
            fam.setdefault((r["data"], "fp16"), []).append(r["d16"])
            if "d8" in r and r["arch"] != "vit":
                fam.setdefault((r["data"], "int8"), []).append(r["d8"])
    keys = sorted(fam)
    pv = []
    for k in keys:
        pv.append(stats.ttest_1samp(fam[k], 0.0)[1] if len(fam[k]) >= 2 else 1.0)
    qs = bh(pv)
    print("")
    print("== Table-3 equivalent: dacc (engine - PyTorch), ViT excluded from INT8 ==")
    for k, p, q in zip(keys, pv, qs):
        vals = fam[k]
        lo, hi = ci95(vals)
        print(
            "%-14s %-5s n=%d mean=%+.4f CI[%+.4f,%+.4f] p=%.3g q=%.3g"
            % (k[0], k[1], len(vals), np.mean(vals), lo, hi, p, q)
        )
    print("BH-significant %d/%d" % (sum(1 for q in qs if q < 0.05), len(qs)))
    maxabs = max(abs(np.mean(v)) for v in fam.values())
    print("max |mean dacc| = %.2f pp" % (maxabs * 100))

    print("")
    print("== Table-5 equivalent: 2:4 sparse vs dense, same resolution (fp16 p50) ==")
    m = {(r["data"], r["arch"], r["seed"]): r["results"]["fp16"]["p50_ms"] for r in dense}
    for r in s24:
        a = m.get((r["data"], r["arch"], r["seed"]))
        b = r["results"]["fp16"]["p50_ms"]
        if a and b:
            print(
                "%-12s %-3s dense=%.4f s24=%.4f speed=%.2fx acc_after_prune=%.3f"
                % (r["data"], r["arch"], a, b, a / b, r["base"]["acc"])
            )


if __name__ == "__main__":
    main()
