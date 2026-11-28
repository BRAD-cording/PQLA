"""核对稿件关键数字：ViT FP16/INT8 加速比（sweep30n vs sweep30）、Table 3 的 n 与最大 |Δacc|。"""
import glob
import json
import sys

import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load(d):
    out = []
    for p in glob.glob(f"experiments/{d}/*.json"):
        with open(p, encoding="utf-8") as fh:
            r = json.load(fh)
        if r.get("variant", "dense") != "dense" or "base" not in r:
            continue
        out.append(r)
    return out


def ci(v):
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - h, v.mean() + h


for d in ("sweep30n", "sweep30"):
    recs = load(d)
    print(f"== {d}: {len(recs)} dense records ==")
    for arch in ("r18", "r50", "vit"):
        sub = [r for r in recs if r["arch"] == arch]
        f16, i8 = [], []
        for r in sub:
            try:
                f16.append(r["results"]["fp32"]["p50_ms"] / r["results"]["fp16"]["p50_ms"])
                i8.append(r["results"]["fp32"]["p50_ms"] / r["results"]["int8"]["p50_ms"])
            except Exception:  # noqa: BLE001
                pass
        m, lo, hi = ci(f16)
        m8, lo8, hi8 = ci(i8)
        print(f"  {arch}: n={len(sub)}  FP16 {m:.3f} [{lo:.3f}, {hi:.3f}]   "
              f"INT8 {m8:.3f} [{lo8:.3f}, {hi8:.3f}]  int8_min={min(i8):.3f} int8_max={max(i8):.3f}")

# Table 3 复核：INT8 是否只含 CNN
sts = json.load(open("experiments/sweep30n/stats_summary.json", encoding="utf-8"))
print("\n== stats_summary.json ==")
print(json.dumps(sts, ensure_ascii=False)[:800])
