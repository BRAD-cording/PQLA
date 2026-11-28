"""种子聚合口径敏感性：run-level CI（n=27）vs dataset-clustered CI（n=9）。

审稿意见：正文称"种子是重复测量"，但 analyze_stats.ci95 对 27 条记录求 CI，等同把种子当独立样本。
本脚本给出按数据集聚类后的 CI，供判断差异是否影响结论。
"""
import glob
import json
import sys

import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load():
    out = {}
    for p in glob.glob("experiments/sweep30n/*.json"):
        with open(p, encoding="utf-8") as fh:
            r = json.load(fh)
        if r.get("variant", "dense") != "dense" or "base" not in r:
            continue
        try:
            sp16 = r["results"]["fp32"]["p50_ms"] / r["results"]["fp16"]["p50_ms"]
            sp8 = r["results"]["fp32"]["p50_ms"] / r["results"]["int8"]["p50_ms"]
        except Exception:  # noqa: BLE001
            continue
        out.setdefault(r["arch"], {}).setdefault(r["data"], {"fp16": [], "int8": []})
        out[r["arch"]][r["data"]]["fp16"].append(sp16)
        out[r["arch"]][r["data"]]["int8"].append(sp8)
    return out


def ci(v):
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - h, v.mean() + h


data = load()
print("| 架构 | 精度 | run-level (n=27) | dataset-clustered (n=9) | 结论是否改变 |")
print("| --- | --- | --- | --- | --- |")
summary = {}
for arch in sorted(data):
    for prec in ("fp16", "int8"):
        runs = [v for d in data[arch].values() for v in d[prec]]
        per_ds = [np.mean(data[arch][d][prec]) for d in sorted(data[arch])]
        m1, l1, u1 = ci(runs)
        m2, l2, u2 = ci(per_ds)
        # 结论是否改变：以 1.0 为参照（是否显著大于 1）
        concl1 = ">1" if l1 > 1.0 else ("<1" if u1 < 1.0 else "含1")
        concl2 = ">1" if l2 > 1.0 else ("<1" if u2 < 1.0 else "含1")
        changed = concl1 != concl2
        summary[f"{arch}_{prec}"] = {"run": [m1, l1, u1], "cluster": [m2, l2, u2],
                                     "changed": changed}
        print(f"| {arch} | {prec.upper()} | {m1:.3f} [{l1:.3f}, {u1:.3f}] | "
              f"{m2:.3f} [{l2:.3f}, {u2:.3f}] | {'**改变**' if changed else '不变'} |")

n_changed = sum(1 for v in summary.values() if v["changed"])
print(f"\n结论改变的配置：{n_changed}/{len(summary)}")
with open("experiments/post/seed_cluster_sensitivity.json", "w", encoding="utf-8") as fh:
    json.dump(summary, fh, ensure_ascii=False, indent=1)
print("wrote experiments/post/seed_cluster_sensitivity.json")
