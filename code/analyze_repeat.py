"""R2.4：同一配置的重复测量（3 次独立构建）→ 延迟均值、极差与变异系数。"""
import glob
import json
import os
import re

import numpy as np

if hasattr(__import__("sys").stdout, "reconfigure"):
    __import__("sys").stdout.reconfigure(encoding="utf-8", errors="replace")

D = "experiments/repeat"


def main():
    groups = {}
    for p in sorted(glob.glob(os.path.join(D, "*.json"))):
        m = re.match(r"(.+?)_(r18|r50|vit)_run(\d)\.json", os.path.basename(p))
        if not m:
            continue
        data, arch, run = m.group(1), m.group(2), int(m.group(3))
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        for prec in ("fp32", "fp16", "int8"):
            v = d.get("results", {}).get(prec, {})
            if v and "error" not in v:
                groups.setdefault((data, arch, prec), []).append(v["p50_ms"])

    print("| 数据集 | 架构 | 精度 | n | p50 均值 (ms) | 极差 | CV |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: |")
    for k in sorted(groups):
        v = np.array(groups[k])
        rng = v.max() - v.min()
        cv = v.std(ddof=1) / v.mean() if len(v) > 1 else 0.0
        print(f"| {k[0]} | {k[1]} | {k[2].upper()} | {len(v)} | {v.mean():.4f} "
              f"| {rng:.4f} | {cv*100:.1f}% |")

    allcv = []
    for v in groups.values():
        if len(v) > 1:
            allcv.append(np.std(v, ddof=1) / np.mean(v))
    if allcv:
        print(f"\n**跨配置平均变异系数 {np.mean(allcv)*100:.1f}%，最大 {np.max(allcv)*100:.1f}%**")
    else:
        print("\n（重复测量数据尚在生成）")


if __name__ == "__main__":
    main()
