"""汇总 INT8 no-op 检测：输出差异 + engine 体积比，判定"量化程度"。"""
import glob
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

D = "experiments/verify"


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(D, "noop_*.json"))):
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        fp32 = d.get("fp32", {}).get("bytes")
        int8 = d.get("int8", {}).get("bytes")
        rows.append({
            "data": d.get("data"), "arch": d.get("arch"),
            "diff": d.get("max_abs_diff"),
            "fp32_mb": fp32 / 1e6 if fp32 else None,
            "int8_mb": int8 / 1e6 if int8 else None,
            "ratio": (int8 / fp32) if (fp32 and int8) else None,
        })

    print("| 数据集 | 架构 | max\\|Δlogit\\| | FP32 (MB) | INT8 (MB) | 体积比 | 判定 |")
    print("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    for r in rows:
        if r["ratio"] is None:
            verdict = "无数据"
        elif r["ratio"] > 0.9:
            verdict = "**未量化（no-op）**"
        elif r["ratio"] > 0.6:
            verdict = "部分量化"
        else:
            verdict = "已量化"
        print(f"| {r['data']} | {r['arch']} | {r['diff']:.2e} | "
              f"{r['fp32_mb']:.2f} | {r['int8_mb']:.2f} | {r['ratio']:.2f} | {verdict} |")

    by_arch = {}
    for r in rows:
        if r["ratio"]:
            by_arch.setdefault(r["arch"], []).append(r["ratio"])
    print("\n按架构平均体积比：")
    for a, v in sorted(by_arch.items()):
        print(f"- {a}: {sum(v)/len(v):.2f}（n={len(v)}）")


if __name__ == "__main__":
    main()
