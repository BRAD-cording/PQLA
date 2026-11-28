"""batch × 架构：每个 batch 下 FP16/INT8 相对 FP32 的 per-sample 加速比。"""
import glob
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

D = sys.argv[1] if len(sys.argv) > 1 else "experiments/batcharch"


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(D, "*.json"))):
        with open(p, encoding="utf-8") as fh:
            rows.append(json.load(fh))

    print("# batch × 架构：精度压缩的 per-sample 加速比\n")
    print("| 数据集 | 架构 | batch | FP16 | INT8 |")
    print("| --- | --- | ---: | ---: | ---: |")

    summary = {}
    for r in rows:
        m = {}
        for x in r["matrix"]:
            if "error" not in x:
                m[(x["prec"], x["batch"])] = x
        for b in sorted({k[1] for k in m}):
            f32, f16, i8 = m.get(("fp32", b)), m.get(("fp16", b)), m.get(("int8", b))
            if not f32:
                continue
            s16 = f32["ms_per_sample"] / f16["ms_per_sample"] if f16 else None
            s8 = f32["ms_per_sample"] / i8["ms_per_sample"] if i8 else None
            print(f"| {r['data']} | {r['arch']} | {b} | "
                  f"{'—' if s16 is None else f'{s16:.2f}×'} | {'—' if s8 is None else f'{s8:.2f}×'} |")
            summary.setdefault((r["arch"], b), []).append((s16, s8))

    print("\n## 按架构汇总（跨数据集均值）\n")
    print("| 架构 | batch | FP16 均值 | INT8 均值 | INT8 最小值 |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for (arch, b), vals in sorted(summary.items()):
        s16 = [v[0] for v in vals if v[0] is not None]
        s8 = [v[1] for v in vals if v[1] is not None]
        print(f"| {arch} | {b} | {sum(s16)/len(s16):.2f}× | "
              f"{sum(s8)/len(s8):.2f}× | {min(s8):.2f}× |")


if __name__ == "__main__":
    main()
