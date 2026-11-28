"""R2.6：用 engine 体积比（结构证据，不受计时噪声影响）判断 INT8 是否在
所有 batch 与数据集上都是 no-op。"""
import glob
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

D = sys.argv[1] if len(sys.argv) > 1 else "experiments/batcharch9"


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(D, "*.json"))):
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        m = {}
        for x in d["matrix"]:
            if "error" not in x:
                m[(x["prec"], x["batch"])] = x
        for b in sorted({k[1] for k in m}):
            f32, i8 = m.get(("fp32", b)), m.get(("int8", b))
            if f32 and i8:
                rows.append((d["data"], d["arch"], b, f32["bytes"], i8["bytes"]))

    print("| 数据集 | 架构 | batch | FP32 (MB) | INT8 (MB) | 体积比 | INT8 生效 |")
    print("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    for data, arch, b, f32, i8 in rows:
        r = i8 / f32
        print(f"| {data} | {arch} | {b} | {f32/1e6:.2f} | {i8/1e6:.2f} | **{r:.3f}** "
              f"| {'否' if r > 0.9 else '是'} |")

    by_arch = {}
    for _, arch, _, f32, i8 in rows:
        by_arch.setdefault(arch, []).append(i8 / f32)
    print("\n按架构平均体积比：")
    for a, v in sorted(by_arch.items()):
        print(f"- {a}: {sum(v)/len(v):.3f}（n={len(v)}）")


if __name__ == "__main__":
    main()
