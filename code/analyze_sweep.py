"""汇总扫描结果：跨架构（A）、跨种子、跨分辨率×稀疏（B）。"""
import glob
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SWEEP = sys.argv[1] if len(sys.argv) > 1 else "experiments/sweep"


def load():
    rows = []
    for p in sorted(glob.glob(os.path.join(SWEEP, "*.json"))):
        if "smoke" in os.path.basename(p):
            continue
        with open(p, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    return rows


def get(res, prec):
    v = res.get("results", {}).get(prec, {})
    return None if (not v or "error" in v) else v


def main():
    rows = load()
    dense = [r for r in rows if r.get("variant") == "dense"]
    s24 = [r for r in rows if r.get("variant") == "s24"]

    print("# 扫描汇总\n")
    print(f"dense {len(dense)} 条，s24 {len(s24)} 条，总 {len(rows)} 条\n")

    # ---------- A1: 跨架构 ----------
    print("## A1. 跨架构：FP16 / INT8 加速比与精度变化（28×28，dense）\n")
    print("| 架构 | n | FP16 加速(均值) | FP16 范围 | INT8 加速(均值) | 最大 |Δacc| | 种子间 Δbase 极差 |")
    print("| --- | ---: | ---: | --- | ---: | ---: | ---: |")
    by_arch = {}
    for r in dense:
        if r.get("img") != 28:
            continue
        fp32, fp16, i8 = get(r, "fp32"), get(r, "fp16"), get(r, "int8")
        if not (fp32 and fp16):
            continue
        sp16 = fp32["p50_ms"] / fp16["p50_ms"]
        sp8 = fp32["p50_ms"] / i8["p50_ms"] if i8 else None
        base = r["base"]["acc"]
        d16 = fp16["acc"] - base
        d8 = (i8["acc"] - base) if i8 else None
        by_arch.setdefault(r["arch"], []).append(
            {"data": r["data"], "seed": r["seed"], "sp16": sp16, "sp8": sp8,
             "d16": d16, "d8": d8, "base": base})

    for arch, items in sorted(by_arch.items()):
        sp16 = [x["sp16"] for x in items]
        sp8 = [x["sp8"] for x in items if x["sp8"]]
        deltas = [abs(x["d16"]) for x in items] + [abs(x["d8"]) for x in items if x["d8"] is not None]
        # 种子间 base 极差：同一 (data, arch) 下不同 seed 的 base
        per_data = {}
        for x in items:
            per_data.setdefault(x["data"], []).append(x["base"])
        spread = max((max(v) - min(v)) for v in per_data.values() if len(v) > 1) if any(
            len(v) > 1 for v in per_data.values()) else 0.0
        print(f"| {arch} | {len(items)} | {sum(sp16)/len(sp16):.2f}× | "
              f"{min(sp16):.2f}–{max(sp16):.2f}× | "
              f"{sum(sp8)/len(sp8):.2f}× | {max(deltas):.4f} | {spread:.4f} |")

    # ---------- A2: 分辨率 ----------
    print("\n## A2. 分辨率扫描（dense）\n")
    print("| 架构 | 分辨率 | n | FP16 p50 (ms) | FP16 加速 | INT8 加速 | 最大 |Δacc| |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    by_ri = {}
    for r in dense:
        by_ri.setdefault((r["arch"], r["img"]), []).append(r)
    for (arch, img), items in sorted(by_ri.items()):
        sp16, sp8, dmax = [], [], 0.0
        for r in items:
            fp32, fp16, i8 = get(r, "fp32"), get(r, "fp16"), get(r, "int8")
            if not (fp32 and fp16):
                continue
            sp16.append(fp32["p50_ms"] / fp16["p50_ms"])
            if i8:
                sp8.append(fp32["p50_ms"] / i8["p50_ms"])
                dmax = max(dmax, abs(i8["acc"] - r["base"]["acc"]))
            dmax = max(dmax, abs(fp16["acc"] - r["base"]["acc"]))
        if not sp16:
            continue
        print(f"| {arch} | {img} | {len(sp16)} | {sum(x for x in sp16)/len(sp16)*0 + 0:.0f} | "
              f"{sum(sp16)/len(sp16):.2f}× | {sum(sp8)/len(sp8):.2f}× | {dmax:.4f} |")

    # ---------- B: 稀疏收益 vs 分辨率 ----------
    print("\n## B. 2:4 稀疏收益（相对同分辨率稠密，per-sample p50）\n")
    print("| 数据集 | 架构 | 分辨率 | 稠密 p50 (ms) | 2:4 p50 (ms) | 稀疏加速 | 稠密 acc | 2:4 acc |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    dense_map = {(r["data"], r["arch"], r["img"], r["seed"]): r for r in dense}
    for r in sorted(s24, key=lambda x: (x["data"], x["arch"], x["img"])):
        key = (r["data"], r["arch"], r["img"], r["seed"])
        d = dense_map.get(key)
        if not d:
            continue
        dv, sv = get(d, "fp16"), get(r, "fp16")
        if not (dv and sv):
            continue
        print(f"| {r['data']} | {r['arch']} | {r['img']} | {dv['p50_ms']:.4f} | {sv['p50_ms']:.4f} "
              f"| {dv['p50_ms']/sv['p50_ms']:.2f}× | {d['base']['acc']:.4f} | {r['base']['acc']:.4f} |")


    # ---------- C: 异常点 ----------
    print("\n## C. 需要解释的异常点\n")
    print("### C1. |Δacc| > 0.01 的配置（精度损失显著）\n")
    print("| 数据集 | 架构 | 分辨率 | 种子 | 精度 | base acc | engine acc | Δacc |")
    print("| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |")
    for r in dense:
        base = r["base"]["acc"]
        for prec in ("fp16", "int8"):
            v = get(r, prec)
            if not v:
                continue
            d = v["acc"] - base
            if abs(d) > 0.01:
                print(f"| {r['data']} | {r['arch']} | {r['img']} | {r['seed']} | {prec.upper()} "
                      f"| {base:.4f} | {v['acc']:.4f} | {d:+.4f} |")

    print("\n### C2. 加速比 < 1.10× 的配置（精度压缩无收益甚至倒退）\n")
    print("| 数据集 | 架构 | 分辨率 | 种子 | 精度 | FP32 p50 | 该精度 p50 | 加速 |")
    print("| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |")
    for r in dense:
        fp32 = get(r, "fp32")
        if not fp32:
            continue
        for prec in ("fp16", "int8"):
            v = get(r, prec)
            if not v:
                continue
            sp = fp32["p50_ms"] / v["p50_ms"]
            if sp < 1.10:
                print(f"| {r['data']} | {r['arch']} | {r['img']} | {r['seed']} | {prec.upper()} "
                      f"| {fp32['p50_ms']:.4f} | {v['p50_ms']:.4f} | {sp:.2f}× |")


if __name__ == "__main__":
    main()
