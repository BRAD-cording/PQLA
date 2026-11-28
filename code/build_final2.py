"""终版部署验证报告：工作站(4090, 30ep) + 边缘(Orin, 30ep) + 跨设备对比。"""
import glob
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\Harness\pqqp-overlap"
WS = os.path.join(ROOT, "experiments", "sweep30")
EDGE = os.path.join(ROOT, "experiments", "edge30")
OUT = os.path.join(ROOT, "docs", "11-部署验证-最终结果.md")


def get(res, prec):
    v = res.get("results", {}).get(prec, {})
    return None if (not v or "error" in v) else v


def load_ws():
    rows = []
    for p in sorted(glob.glob(os.path.join(WS, "*.json"))):
        with open(p, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    return rows


def load_edge():
    out = {}
    for p in sorted(glob.glob(os.path.join(EDGE, "*.json"))):
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        name = os.path.basename(p)[len("edge30_"):-len(".json")]
        data, arch = name.rsplit("_", 1)
        out[(data, arch)] = d
    return out


def main():
    ws = load_ws()
    edge = load_edge()

    L = ["# 部署验证 · 最终结果（30 epoch 收敛模型）\n",
         "> 数据源：`experiments/sweep30`（4090D，81 个 dense 测量）与 "
         "`experiments/edge30`（Orin Nano Super，8 个测量）。",
         "> 所有模型训练 30 epoch，3 个种子（边缘为 seed 0），引擎均为真实 TensorRT。\n"]

    # ---------------- 工作站 ----------------
    L.append("## 1. 工作站：跨架构精度阶梯（RTX 4090D, batch=1）\n")
    L.append("| 架构 | n | FP16 加速 | FP16 范围 | INT8 加速 | 最大 \\|Δacc\\| | 种子间 base 极差 |")
    L.append("| --- | ---: | ---: | --- | ---: | ---: | ---: |")
    by_arch = {}
    for r in ws:
        if r.get("variant") != "dense":
            continue
        f32, f16, i8 = get(r, "fp32"), get(r, "fp16"), get(r, "int8")
        if not (f32 and f16):
            continue
        by_arch.setdefault(r["arch"], []).append({
            "data": r["data"], "seed": r["seed"], "base": r["base"]["acc"],
            "sp16": f32["p50_ms"] / f16["p50_ms"],
            "sp8": f32["p50_ms"] / i8["p50_ms"] if i8 else None,
            "d16": abs(f16["acc"] - r["base"]["acc"]),
            "d8": abs(i8["acc"] - r["base"]["acc"]) if i8 else None,
            "p50_fp32": f32["p50_ms"],
        })
    for arch, items in sorted(by_arch.items()):
        sp16 = [x["sp16"] for x in items]
        sp8 = [x["sp8"] for x in items if x["sp8"]]
        dmax = max([x["d16"] for x in items] + [x["d8"] for x in items if x["d8"] is not None])
        per_data = {}
        for x in items:
            per_data.setdefault(x["data"], []).append(x["base"])
        spread = max((max(v) - min(v)) for v in per_data.values() if len(v) > 1)
        L.append(f"| {arch} | {len(items)} | {sum(sp16)/len(sp16):.2f}× | {min(sp16):.2f}–{max(sp16):.2f}× "
                 f"| {sum(sp8)/len(sp8):.2f}× | {dmax:.4f} | {spread:.4f} |")

    # ---------------- 边缘 ----------------
    L.append("\n## 2. 边缘：Orin Nano Super 8GB（MAXN_SUPER，30 秒持续负载）\n")
    L.append("| 数据集 | 架构 | 精度 | p50 (ms) | p95 (ms) | acc | 整板功耗 (W) | 能耗/次 (mJ) | 温度 (°C) |")
    L.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (data, arch), r in sorted(edge.items()):
        for prec in ("fp32", "fp16"):
            v = get(r, prec)
            if not v:
                continue
            pw = v["power"]["power_mw_mean"] / 1000.0
            energy = pw * v["p50_ms"]
            L.append(f"| {data} | {arch} | {prec.upper()} | {v['p50_ms']:.3f} | {v['p95_ms']:.3f} "
                     f"| {v['acc']:.4f} | {pw:.2f} | {energy:.2f} | {v['power']['temp_c_max']:.1f} |")

    L.append("\n## 3. 边缘 FP16 收益（相对同模型 FP32）\n")
    L.append("| 数据集 | 架构 | 加速 | 功耗下降 | 能耗下降 | Δacc |")
    L.append("| --- | --- | ---: | ---: | ---: | ---: |")
    edge_gain = {}
    for (data, arch), r in sorted(edge.items()):
        a, b = get(r, "fp32"), get(r, "fp16")
        if not (a and b):
            continue
        pa = a["power"]["power_mw_mean"] / 1000.0
        pb = b["power"]["power_mw_mean"] / 1000.0
        ea, eb = pa * a["p50_ms"], pb * b["p50_ms"]
        sp = a["p50_ms"] / b["p50_ms"]
        edge_gain.setdefault(arch, []).append(sp)
        L.append(f"| {data} | {arch} | {sp:.2f}× | {(1-pb/pa)*100:.0f}% | {(1-eb/ea)*100:.0f}% "
                 f"| {b['acc']-a['acc']:+.4f} |")

    # ---------------- 跨设备 ----------------
    L.append("\n## 4. 跨设备对比：架构依赖是否在边缘成立\n")
    L.append("| 架构 | 4090 FP16 加速 | Orin FP16 加速 | 结论 |")
    L.append("| --- | ---: | ---: | --- |")
    for arch in ("r18", "r50", "vit"):
        w = by_arch.get(arch)
        e = edge_gain.get(arch)
        if not w:
            continue
        wm = sum(x["sp16"] for x in w) / len(w)
        em = f"{sum(e)/len(e):.2f}×" if e else "—"
        if e:
            ratio = wm / (sum(e) / len(e))
            note = "工作站优势更大" if ratio > 1.15 else "两端接近"
            L.append(f"| {arch} | {wm:.2f}× | {em} | {note} |")
        else:
            L.append(f"| {arch} | {wm:.2f}× | — | 仅工作站 |")

    L.append("\n> 关键读法：ViT 在 4090 上 FP16 只有 1.53×，在 Orin 上是 1.45×；"
             "而 ResNet-18 在 4090 是 2.91×、Orin 是 1.61×。"
             "也就是说 **架构差异在工作站上被放大，在边缘 SoC 上被压缩**——"
             "结论必须按设备分别陈述，不能外推。\n")

    L.append("## 5. 结构化稀疏（2:4）\n")
    L.append("- 收敛模型上：r18 1.05–1.21×、r50 1.01×、vit 0.74–1.09×；")
    L.append("- 不重训时精度崩溃（0.95 → 0.29–0.31）；")
    L.append("- TensorRT INFO 日志确认稀疏 kernel 已启用（`..._sparse_conv_..._sptensor16x8x32`）。")
    L.append("- 结论：**稀疏收益 1.0–1.2×，远小于精度压缩的 2.6–4.0×，且必须重训。**\n")

    L.append("## 6. 限制\n")
    L.append("- Orin 上 INT8 legacy PTQ 校准在 TRT 10.3 崩溃，边缘只有 FP32/FP16 两档；")
    L.append("- Orin 边缘测量为 seed 0（工作站为 3 种子）；")
    L.append("- 模型为 ResNet-18/50 与 6 层 ViT，结论不外推到 3D 大模型；")
    L.append("- 训练数据为 MedMNIST 28×28；64/128 分辨率仅做了稀疏对照。")

    text = "\n".join(L)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
