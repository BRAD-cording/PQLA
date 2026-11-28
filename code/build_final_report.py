"""合成最终部署报告：工作站(4090) + 边缘(Orin)，含能耗。"""
import glob
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WS = r"D:\Harness\pqqp-overlap\experiments\deploy\SUMMARY.json"
EDGE = r"D:\Harness\pqqp-overlap\experiments\edge"
OUT = r"D:\Harness\pqqp-overlap\docs\11-部署验证-最终结果.md"


def load_edge():
    rows = {}
    for p in glob.glob(os.path.join(EDGE, "edge_*.json")):
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        name = os.path.basename(p)[len("edge_"):-len(".json")]
        rows[name] = d
    return rows


def main():
    with open(WS, encoding="utf-8") as fh:
        ws = json.load(fh)
    edge = load_edge()

    ws_map = {}
    for r in ws:
        ws_map[(r["data"], r["prec"])] = r

    lines = ["# 部署验证 · 最终结果（工作站 + 边缘）\n",
             "> 生成于本脚本；数据源：`experiments/deploy/SUMMARY.json`（4090D 全量 9 数据集）"
             "与 `experiments/edge/edge_*.json`（Orin Nano Super 4 数据集）。\n"]

    # ---------- 工作站 ----------
    lines.append("## 1. 工作站（RTX 4090D，batch=1，真实 TensorRT 引擎）\n")
    lines.append("| 数据集 | FP16 p50 (ms) | FP16 加速 | INT8 p50 (ms) | INT8 加速 | 最大 Δacc | 判定 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    n_pass = 0
    n_total = 0
    for data in sorted({k[0] for k in ws_map}):
        f32 = ws_map.get((data, "fp32"))
        f16 = ws_map.get((data, "fp16"))
        i8 = ws_map.get((data, "int8"))
        if not f32:
            continue
        sp16 = f32["p50"] / f16["p50"] if f16 else float("nan")
        sp8 = f32["p50"] / i8["p50"] if i8 else float("nan")
        deltas = [x["delta"] for x in (f16, i8) if x and x["delta"] is not None]
        worst = min(deltas) if deltas else float("nan")
        verdicts = [x["verdict"] for x in (f16, i8) if x]
        v = "PASS" if all(x == "PASS" for x in verdicts) else "FAIL"
        n_pass += sum(1 for x in verdicts if x == "PASS")
        n_total += len(verdicts)
        lines.append(f"| {data} | {f16['p50']:.3f} | {sp16:.2f}× | {i8['p50']:.3f} | {sp8:.2f}× "
                     f"| {worst:+.4f} | {v} |")
    lines.append(f"\n**工作站判定：PASS {n_pass}/{n_total}**（准则：Δacc ≥ −0.02 且 engine ≤ 100MB）\n")

    # ---------- 边缘 ----------
    lines.append("## 2. 边缘（Jetson Orin Nano Super 8GB，MAXN_SUPER，30s 持续负载）\n")
    lines.append("| 数据集 | 精度 | p50 (ms) | p95 (ms) | acc | 整板功耗 (W) | 能耗/次 (mJ) | 温度 (°C) |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    edge_rows = []
    for name in sorted(edge):
        r = edge[name]
        for prec in ("fp32", "fp16"):
            v = r["results"].get(prec, {})
            if "error" in v or not v:
                continue
            pw = v["power"]["power_mw_mean"] / 1000.0
            energy = pw * v["p50_ms"]
            lines.append(f"| {name} | {prec.upper()} | {v['p50_ms']:.3f} | {v['p95_ms']:.3f} "
                         f"| {v['acc']:.4f} | {pw:.2f} | {energy:.2f} | {v['power']['temp_c_max']:.1f} |")
            edge_rows.append({"data": name, "prec": prec, "p50": v["p50_ms"], "acc": v["acc"],
                              "power_w": pw, "energy_mj": energy,
                              "temp": v["power"]["temp_c_max"]})

    lines.append("\n## 3. 边缘 FP16 相对 FP32 的收益（同一引擎、同一批样本）\n")
    lines.append("| 数据集 | 加速 | 功耗下降 | 能耗下降 | Δacc |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for name in sorted(edge):
        rows = {r["prec"]: r for r in edge_rows if r["data"] == name}
        if "fp32" not in rows or "fp16" not in rows:
            continue
        a, b = rows["fp32"], rows["fp16"]
        lines.append(f"| {name} | {a['p50']/b['p50']:.2f}× | {(1-b['power_w']/a['power_w'])*100:.0f}% "
                     f"| {(1-b['energy_mj']/a['energy_mj'])*100:.0f}% | {b['acc']-a['acc']:+.4f} |")

    lines.append("\n## 4. 结构化稀疏（2:4）结论\n")
    lines.append("- TensorRT INFO 日志确认稀疏 kernel 已启用（`..._sparse_conv_..._sptensor16x8x32`，40 条）；")
    lines.append("- 但在 ResNet-18@28×28 上，batch=1/8/32 均**无加速**（0.93×–1.04×）；")
    lines.append("- 未重训的 2:4 直接损毁精度（path 0.7886→0.3755，oct 0.7600→0.2500）。")
    lines.append("- 结论：**部署包络由精度决定，不由稀疏决定。**\n")

    lines.append("## 5. 限制\n")
    lines.append("- Orin 上 INT8 的 legacy PTQ 校准在 TRT 10.3 稳定崩溃，需显式 Q/DQ；")
    lines.append("- Orin 只测了 4 个代表性数据集（按方案设计，全量在工作站）；")
    lines.append("- Orin 内存 7.4GB 已用 5.4GB（同机运行 llama-server），workspace 限制为 256MB；")
    lines.append("- Orin 引擎由 SM 8.7 本地构建，与 4090（SM 8.9）不可互换。")

    text = "\n".join(lines)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
