"""终版报告生成器（论文表 1–5 的数据源）。

输入：
  experiments/sweep30n/        工作站 30ep × 3 架构 × 9 数据集 × 3 种子（train-only 归一化）
  experiments/verify/noop_*    INT8 是否真生效（体积比）
  experiments/batcharch(9)/    batch 扫描
  experiments/edge30/          边缘（旧模型，仅作协议留档）
  experiments/orin_evidence/   端到端 / 热稳态 / INT8 失败证据
输出：docs/18-终版结果表.md
"""
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.environ.get("PQQP_ROOT", r"D:\Harness\pqqp-overlap")
OUT = os.path.join(ROOT, "docs", "18-终版结果表.md")


def load_dir(sub):
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "experiments", sub, "*.json"))):
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        if "base" in d or "results" in d:
            rows.append(d)
    return rows


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def main():
    ws = [r for r in load_dir("sweep30n") if r.get("variant", "dense") == "dense"]
    L = ["# 18 · 终版结果表（自动生成）\n",
         f"> 工作站记录 {len(ws)} 条。所有模型：30 epoch，train-only 归一化。\n"]

    # ---- 表 1：加速比 ----
    L.append("## 表 1 · 精度阶梯加速比（batch=1，真实 TensorRT）\n")
    L.append("| 架构 | n | FP16 | 95%CI | INT8 | 95%CI |")
    L.append("| --- | ---: | ---: | --- | ---: | --- |")
    by_arch = {}
    for r in ws:
        f32, f16, i8 = (r["results"].get(p, {}) for p in ("fp32", "fp16", "int8"))
        if "error" in f32 or "error" in f16:
            continue
        rec = {"sp16": f32["p50_ms"] / f16["p50_ms"]}
        if i8 and "error" not in i8:
            rec["sp8"] = f32["p50_ms"] / i8["p50_ms"]
        by_arch.setdefault(r["arch"], []).append(rec)
    for arch, rs in sorted(by_arch.items()):
        s16 = [x["sp16"] for x in rs]
        s8 = [x["sp8"] for x in rs if "sp8" in x]
        l16, u16 = ci95(s16)
        l8, u8 = ci95(s8) if s8 else (float("nan"), float("nan"))
        note = " ⚠️ no-op" if arch == "vit" else ""
        L.append(f"| {arch} | {len(rs)} | {np.mean(s16):.2f}× | [{l16:.2f}, {u16:.2f}] "
                 f"| {np.mean(s8):.2f}×{note} | [{l8:.2f}, {u8:.2f}] |")
    L.append("\n> ⚠️ ViT 的 INT8 引擎体积比为 1.00（未量化），该行数值仅表示\"启用 INT8 后的延迟\"，"
             "**不代表 INT8 的收益**。")

    # ---- 表 2：INT8 no-op（优先 train-only 模型；旧模型单列）----
    L.append("\n## 表 2 · INT8 是否真的启用（体积比判据，train-only 模型）\n")
    L.append("| 数据集 | 架构 | max\\|Δlogit\\| | FP32 (MB) | INT8 (MB) | 体积比 | 判定 |")
    L.append("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    tn, old = {}, {}
    for p in sorted(glob.glob(os.path.join(ROOT, "experiments", "verify", "noop_*.json"))):
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        key = (d["data"], d["arch"])
        (tn if "_tn_" in os.path.basename(p) else old)[key] = d

    def row(d):
        f32, i8 = d["fp32"]["bytes"], d["int8"]["bytes"]
        ratio = i8 / f32
        verdict = "已量化" if ratio < 0.9 else "**未量化**"
        return (f"| {d['data']} | {d['arch']} | {d['max_abs_diff']:.2e} | {f32/1e6:.2f} "
                f"| {i8/1e6:.2f} | **{ratio:.2f}** | {verdict} |")

    for key in sorted(set(tn) | set(old)):
        L.append(row(tn.get(key) or old[key]))

    if tn and old:
        L.append("\n> 表中优先采用 train-only 归一化重训模型；旧模型结果作为复现证据另存。")

    # ---- 表 3：边缘 ----
    L.append("\n## 表 3 · 边缘（Orin Nano Super）\n")
    ev = os.path.join(ROOT, "experiments", "edge30n")
    e2e = os.path.join(ev, "e2e30n_pathmnist_r18.json")
    if os.path.exists(e2e):
        with open(e2e, encoding="utf-8") as fh:
            d = json.load(fh)
        for prec in ("fp32", "fp16"):
            v = d["results"].get(prec, {})
            if v:
                L.append(f"- 端到端 {prec.upper()}（train-only 模型）: p50={v['e2e_p50_ms']:.3f} ms，"
                         f"预处理占比 {v['preprocess_share']*100:.1f}%")
    ev_old = os.path.join(ROOT, "experiments", "orin_evidence")
    p = os.path.join(ev_old, "thermal_pathmnist_r18.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        for prec in ("fp32", "fp16"):
            s = d["results"].get(prec, {}).get("sustained", {})
            if s:
                L.append(f"- 10min 持续负载 {prec.upper()}: {s['power_mw_mean']/1000:.2f} W，"
                         f"温度峰值 {s['temp_c_max']} °C，GPU 频率最低 {s['gr3d_pct_min']:.0f}%（功耗与权重无关）")

    # ---- 表 4：稀疏 ----
    L.append("\n## 表 4 · 2:4 结构化稀疏（相对同分辨率稠密）\n")
    s24 = [r for r in load_dir("sweep30n") if r.get("variant") == "s24"]
    if s24:
        L.append("| 数据集 | 架构 | 稠密 p50 | 2:4 p50 | 稀疏加速 | 稠密 acc | 2:4 acc |")
        L.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
        ws_map = {(r["data"], r["arch"], r["seed"]): r for r in ws}
        for r in s24:
            d0 = ws_map.get((r["data"], r["arch"], r["seed"]))
            if not d0:
                continue
            a = d0["results"].get("fp16", {}).get("p50_ms")
            b = r["results"].get("fp16", {}).get("p50_ms")
            if a and b:
                L.append(f"| {r['data']} | {r['arch']} | {a:.4f} | {b:.4f} | {a/b:.2f}× "
                         f"| {d0['base']['acc']:.4f} | {r['base']['acc']:.4f} |")
    else:
        L.append("（稀疏对照尚在队列中）")

    text = "\n".join(L)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
