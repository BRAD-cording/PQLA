"""JRTIP 论文图（程序化生成，v2：修 Fig1 布局与 Fig3 裁切）。

Fig 1: engine-size ratio vs max|Δlogit|（symlog），0.9 阈值线——核心负结果一图自证。
Fig 2: ViT 的 INT8/FP32 延迟比值分布（中位 vs 均值）。
Fig 3: 三架构 FP16/INT8 加速比（95% CI，零基线）。

纪律：Okabe-Ito 色盲安全；柱图零基线；误差棒标类型与 n；矢量 PDF + 300dpi PNG。
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT = "docs/paper/figures"
os.makedirs(OUT, exist_ok=True)

C_R18, C_R50, C_VIT, C_GREY = "#0072B2", "#009E73", "#D55E00", "#666666"
C_F16 = "#56B4E9"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})

# ---------------- Fig 1 ----------------
_best = {}
for p in sorted(glob.glob("experiments/verify/noop_*.json")):
    with open(p, encoding="utf-8") as fh:
        d = json.load(fh)
    key = (d["data"], d["arch"])
    is_tn = "_tn_" in os.path.basename(p)
    if key in _best and not is_tn:
        continue
    _best[key] = (d["int8"]["bytes"] / d["fp32"]["bytes"], d["max_abs_diff"], d["arch"])

pts = {"r18": [], "r50": [], "vit": []}
for (_, arch), (ratio, diff, a) in _best.items():
    pts[a].append((ratio, diff))

fig, ax = plt.subplots(figsize=(3.5, 2.6))
markers = {"r18": "o", "r50": "s", "vit": "^"}
colors = {"r18": C_R18, "r50": C_R50, "vit": C_VIT}
labels = {"r18": "ResNet-18", "r50": "ResNet-50", "vit": "ViT (6 blocks)"}
for arch in ("r18", "r50", "vit"):
    if not pts[arch]:
        continue
    xs = [a for a, _ in pts[arch]]
    ys = [b for _, b in pts[arch]]
    ax.scatter(xs, ys, marker=markers[arch], s=46, c=colors[arch],
               label=labels[arch], edgecolors="black", linewidths=0.4, zorder=3)

ax.set_yscale("symlog", linthresh=1e-4)
ax.set_ylim(-1e-6, 6)
ax.set_xlim(0.02, 1.22)
ax.axvline(0.9, ls="--", lw=0.9, c=C_GREY, zorder=1)
ax.text(0.88, 3e-2, "threshold 0.9", rotation=90, va="top", ha="right",
        fontsize=6.3, color=C_GREY)
ax.set_xlabel("Engine-size ratio  (INT8 / FP32)")
ax.set_ylabel("max |Δlogit|  (INT8 vs FP32)")
ax.set_title("INT8 is either applied or it is not")
ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.46, 0.63), title="Architecture", title_fontsize=6.5)


ax.text(0.985, -4e-6, "Δ = 0", fontsize=6.0, ha="left", va="bottom", color=C_GREY)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_noop_scatter.pdf"))
fig.savefig(os.path.join(OUT, "fig1_noop_scatter.png"), dpi=300)
plt.close(fig)
print("fig1 ok", {k: len(v) for k, v in pts.items()})

# ---------------- Fig 2 ----------------
ratios = []
for p in glob.glob("experiments/sweep30n/*.json"):
    with open(p, encoding="utf-8") as fh:
        r = json.load(fh)
    if r.get("variant", "dense") != "dense" or "base" not in r or r["arch"] != "vit":
        continue
    try:
        ratios.append(r["results"]["fp32"]["p50_ms"] / r["results"]["int8"]["p50_ms"])
    except Exception:  # noqa: BLE001
        pass
ratios = np.array(ratios)

fig, ax = plt.subplots(figsize=(3.5, 2.4))
ax.hist(ratios, bins=np.linspace(0.3, 1.3, 21), color=C_F16, edgecolor="black", linewidth=0.4)
ax.axvline(np.median(ratios), color=C_R18, lw=1.4, label=f"median = {np.median(ratios):.3f}")
ax.axvline(ratios.mean(), color=C_VIT, lw=1.4, ls="--", label=f"mean = {ratios.mean():.3f}")
ax.axvline(1.0, color=C_GREY, lw=0.8, ls=":", label="no effect (1.0)")
ax.set_xlabel("ViT latency ratio  (FP32 / INT8)")
ax.set_ylabel("Configurations")
ax.set_title(f"ViT: {len(ratios)} runs, every engine FP32-only")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_vit_ratio.pdf"))
fig.savefig(os.path.join(OUT, "fig2_vit_ratio.png"), dpi=300)
plt.close(fig)
print("fig2 ok", len(ratios))

# ---------------- Fig 3 ----------------
st = {"r18": {"fp16": [], "int8": []}, "r50": {"fp16": [], "int8": []},
      "vit": {"fp16": [], "int8": []}}
for p in glob.glob("experiments/sweep30n/*.json"):
    with open(p, encoding="utf-8") as fh:
        r = json.load(fh)
    if r.get("variant", "dense") != "dense" or "base" not in r:
        continue
    a = r["arch"]
    try:
        st[a]["fp16"].append(r["results"]["fp32"]["p50_ms"] / r["results"]["fp16"]["p50_ms"])
        st[a]["int8"].append(r["results"]["fp32"]["p50_ms"] / r["results"]["int8"]["p50_ms"])
    except Exception:  # noqa: BLE001
        pass


def ci95(v):
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), h


archs = ["r18", "r50", "vit"]
x = np.arange(len(archs))
w = 0.36
fig, ax = plt.subplots(figsize=(3.5, 2.8))
for k, (prec, col, hatch) in enumerate((("fp16", C_F16, ""), ("int8", C_R18, "///"))):
    means, errs = [], []
    for a in archs:
        m, h = ci95(st[a][prec])
        means.append(m)
        errs.append(h)
    pos = x + (k - 0.5) * w
    ax.bar(pos, means, w, yerr=errs, capsize=2, color=col, hatch=hatch,
           edgecolor="black", linewidth=0.5, label=prec.upper(),
           error_kw={"lw": 0.8})
    for xi, m, h in zip(pos, means, errs):
        txt = f"{m:.2f}"
        if prec == "int8" and abs(xi - (2 + 0.5 * w)) < 1e-6:
            txt += "*"
        ax.text(xi, m + h + 0.10, txt, ha="center", fontsize=6.2)

ax.set_xticks(x)
ax.set_xticklabels(["ResNet-18", "ResNet-50", "ViT"])
ax.set_ylabel("Speedup over FP32  (p50, batch 1)")
ax.set_ylim(0, 5.2)
ax.axhline(1.0, color=C_GREY, lw=0.7, ls=":")
ax.set_title("FP16 pays off; INT8 does not apply to the ViT")
ax.legend(frameon=False, loc="upper right", title="Precision", title_fontsize=7)
fig.text(0.5, 0.045, "Error bars: 95% CI over 27 runs per architecture (9 datasets x 3 seeds).",
         ha="center", fontsize=6.0)
fig.text(0.5, 0.012, "* engine-size ratio 1.00: INT8 was not applied to this model (see Fig. 1).",
         ha="center", fontsize=6.0, color=C_VIT)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(os.path.join(OUT, "fig3_speedup.pdf"))
fig.savefig(os.path.join(OUT, "fig3_speedup.png"), dpi=300)
plt.close(fig)
print("fig3 ok")
