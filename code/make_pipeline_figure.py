"""Figure 1: study design / deployment pipeline schematic (programmatic, no AI images)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = "docs/paper/figures"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42})

C_DATA, C_TRAIN, C_BUILD, C_CHECK, C_MEAS, C_STAT = (
    "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#E69F00", "#CC79A7")

fig, ax = plt.subplots(figsize=(7.0, 2.55))
ax.set_xlim(0, 14.6)
ax.set_ylim(0, 5.6)
ax.axis("off")


def box(x, y, w, h, title, body, colour):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                linewidth=0.8, edgecolor="black", facecolor=colour, alpha=0.22))
    ax.text(x + w / 2, y + h - 0.34, title, ha="center", va="top",
            fontsize=7.8, fontweight="bold")
    ax.text(x + w / 2, y + h - 0.80, body, ha="center", va="top", fontsize=6.3, linespacing=1.35)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9,
                                 linewidth=0.9, color="#444444", shrinkA=0, shrinkB=0))


box(0.15, 2.05, 2.15, 2.0, "Data", "9 MedMNIST sets\n3 splits\nSHA-256 audit", C_DATA)
box(2.75, 2.05, 2.15, 2.0, "Train", "R18 / R50 / ViT\n30 epochs, 3 seeds\ntrain-only norm", C_TRAIN)
box(5.35, 2.05, 2.35, 2.0, "Build", "ONNX opset 17\nTensorRT per device\nFP32/FP16/INT8/2:4", C_BUILD)
box(8.15, 2.05, 2.35, 2.0, "Verify", "engine-size ratio\nlayer-by-layer dtype\ntopology sweep", C_CHECK)
box(10.95, 2.05, 1.65, 2.0, "Measure", "p50/p95\npower, temp\ne2e, 600 s", C_MEAS)
box(13.05, 2.05, 1.45, 2.0, "Analyse", "CI, BH-FDR\nTOST\ncluster CI", C_STAT)

for x1, x2 in ((2.30, 2.75), (4.90, 5.35), (7.70, 8.15), (10.50, 10.95), (12.60, 13.05)):
    arrow(x1, 3.05, x2, 3.05)

ax.text(7.3, 1.45,
        "Devices: 2× RTX 4090 D (SM 8.9, TRT 10.16 & 10.3)  ·  1× RTX 4060 Laptop (8 GB)  ·  1× Jetson Orin Nano Super (SM 8.7, TRT 10.3)",
        ha="center", fontsize=6.4)
ax.text(7.3, 1.05,
        "Every claimed INT8 gain is gated on the engine-size ratio; engines are rebuilt per device because they are not portable.",
        ha="center", fontsize=6.4, style="italic")
ax.text(7.3, 4.85, "Study design and measurement pipeline", ha="center",
        fontsize=8.6, fontweight="bold")

fig.tight_layout(pad=0.2)
fig.savefig(os.path.join(OUT, "fig0_pipeline.pdf"))
fig.savefig(os.path.join(OUT, "fig0_pipeline.png"), dpi=300)
print("wrote fig0_pipeline.png/pdf")
