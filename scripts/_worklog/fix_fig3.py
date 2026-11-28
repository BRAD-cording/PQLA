"""Fig 3 布局修正：去掉压柱的箭头注释，改用星号 + 脚注。"""
import io

P = r"D:\Harness\pqqp-overlap\code\make_figures.py"
s = io.open(P, encoding="utf-8").read()

# 1) 数值标签：ViT 的 INT8 加星号
old_label = """    for xi, m, h in zip(pos, means, errs):
        ax.text(xi, m + h + 0.10, f"{m:.2f}", ha="center", fontsize=6.2)"""
new_label = """    for xi, m, h in zip(pos, means, errs):
        txt = f"{m:.2f}"
        if prec == "int8" and abs(xi - (2 + 0.5 * w)) < 1e-6:
            txt += "*"
        ax.text(xi, m + h + 0.10, txt, ha="center", fontsize=6.2)"""
if old_label in s:
    s = s.replace(old_label, new_label)
    print("OK  star label")
else:
    print("MISS star label")

# 2) 删除箭头注释
old_ann = """ax.annotate("not quantized\\n(engine ratio 1.00)", xy=(2 + 0.5 * w, 0.60), xytext=(1.25, 2.35),
            fontsize=6.2, color=C_VIT,
            arrowprops=dict(arrowstyle="->", lw=0.7, color=C_VIT))
"""
if old_ann in s:
    s = s.replace(old_ann, "")
    print("OK  remove annotate")
else:
    print("MISS annotate")

# 3) 脚注两行
old_note = '''fig.text(0.5, 0.005, "Error bars: 95% CI over 27 runs per architecture (9 datasets × 3 seeds)",
         ha="center", fontsize=6.0)
fig.tight_layout(rect=(0, 0.03, 1, 1))'''
new_note = '''fig.text(0.5, 0.02, "Error bars: 95% CI over 27 runs per architecture (9 datasets x 3 seeds).",
         ha="center", fontsize=6.0)
fig.text(0.5, 0.005, "* engine-size ratio 1.00: INT8 was not applied to this model (see Fig. 1).",
         ha="center", fontsize=6.0, color=C_VIT)
fig.tight_layout(rect=(0, 0.05, 1, 1))'''
if old_note in s:
    s = s.replace(old_note, new_note)
    print("OK  footnote")
else:
    print("MISS footnote")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
