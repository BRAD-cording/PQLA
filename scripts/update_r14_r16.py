"""更新台账：R1.4（训练协议）与 R1.6（第二工具链）→ FIXED。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\15-审稿人异议台账.md"
L = io.open(P, encoding="utf-8").read().splitlines()

r14 = ("| R1.4 | 训练协议简单（30ep、无 early stop/调参），精度低于文献 | major | "
       "与 MedMNIST 官方基准对比 | `FIXED`：18 个 (数据集×架构) 对比，"
       "**平均差 −0.75pp，绝对值平均 1.23pp**；仅 RetinaMNIST 低 5.0–6.5pp"
       "（该集训练图仅 1080 张，方差大）。结论为相对比较，不依赖 SOTA 精度 |")

r16 = ("| R1.6 | baseline 只有 FP32，无第二工具链 | major | 框架与运行时对照 | "
       "`FIXED`：PyTorch eager（r18 0.394ms ≈ TRT FP32 0.411ms；**ViT 2.324ms vs 0.220ms，"
       "融合收益 10.6×**）、ORT-CPU（r18 4.70ms / r50 11.85ms / vit 5.75ms）；"
       "ORT-CUDA provider 在本环境无法创建（缺 cuDNN 运行时），已作为环境限制记录 |")

n = 0
for i, l in enumerate(L):
    if l.startswith("| R1.4"):
        L[i] = r14
        n += 1
    elif l.startswith("| R1.6"):
        L[i] = r16
        n += 1

io.open(P, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("updated", n)
