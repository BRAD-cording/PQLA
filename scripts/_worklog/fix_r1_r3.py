"""修复 R1（标题）与 R3（重复句）——按行定位，避免换行差异。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
L = io.open(P, encoding="utf-8").read().splitlines()

# R1: 第 1 行标题
L[0] = ("# When Does Compression Pay Off? A Real-Time Serving Audit of Precision Ladders for Lightweight "
        "Medical Image Classifiers on a GPU and an Edge SoC")
print("R1 OK:", L[0][:80])

# R3: 找到包含 'mean difference to the published MedMNIST baselines' 的行，向后合并到段落末尾
idx = None
for i, l in enumerate(L):
    if "mean difference to the published MedMNIST baselines" in l:
        idx = i
        break
if idx is None:
    raise SystemExit("R3 anchor not found")

# 该段落到空行为止
end = idx
while end < len(L) and L[end].strip() != "":
    end += 1

new_block = [
    "No early stopping or hyper-parameter search was used: accuracies serve relative comparison only, and we claim no",
    "competitive accuracy. Against the published MedMNIST ResNet-18/50 baselines (28x28), our accuracies differ by",
    "-0.75 pp on average (absolute mean 1.23 pp, n = 18); the exception is RetinaMNIST (-5.0 to -6.5 pp), whose",
    "training split has only 1080 images.",
]
print("R3 replacing lines", idx + 1, "to", end)
L[idx:end] = new_block

io.open(P, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("done")
