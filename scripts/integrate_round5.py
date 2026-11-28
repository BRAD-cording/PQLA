"""整合：邮箱、timm 标准模型、双卡单元方差、种子聚类敏感性。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()


def sub(old, new, tag):
    global s
    if old in s:
        s = s.replace(old, new, 1)
        print(f"OK   {tag}")
    else:
        print(f"MISS {tag}")


# A) 邮箱
sub("Corresponding author email: [to be completed]",
    "Corresponding author email: zhang_yibo@ahsgs.uum.edu.my",
    "email")

# B) 标准模型（timm）——插在 Table 2b 之后的对比句
sub("**Is this specific to one runtime version?** No.",
    """**Is this specific to our own architecture?** No. We also exported three standard models from `timm` at their
native 224×224 resolution — DeiT-Ti (`deit_tiny_patch16_224`), ViT-Ti (`vit_tiny_patch16_224`) and Swin-Ti
(`swin_tiny_patch4_window7_224`) — none of which is our design. All three end up FP32-only (ratios 0.99, 0.99 and
1.00), while `resnet18` from the same library quantizes to 0.18 (Table 2c).

**Table 2c. Standard models from `timm` (224×224 input, randomly initialised; only engine size is measured).**

| Model | Ratio | INT8 applied |
| --- | ---: | --- |
| `deit_tiny_patch16_224` | 0.99 | no |
| `vit_tiny_patch16_224` | 0.99 | no |
| `swin_tiny_patch4_window7_224` | 1.00 | no |
| `resnet18` (control) | 0.18 | yes |

**Is this specific to one runtime version?** No.""",
    "§4.2 standard models")

# C) 双卡单元间方差 —— 放进 §4.4 可复现性
sub("Each of three configurations was exported, built, and measured three times independently.",
    """We also estimate **unit-to-unit** variation: the same two models were built and measured independently on each of
our two RTX 4090 D cards (distinct UUIDs), giving p50 differences of 1.40% (ViT FP32), 0.93% (ViT INT8), 0.71%
(ResNet-18 FP32) and 3.06% (ResNet-18 INT8). Across precision levels the two units therefore agree to within about
3%, which is the same order as the repeated-build variation.

Each of three configurations was exported, built, and measured three times independently.""",
    "§4.4 unit variance")

# D) §3.7 统计：种子聚类敏感性
sub("Seeds are repeated measurements, **not** independent samples for power calculations.",
    """Seeds are repeated measurements, **not** independent samples for power calculations. The intervals we report
describe the spread across runs (9 datasets × 3 seeds); treating datasets as the clustering unit instead and
computing intervals over the nine per-dataset means leaves every conclusion unchanged (all six architecture ×
precision cells keep the same sign, with shifted bounds of at most 0.03×; the ViT INT8 cluster-robust interval is
[0.82, 1.00] versus [0.84, 0.98]).""",
    "§3.7 seed clustering")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("written")
