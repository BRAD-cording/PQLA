# Online Resource 1 — Supplementary tables

**When Does Compression Pay Off? A Real-Time TensorRT Audit of Implicit and Explicit INT8 Paths for Medical Image
Classifiers** — Journal of Real-Time Image Processing.

Cite as "Online Resource 1" in the main text.

**Table S1. ViT topology sweep (engine-size ratio INT8/FP32; weights need not be trained for a size audit).**

| Variant | Patch | Depth | Width | Pooling | Ratio | INT8 applied |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| base | 4 | 6 | 192 | mean | 0.996 | no |
| d4 | 4 | 4 | 192 | mean | 0.996 | no |
| d12 | 4 | 12 | 192 | mean | 1.002 | no |
| w128 | 4 | 6 | 128 | mean | 1.003 | no |
| w384 | 4 | 6 | 384 | mean | 1.003 | no |
| CLS | 4 | 6 | 192 | CLS | 1.002 | no |
| p7 | 7 | 6 | 192 | mean | 0.996 | no |
| p2 | 2 | 6 | 192 | mean | 0.995 | no |

**Table S2. Standard models from `timm` (224×224 input, randomly initialised; only engine size is measured).**

| Model | Ratio | INT8 applied |
| --- | ---: | --- |
| `deit_tiny_patch16_224` | 0.99 | no |
| `vit_tiny_patch16_224` | 0.99 | no |
| `swin_tiny_patch4_window7_224` | 1.00 | no |
| `resnet18` (control) | 0.18 | yes |

**Table S3. Latency distribution and deadline-miss rate on the RTX 4090 D (batch 1, 3000 inferences).** Miss rates are
the fraction of inferences above the 30 FPS and 60 FPS budgets; sustained throughput is measured over a 20 s
continuous loop.

| Configuration | p50 (ms) | p99 (ms) | p99.9 (ms) | max (ms) | CV (%) | miss 30 FPS | miss 60 FPS | sustained (inf/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 FP32 | 0.407 | 0.438 | 0.439 | 0.460 | 2.1 | 0.00% | 0.00% | 2482 |
| ResNet-18 FP16 | 0.135 | 0.146 | 0.147 | 0.178 | 4.0 | 0.00% | 0.00% | 7502 |
| ResNet-18 INT8 | 0.094 | 0.102 | 0.102 | 0.133 | 4.0 | 0.00% | 0.00% | 10806 |
| ViT FP32 | 0.204 | 0.221 | 0.222 | 0.252 | 2.8 | 0.00% | 0.00% | 4840 |
| ViT FP16 | 0.132 | 0.144 | 0.154 | 0.220 | 4.2 | 0.00% | 0.00% | 7699 |
| ViT INT8 (no-op) | 0.207 | 0.224 | 0.224 | 0.255 | 3.6 | 0.00% | 0.00% | 4880 |

| Architecture | Latency (dense → 2:4) | Speedup | Accuracy (dense → 2:4) |
| --- | ---: | ---: | ---: |
| ResNet-18 | 0.145–0.149 → 0.144 ms | **1.01–1.03×** | 0.909 → 0.186 (PathMNIST) |
| ResNet-50 | 0.282–0.289 → 0.277–0.314 ms | 0.92–1.02× | 0.901 → 0.197 (PathMNIST) |
| ViT | 0.201–0.256 → 0.141–0.296 ms | 0.68–1.81× | 0.839 → 0.521 (PathMNIST) |

: **Table S4.** 2:4 structured sparsity versus dense at the same resolution (no retraining).

| Dataset | Precision | n | Mean Δacc | 95% CI | p | q (BH) | Verdict |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| PathMNIST | FP16 | 9 | +0.0000 | [−0.0001, +0.0002] | 0.665 | 0.949 | n.s. |
| PathMNIST | INT8 | 6 | −0.0016 | [−0.0062, +0.0030] | 0.418 | 0.835 | n.s. |
| OCTMNIST | FP16 | 9 | +0.0000 | [−0.0004, +0.0004] | 1.000 | 1.000 | n.s. |
| OCTMNIST | INT8 | 6 | **−0.0030** | [−0.0081, +0.0021] | 0.188 | 0.835 | n.s. |
| BloodMNIST | FP16 | 9 | +0.0000 | [−0.0002, +0.0002] | 0.729 | 0.949 | n.s. |
| BloodMNIST | INT8 | 6 | +0.0007 | [−0.0005, +0.0019] | 0.181 | 0.835 | n.s. |
| *(6 further datasets)* | FP16 / INT8 | 9 / 6 | \|Δ\| ≤ 0.0021 | — | — | ≥ 0.403 | n.s. |

: **Table S5.** Accuracy change (engine − PyTorch), Benjamini–Hochberg corrected over 18 comparisons.

p: two-sided Welch t-test; q: Benjamini-Hochberg adjusted; n.s.: not significant at the 0.05 level after correction.
