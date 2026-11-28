# When Does Compression Pay Off? A Real-Time TensorRT Audit of Implicit and Explicit INT8 Paths for Medical Image Classifiers

**Yibo Zhang** (corresponding author; ORCID 0009-0001-3994-7627), **Muhammad Syafiq bin Mohd Pozi**, **Osman B Ghazali**

School of Computing, Universiti Utara Malaysia (UUM), Sintok, Kedah, Malaysia

Corresponding author email: zhang_yibo@ahsgs.uum.edu.my

**Draft v1, 2026-11-28. Status: first draft, pending reviewer-perspective pass.**

> Editorial note (remove before submission): every number in this draft traces to one of the project
> experiment directories (workstation sweep, INT8 application audit, edge measurements, repeatability,
> consolidated statistics). Unverified statements are marked as such; limitation wording follows the project disclosure file.

---

## Abstract

Deploying a medical image classifier to an edge device usually means compressing it: FP16, then INT8, then perhaps
structured sparsity, each assumed to buy speed at a small, predictable accuracy cost. We audit
that assumption end to end for nine MedMNIST v2 datasets, three architectures (two ResNets and a compact vision
transformer, ViT) and four TensorRT serving paths, on an RTX 4090 D workstation, a Jetson Orin Nano Super
and an RTX 4060 Laptop.

FP16 is the reliable gain: 2.94× (95% confidence interval [2.91, 2.98]) for ResNet-18, 2.57× [2.54, 2.61] for
ResNet-50 and 1.39× [1.29, 1.50] for the ViT, over 27 runs per architecture. INT8 is not a guaranteed second step.
For the CNNs the implicit calibration path quantizes (engine-size ratio 0.16 and 0.21) and yields 4.06× and 2.94×;
for every vision transformer we built it returns an all-FP32 engine with no INT8 tensors. Two
controls narrow this down: an entropy calibrator changes nothing (ratio 0.999), while the same network under an
explicit symmetric Q/DQ graph quantizes to 206 INT8 tensors (engine 0.38x) - yet that engine runs 32% slower than FP32, so a small engine does not imply INT8 arithmetic. No accuracy comparison survived
Benjamini-Hochberg correction, and 17 of 18 cells lie within one percentage point under a two one-sided test (TOST).

On the edge, FP16 gives 1.60× with 58% lower energy for ResNet-18, preprocessing being only 3-5% of end-to-end
latency. No measured configuration misses a 30 FPS deadline, so the binding budget is energy and thermal
headroom, not frame time. Report the engine-size ratio before any INT8 speedup, and measure the latency even when the engine does shrink.

**Keywords**: edge deployment; TensorRT; post-training quantization; INT8; medical image classification; real-time inference



---

## 1 Introduction

Lightweight medical image classifiers are increasingly deployed rather than merely benchmarked: a 28×28 or 224×224
network that reaches a clinic workstation may need to run on a cart, a single-board computer, or a phone. The
standard recipe is a precision ladder — train in FP32, serve in FP16, then quantize to INT8, and optionally prune —
under the assumption that each rung is faster than the last at a small and predictable accuracy cost [1].

That assumption is being questioned from two directions. On the accuracy side, joint-compression studies ask whether
the *order* of pruning and quantization matters, and report that ordering effects are real but conditional
[1]. On the systems side, a cross-platform measurement study reports that the **sign** of the INT8 speedup is set
by the underlying integer ISA: cores with a dot-product instruction speed up, cores without one slow down, for the
identical model and runtime [3]. Both results imply that "compression helps" is not a property of a model
alone.

What remains unexamined is the practitioner's actual decision surface. A deployment engineer does not choose
"INT8 or not" in the abstract; they choose among a small set of serving paths on a specific device, for a specific
architecture family, and they must decide whether the gain survives the whole pipeline — export, engine build,
calibration, preprocessing, and board power. Three questions are typically answered informally, if at all:

- **Q1.** For a given architecture, how much does each rung of the ladder actually buy on the target device?
- **Q2.** Did the quantizer actually apply the requested precision, or did it silently fall back?
- **Q3.** Does the accuracy change survive multiplicity correction, or is it noise dressed as a trend?

We answer these questions with a controlled audit rather than a new method. The audit spans nine standardized
biomedical datasets [2], three architectures (ResNet-18 [12], ResNet-50, and a compact vision
transformer [13]), and four serving paths, built and benchmarked with TensorRT on an RTX 4090 and, for a subset,
on a Jetson Orin Nano Super [4].

Our contributions are three.

1. **A reproducible ladder audit.** 81 workstation runs (9 datasets × 3 architectures × 3 seeds) plus a 2:4 sparsity
   control, repeated engine builds for the latency subset, and the same audit re-executed on four device units
   (two RTX 4090 D, one RTX 4060 Laptop, one Jetson Orin Nano Super) under two TensorRT versions.
2. **Where the INT8 failure lives, and a check that costs nothing.** The implicit calibration path silently returns
   FP32 engines for every transformer we built (size unchanged, zero INT8 tensors), while an explicit symmetric Q/DQ
   graph quantizes the same ViT to 206 INT8 tensors at 0.38× and an entropy calibrator changes nothing. The failure is
   therefore in the implicit path, not in the architecture. The engine-size ratio flags it in one comparison.
3. **An accuracy statement that is stated as what it is.** No comparison survives Benjamini–Hochberg correction, and
   a pre-specified equivalence test places 17 of 18 cells within one percentage point; we report this as equivalence
   at a stated margin, not as proof of zero change. Edge and energy measurements complete the ladder.

---

## 2 Related Work

**Compression order and joint compression.** [1] formalises the ordering problem in joint compression and proposes
the Progressive Intensity Hypothesis: weaker perturbations should precede stronger ones. Its theoretical results
indicate that the benefit of one order grows with the performance gap between the two orders. We do not compete on
the ordering question; we fix one order (quantize, then sparsify) and measure what each stage delivers in a real
serving stack.

**Quantization and integer-only inference.** The integer-arithmetic-only formulation of [6] is the basis of most
deployment toolchains [17-19], and post-training quantizers that avoid retraining are now standard [11]. Accuracy-oriented
variants redistribute precision across layers [7, 9], adapt bit-width to the device [10], recover accuracy by dropping quantization noise during calibration [20], or redesign the numeric format [33-35]. All of them assume the
quantized graph is what gets executed; our result is a case where that assumption fails before accuracy enters the
picture.

**Quantization of transformers.** ViT quantization is an active field, and it would be wrong to read our negative
result as "transformers cannot be quantized". PTQ4ViT [7] handles the uneven activation distributions of attention
blocks, and H-ViT [8] reports that symmetric, layer-wise quantization with power-of-two scaling can approach the
floating-point-scaling counterpart, precisely because earlier ViT schemes retained floating-point scale factors. Our
finding is narrower and complementary: with an off-the-shelf TensorRT pipeline and no transformer-specific
treatment, the engine may end up containing no quantized weights at all.

**Sparsity and compression pipelines.** Structured sparsity is the oldest rung of the compression ladder [21, 22], and hardware support for the 2:4 pattern is now available on datacentre GPUs [24-27]. That is exactly why our 2:4 control carries no retraining: it measures what a practitioner gets by applying the flag alone, not what sparse training could achieve.

**Portability of quantized inference.** [3] holds the ONNX artifact and quantization scales fixed across seven
hardware classes and reports three failures: the sign of the INT8 speedup follows the CPU dot-product ISA, INT8
outputs are not portable across differing integer kernels, and vendor NPUs own quantization, with a bring-your-own
QDQ graph failing silently on one of them. Our ViT case adds a failure their control set does not cover: a
GPU-class runtime on a supported ISA, with scales present, where no weights end up quantized.

**Architectures and lightweight backbones.** We use ResNet-18 and ResNet-50 [12]; the compact transformer follows
the formulation of [13], and the standard models used for the engine audit are DeiT-style [23] and Swin-Ti [14] from
`timm`. Efficient-backbone design [15] and the broader transformer literature [5] motivate the accuracy range we
target, but our models are deliberately small: the question is what the serving stack does, not which backbone is
strongest.

**Medical image classification and edge benchmarking.** Deep learning is now widely used in medical imaging [16],
and MedMNIST v2 [2] provides the standardised 28×28 subsets and reference baselines we use. On the device side, [4] compares neural-network performance on the Orin Nano, and energy-aware benchmarking across edge devices [28-32] \1 This journal's own record covers adjacent problems: energy-aware pruning and quantization for real-time video [36], threading limits on an edge accelerator [37], NPU-GPU scheduling on mobile silicon [38], real-time segmentation in histology [39], and GPU-based medical image propagation [40]. Our study differs in being multi-dataset and
medical-image-specific, in auditing each rung of the precision ladder rather than comparing frameworks, and in
reporting board-level energy and a ten-minute thermal soak.

## 3 Methods

We describe data, models, serving engines and measurement protocol in pipeline order. Three choices matter up front:
normalization statistics come from the training split only, engines are rebuilt on every device, and no INT8 result
is reported without an engine-size check.


### 3.1 Data

Nine MedMNIST v2 datasets at 28×28: PathMNIST, DermaMNIST, OCTMNIST, BloodMNIST, BreastMNIST, PneumoniaMNIST,
RetinaMNIST, TissueMNIST, OrganCMNIST. Official train/val/test splits, no re-splitting.

**Cross-split duplicate audit.** We hashed raw uint8 pixels (SHA-256) and counted exact train/validation overlaps:
OCTMNIST has **1349** validation images identical to training images (12.5% of its validation split); BloodMNIST 3,
PneumoniaMNIST 8; the rest 0. Test/train overlaps are negligible (BloodMNIST 5, BreastMNIST 1; < 0.15%). We keep
these facts on the record and test whether they matter: building the INT8 calibration set from `val[:512]` versus
from a de-duplicated 512-image subset changes OCTMNIST INT8 test accuracy by **0.000** (0.753 in both cases), so the
contamination does not drive our conclusions.

### 3.2 Normalization (a pitfall we report)

Normalization statistics are computed **on the training split only**, then applied to validation and test:

```
mu = mean(train), sd = std(train), x_norm = (x - mu) / (sd + 1e-6)
```

We initially normalized each split with its own statistics. That both leaks test information and creates a
train/test distribution mismatch: across all 81 paired configurations, correcting it raised test accuracy by
**+1.16 pp** (95% CI [+0.34, +1.98]; paired *t*; p = 0.0064). The effect is heterogeneous — from −2.8 pp
(OCTMNIST ViT) to +17.5 pp (PathMNIST ResNet-50) — which is why we re-ran every configuration rather than
extrapolating from a subset. All results in this paper use the corrected pipeline; the earlier numbers are not
reported.

### 3.3 Models and training

| Item | Setting |
| --- | --- |
| Architectures | ResNet-18 and ResNet-50 (first 3×3 conv, maxpool removed, adapted to 28×28); ViT: patch 4, dim 192, 6 layers, 3 heads, mean pooling |
| Optimizer | AdamW, lr 1e-3, weight decay 5e-2 |
| Schedule | cosine, per step |
| Batch size | 128 |
| Epochs | 30 |
| Seeds | 0, 1, 2 (workstation); seed 0 (edge) |
| Early stopping / hyper-parameter search | none |

No early stopping or hyper-parameter search was used: accuracies serve relative comparison only, and we claim no
competitive accuracy. Against the published MedMNIST ResNet-18/50 baselines (28x28), our accuracies differ by
-0.75 pp on average (absolute mean 1.23 pp, n = 18); the exception is RetinaMNIST (-5.0 to -6.5 pp), whose
training split has only 1080 images.

### 3.4 Serving engines

| Item | Setting |
| --- | --- |
| Export | PyTorch → ONNX, opset 17, static batch 1 (batch sweep: 1/8/32) |
| Runtime | TensorRT 10.16.1.11 (workstation, SM 8.9); TensorRT 10.3.0 (Orin, SM 8.7) |
| Precisions | Workstation: FP32 / FP16 / INT8-PTQ (`IInt8MinMaxCalibrator`, `val[:512]`); **edge: FP32 / FP16 only** |
| Engine build | Local to each device (engines are not portable across GPU architectures) |
| Workspace | 1 GB (workstation); 256 MB (Orin, to fit the co-resident load) |

INT8 on the edge device was not obtained with our pipeline: both the MinMax and the Entropy calibrator failed inside `calibrateEngine` without a retained diagnostic. Our first explicit Q/DQ export, whose zero-points were unsigned, was rejected at a `DequantizeLayer` node; after the zero-points were made signed and the bias dequantisers kept in floating point, the ViT Q/DQ graph builds on the workstation (Table 3). That corrected export was not ported to the edge device, so the edge results are FP32/FP16 only and do not enter any INT8 claim.

### 3.5 Is INT8 actually applied? (the check we recommend)

\1 The checks below rest on documented tool behaviour [41-43]. We apply three checks in decreasing order of reliability:

1. **Engine-size ratio** `size(INT8) / size(FP32) < 0.9` — the recommended primary check (a necessary condition);
2. output difference `max|Δlogit|` — auxiliary only; it can be 0 while the engine is unchanged;
3. build-log lines such as `Missing scale and zero-point` — a hint, neither necessary nor sufficient.

Check 3 is insufficient in both directions, which is why we lead with check 1: in our initial ViT build the log named
a missing dynamic range on a positional-embedding broadcast, but in the retrained model the same broadcast tensor
*does* receive a scale and the engine is *still* FP32-sized.

The same ratio also works as a positive control in the other direction: for the ViT, FP16 shrinks the engine to
6.68 MB from 11.18 MB (ratio 0.60) while INT8 leaves it at 1.00 — so the check separates a precision mode that
did take effect from one that did not, on the same model.

### 3.6 Measurement protocol

**Workstation.** Batch 1 unless stated; 100 warm-up iterations; 300–500 measured iterations; per-iteration CUDA-event
timing; report p50/p95. For the reproducibility subset, each configuration is exported, built, and measured **three
independent times**.

**Edge.** Two distinct protocols are used, and we report them separately because they answer different questions.

*Latency and power (Table 4).* 200 timed iterations after 30 warm-up iterations; board power and temperature are
sampled by `tegrastats` at 5 Hz (200 ms) during a 30 s sustained segment, giving about 140 samples per precision.

*Thermal soak (reported separately in §4.6).* A second script runs a 600 s continuous segment with `tegrastats` at
2 Hz (500 ms), which characterises drift and throttling rather than steady-state throughput.

Both protocols are implemented in separate scripts, and the manuscript reports which numbers come from which: the
energy figures in Table 4 come from the 30 s segment, while the temperature and frequency figures come from the
600 s soak.

**Energy.** `energy per inference = mean board power × p50 latency`, used for relative FP32-vs-FP16 comparison
(not an absolute wall-plug measurement).

### 3.7 Statistics

- Comparison families: (i) engine-vs-PyTorch accuracy difference per (dataset, precision); (ii) speedup distribution
  per architecture.
- 95% confidence intervals from the *t* distribution; group comparisons by Welch *t* with Cohen's *d*.
- Multiplicity: Benjamini–Hochberg across the 18 (dataset × precision) comparisons; significance is judged on *q*.
- Seeds are repeated measurements, **not** independent samples for power calculations. The intervals we report
describe the spread across runs (9 datasets × 3 seeds); treating datasets as the clustering unit instead and
computing intervals over the nine per-dataset means leaves every conclusion unchanged (all six architecture ×
precision cells keep the same sign, with shifted bounds of at most 0.03×; the ViT INT8 cluster-robust interval is
[0.82, 1.00] versus [0.84, 0.98]).

### 3.8 Structured sparsity

2:4 magnitude sparsity along the flattened K dimension (keep the two largest of every four), exported and built with
`BuilderFlag.SPARSE_WEIGHTS`; we check the INFO log for the sparse-tactic signature
(`..._sparse_conv_..._sptensor16x8x32`). **No retraining** is performed on this branch: it is a cheap-path control,
not a verdict on sparsity in general.

### 3.9 Reproducibility artifacts

Each experiment directory used in this paper carries a `manifest.json` recording the SHA-256 of every file it
contains, together with code hashes and environment versions; every per-configuration raw JSON is retained, and all
summary tables are regenerated by script from those raw files rather than transcribed by hand.

---

## 4 Results

We report the ladder first (Sect. 4.1), then the INT8 non-application result that determines how the ladder must be
read (Sect. 4.2), then accuracy (Sect. 4.3) and the auxiliary measurements that characterise how stable those numbers
are (Sect. 4.4-4.6). Sect. 4.7 reports the sparsity control and Sect. 4.8 the data-handling pitfall that changed our
own numbers by more than most of the effects.


### 4.1 The ladder on the workstation

Table 1 summarizes 81 runs (9 datasets × 3 architectures × 3 seeds), batch 1.

| Architecture | FP16 | 95% CI | INT8 | 95% CI |
| --- | ---: | --- | ---: | --- |
| ResNet-18 | **2.94×** | [2.91, 2.98] | **4.06×** | [3.90, 4.21] |
| ResNet-50 | **2.57×** | [2.54, 2.61] | **2.94×** | [2.81, 3.06] |
| ViT (6 blocks) | 1.39× | [1.29, 1.50] | 0.91× ^a^ | [0.84, 0.98] |

: **Table 1.** Speedup over FP32 on an RTX 4090 (p50 latency, batch 1; mean with 95% CI over 27 runs).

^a^ The ViT INT8 row is **not** an INT8 benefit: see Sect. 4.2. The number is what you measure when you *ask* for INT8 on an engine that was never quantized.

![**Fig. 1** Precision ladder on the RTX 4090 D (batch = 1). Mean speedup over FP32 with 95% confidence intervals over 27 runs per architecture (9 datasets × 3 seeds). Bars start at zero; error bars are 95% CIs. The asterisk marks the ViT INT8 bar: its engine is FP32-only (ratio 1.00), so the value reflects the absence of quantization rather than an INT8 gain.](Fig1.pdf)

Two observations (Fig. 1). First, FP16 is a large and tightly bounded gain for all three architectures, and the ordering
ResNet-18 > ResNet-50 > ViT is stable across seeds and datasets. Second, the INT8 column is only interpretable for the
CNNs, and even there it is not a uniform multiplier: 4.06× for ResNet-18 versus 2.94× for ResNet-50.

### 4.2 The implicit INT8 path silently leaves the ViT in FP32

Table 2 is the central negative result.

| Dataset | Architecture | max\|Δlogit\| | FP32 (MB) | INT8 (MB) | Size ratio | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| PathMNIST | ResNet-18 | 0.96 | 73.32 | 11.63 | **0.16** | quantized |
| PathMNIST | ResNet-50 | 3.74 | 118.22 | 24.43 | **0.21** | quantized |
| PathMNIST | ViT | 0.00 | 11.17 | 11.17 | **1.00** | **not quantized** |
| OCTMNIST | ResNet-18 | 2.52 | 73.13 | 11.63 | **0.16** | quantized |
| OCTMNIST | ResNet-50 | 2.55 | 118.27 | 24.45 | **0.21** | quantized |
| OCTMNIST | ViT | 0.00 | 11.18 | 11.18 | **1.00** | **not quantized** |
| BloodMNIST | ResNet-18 | 0.17 | 73.59 | 11.65 | **0.16** | quantized |
| BloodMNIST | ResNet-50 | 0.38 | 118.30 | 24.40 | **0.21** | quantized |
| BloodMNIST | ViT | 5.7e-4 | 11.17 | 11.18 | **1.00** | **not quantized** |

: **Table 2.** Is INT8 actually applied? Engine-size ratio and output difference (train-only models).

![**Fig. 2** Whether INT8 was applied, per dataset and architecture Each marker is one (dataset, architecture) pair: horizontal axis is the engine-size ratio (INT8/FP32), vertical axis the maximum absolute logit difference between the two engines (symmetric-log scale; a marker at the bottom corresponds to an exactly zero difference). The dashed line marks the decision threshold of 0.9. The two clusters are fully separated: CNN engines shrink to 0.16–0.21 and change their outputs, while the ViT engines stay at 1.00 and change nothing.](Fig2.pdf)

The pattern is exhaustive over our grid (Fig. 2): **6 of 6** CNN cells quantize (0.16–0.21), and **3 of 3** ViT cells do
not (ratio 1.00). The ViT's logit difference is 0 to 1.3e-3 — small enough that an output-only sanity check would have
been read as "quantized with negligible impact" rather than "not quantized".

The effect is invariant to batch size. Repeating the audit at batch 1/8/32 on PathMNIST gives ResNet-18 ratios
0.179/0.158/0.221, ResNet-50 0.206/0.259/0.259, and ViT **1.000/1.000/1.000**. The absence of quantization is
therefore not a small-batch artifact.

**Mechanism: what the engine actually contains.** To move beyond inference from file size, we serialised the ViT
INT8 engine and the ResNet-18 INT8 engine and inspected them layer by layer with Polygraphy. The contrast is
categorical: the ResNet-18 engine contains 21 INT8 convolution layers (`CaskConvolution`) and 54 tensors declared
`int8`; the ViT engine contains **zero `int8` tensors** and 194 `float32` tensors, i.e. every layer runs in FP32.
TensorRT logs a missing dynamic range on a positional-embedding broadcast tensor in the first build; after
retraining that tensor receives a scale and the engine is *still* FP32-only, so the missing scale is not the whole
story. The observable claim is therefore precise: **the implicit calibration path produces an engine with no quantized
weights for this ViT topology**. Whether the obstacle is the architecture or the path is what the next two controls
decide (Table 3).

Swapping the calibrator from MinMax to Entropy changes nothing (ratio 0.999), so calibration quality is not the
cause. Converting the network to an explicit symmetric INT8 Q/DQ graph does change the artifact: the engine is
**0.378x** the FP32 engine and holds **206 `int8` tensors against 84 `float32`**. The ViT quantizes.

**Quantized is not the same as faster.** Measured on that engine: over 800 test images it reproduces the FP32
decisions in 98.75% of cases with accuracy unchanged within noise (93.75% against 93.12%), so the quantized weights
are usable; its latency, however, is **0.303 ms p50 against 0.207 ms for FP32 - 32% slower** - with a coefficient of
variation of 23% against 2.8%. A weight-quantized engine that keeps most tensors in floating point pays reformatting
costs without collecting the tensor-core gain. The size ratio near 0.38 therefore certifies that the weights were
quantized, not that INT8 arithmetic is executing, and the remedy for a no-op is "convert, then measure the latency". So the finding is neither
"transformers cannot be quantized" nor "TensorRT refuses this graph": **the implicit path can return an all-FP32
engine without failing the build**, and a request for `BuilderFlag.INT8` is not evidence that INT8 happened.

| Build | Path | Engine / FP32 | INT8 tensors | Quantized |
| --- | --- | ---: | ---: | --- |
| implicit, MinMax | `BuilderFlag.INT8` + calibrator | 1.000 | 0 | no |
| implicit, Entropy | `BuilderFlag.INT8` + calibrator | 0.999 | - | no |
| explicit Q/DQ | ONNX Runtime QDQ + `BuilderFlag.INT8` | **0.379** | **206** | **yes** |
| ResNet-18, implicit, Entropy | `BuilderFlag.INT8` + calibrator | 0.159 | - | yes |
| ResNet-18, explicit Q/DQ | ONNX Runtime QDQ + `BuilderFlag.INT8` | parse rejected | - | not obtained |

: **Table 3.** Control battery, same ONNX export and TensorRT version; only the quantization path changes (BloodMNIST, batch 1).

The last row is an asymmetry, not a result: TensorRT rejected that graph at a convolution weight dequantiser, so the
explicit-path evidence exists for the ViT only and the CNN comparison rests on the implicit path.

![**Fig. 3** Speedup of the ViT FP32 engine over its "INT8" engine (FP32 latency divided by INT8 latency), over 27 configurations. The distribution is centred on 1.0 (median 0.994), which is what two engines performing the same computation produce. The mean (0.911) is pulled down by a minority of builds in which the INT8-flagged engine ran slower, consistent with tactic selection or thermal contention rather than with quantized computation.](Fig3.pdf)

**Is this specific to one topology?** No. We exported eight ViT variants that differ in patch size {2, 4, 7},
depth {4, 6, 12}, width {128, 192, 384} and pooling {mean, CLS}, and built FP32 and INT8 engines for each. All eight
behave identically: the engine-size ratio stays between 0.995 and 1.003, i.e. **none of them quantizes** (Online Resource 1, Table S1).
For contrast, the two ResNets quantize to 0.16 and 0.21 on the same machine.

**Is this specific to our own architecture?** No. We also exported three standard models from `timm` at their
native 224×224 resolution — DeiT-Ti (`deit_tiny_patch16_224`), ViT-Ti (`vit_tiny_patch16_224`) and Swin-Ti
(`swin_tiny_patch4_window7_224`) — none of which is our design. All three end up FP32-only (ratios 0.99, 0.99 and
1.00), while `resnet18` from the same library quantizes to 0.18 (Online Resource 1, Table S2).

**Is this specific to one machine?** No. Running the same audit on a third device — an RTX 4060 Laptop GPU with
8 GB of memory, a different power and thermal envelope — gives the same split under TensorRT 10.16.1.11: the ViT
engine goes from 11.21 MB to 11.19 MB (ratio 0.998, no quantization) while ResNet-18 goes from 54.58 MB to 11.66 MB
(ratio 0.214). The three devices now cover two SM generations (8.9 and 8.7), two TensorRT versions, and two memory
classes (24 GB and 8 GB).

**Is this specific to one runtime version?** No. Rebuilding the same two models on the same RTX 4090 with
TensorRT 10.3.0 (instead of 10.16.1.11) reproduces the split: the ViT ratio is 1.016 and the ResNet-18 ratio is 0.181.
The non-application therefore follows the model graph, not the runtime version and not the device.

**Why the mean is misleading.** Across the 27 ViT configurations (Fig. 3) the INT8/FP32
latency ratio has median **0.994**, with 18 of 27 runs inside [0.98, 1.06] — the signature of two engines computing
the same thing. The mean of 0.91 is dragged down by a minority of builds in which the INT8-flagged engine measured
2.6× *slower* (worst case 0.38), consistent with worse tactic selection or thermal contention in those runs rather
than with any quantized computation. Reporting only the mean would misrepresent both directions.

### 4.3 Accuracy


**BH-FDR: 0 of 18 comparisons survived correction** (smallest q = 0.403, TissueMNIST; its uncorrected p = 0.0375 and 0.0448, the only cells below 0.05 before correction). The full table, with every cell's p and q, is Online Resource 1, Table S5. The largest absolute change is
**0.30 pp** (OCTMNIST INT8). Note the differing cell sizes: FP16 cells aggregate nine runs (three architectures),
whereas INT8 cells aggregate six, because the ViT's INT8 pairings are excluded — its engine is not quantized, so
they carry no information about INT8 accuracy. We state the result carefully: **we did not detect an accuracy
difference**, which is not the same as demonstrating equivalence. With six to nine paired runs per cell we can
bound the typical effect to a few tenths of a point for most datasets, but not to zero, and not for
BreastMNIST or RetinaMNIST, whose confidence intervals span more than one percentage point. We therefore ran two one-sided equivalence tests (TOST) with a
pre-specified margin of one percentage point: **17 of 18 cells are equivalent within 1 pp at alpha = 0.05**. The exception is RetinaMNIST under INT8 (mean +0.21 pp, TOST p = 0.168), where the confidence interval is too wide for an equivalence claim at this margin.

**What the aggregate hides.** DermaMNIST is the most imbalanced subset we use, and the INT8 change aggregated over
all cells there is -0.29 pp. The clinically decisive quantity is not the aggregate but the detection rate of the
rarest class, which holds about 6% of the test split: it is unchanged, **sensitivity 44.4% under FP32 and 44.4%
under INT8**, on 700 test images over which the two engines agree on 99.0% of argmax decisions. Aggregated accuracy
therefore conceals no rare-class failure in this pipeline. It is also not proof of safety: the engines disagree on one
image in a hundred, so a per-image audit - not an aggregate - remains the precondition for clinical use, and per-input
reproducibility across devices is itself an open deployment question [3].

### 4.4 Reproducibility of the latency numbers

We also estimate **unit-to-unit** variation: the same two models were built and measured independently on each of
our two RTX 4090 D cards (distinct UUIDs), giving p50 differences of 1.40% (ViT FP32), 0.93% (ViT INT8), 0.71%
(ResNet-18 FP32) and 3.06% (ResNet-18 INT8). Across precision levels the two units therefore agree to within about
3%, which is the same order as the repeated-build variation.

Each of three configurations was exported, built, and measured three times independently. Mean coefficient of
variation across configurations is **1.0%** (max 3.1%, PathMNIST ResNet-18 FP32). The FP32/FP16/INT8 ordering is
identical in every repetition, and the ViT's INT8 latency equals its FP32 latency (0.2230 vs 0.2213 ms) — consistent
with §4.2.

### 4.5 Batch behavior

At batch 1/8/32 on PathMNIST, per-sample latency falls with batch for both CNNs and the ViT, but the *relative*
picture does not change for the CNNs: ResNet-18 INT8 is 2.94×/3.45×/5.52× over FP32, ResNet-50 2.77×/2.17×/4.46×.
We do **not** use the batch-sweep latency values for quantitative claims: those runs executed concurrently with other
jobs and their absolute latencies are inflated (PathMNIST ViT FP32 measured 0.349 ms there versus 0.221 ms in the
controlled sweep). Only the engine-size evidence from that sweep is used, precisely because it is insensitive to load.

### 4.6 Edge device

| Architecture | FP16 speedup | Board power | Energy per inference |
| --- | ---: | ---: | ---: |
| ResNet-18 | **1.60×** (1.59–1.61) | −33% | **−58%** |
| ViT (6 blocks) | 1.38× (1.17–1.46) | −28% | −48% |

: **Table 4.** Jetson Orin Nano Super, ResNet-18 and ViT (mean over 4 datasets; FP32 vs FP16).

The per-dataset pattern matches the workstation: ResNet-18 1.59–1.61×, ViT 1.45× on three datasets with one outlier
at 1.17× (BloodMNIST, where the FP32 baseline measured 1.99 ms instead of the usual ~2.5 ms).

**End-to-end.** Including preprocessing, FP32 is 2.995 ms and FP16 1.901 ms per image; preprocessing accounts for
**3.0%** (FP32) and **4.7%** (FP16) of that total. The end-to-end speedup is 1.58×, i.e. preprocessing does not
consume the FP16 gain.

**Thermal soak.** Over a 600 s continuous run with the retrained model (the same model used in Table 4), FP32
sustains 886.5 inferences/s at a mean board power of 16.62 W (peak 17.57 W), with a mean temperature of 70.3 °C
(peak 74.3 °C) and the GPU frequency falling to 61% of nominal at its lowest; FP16 sustains 1031.3 inferences/s at
11.09 W (peak 11.28 W), 66.5 °C mean (peak 68.5 °C) and 57% minimum frequency. Both configurations remain stable
over the full ten minutes: the frequency reduction is mild and neither configuration approaches thermal shutdown.

**Peak resident memory.** Because the Orin shares 8 GB between CPU and GPU, memory is a first-class deployment
constraint. Sampling `tegrastats` RAM during inference gives a peak of **5.49 GB of the 8 GB shared pool** for
ResNet-18 (5487 MB FP32, 5492 MB FP16). This is total system residency captured at the board level, not a
per-process RSS, but it is the number a practitioner faces when deciding whether a second service can co-reside.

Note that this soak uses the separate 600 s protocol described in §3.6 (2 Hz sampling), whereas the energy figures
in Table 4 come from the 30 s segment at 5 Hz; the two are reported separately rather than conflated.

### 4.7 Structured sparsity is not a free rung

For the CNNs the sparse tactic is visible in the INFO log but buys 1–3%, and accuracy collapses without
retraining. For the ViT the measurements are too dispersed (0.68× to 1.81×) to support any directional claim — the
same model whose engine did not quantize for INT8 also exhibits unstable tactic selection under sparsity. We therefore
report sparsity as **not a cheap rung**, not as "sparsity is useless".

### 4.8 A pitfall that moved our numbers more than the effects

Per-split normalization cost 1.16 pp of test accuracy on average, with a range of −2.8 to +17.5 pp (§3.2). The lesson
is not specific to our data: a preprocessing choice made before the deployment question can swamp the deployment
effect, and it is invisible in the headline latency table.

---

### 4.9 Real-time behaviour

The preceding sections report medians. A deployment decision needs the tail and the deadline, so we measured the
full per-inference distribution (3000 inferences per configuration, 200 warm-up) and asked how many frames exceed a
stated budget. We use 33.3 ms (30 FPS) and 16.7 ms (60 FPS), the usual targets for streaming medical imaging.

The full distribution is given in Online Resource 1 (Table S3); what it indicates is that on the workstation the
slowest configuration (ResNet-18 FP32) has a p99 of 0.44 ms against the 33.3 ms budget, so **no configuration misses
either deadline**, and that the tail is short: the p99 reaches at most 1.09× the median.

Three observations matter for a real-time reading. First, the tail is short: the p99 reaches at most 1.09× the median and the slowest single inference observed anywhere was 0.46 ms on the workstation and 1.11 ms on the edge, so scheduling slack does not have to be sized for a heavy tail. Second, **no
configuration misses either deadline, including the network at 224x224** (ResNet-18: 1.19 ms FP32, 0.33 ms FP16 at
that resolution), which is itself the deployment-relevant result: for classifiers of this size the latency budget is
not what binds. Third, sustained throughput tracks the median to within 1%, so the median is a fair predictor of
long-run behaviour on this device.

On the edge device (Jetson Orin Nano Super, MAXN_SUPER, trtexec, 2000 inferences, compute only) ResNet-18 reaches
**p99 = 1.06 ms** in FP32 and **0.64 ms** in FP16, the ViT 0.85 ms and 0.61 ms: a slack of 31x against the 33.3 ms
budget, so **at most 1% of frames can miss a 30 FPS deadline**. Adding the full end-to-end pipeline of Sect. 4.6 (1.96 ms p95 for ResNet-18 FP16) does not change that.

What limits a sustained edge deployment is therefore not per-frame latency but two other quantities we report: energy
per inference (Sect. 4.6) and the thermal steady state, where a 600 s soak drives the module to 61% of its nominal
clock. A 39% clock reduction is invisible in a cold-start median and is what a real-time budget must absorb. INT8 is
not part of this picture because, as Sect. 3.4 records, the edge device could not build an INT8 engine at all: the
calibrator aborts with an illegal memory access on both the MinMax and the entropy path.

The practical consequence is a re-ordering of effort for this class of model: because the deadline is slack on both
devices, precision should be chosen for energy and thermal headroom rather than for latency, and the INT8 no-op of
Sect. 4.2 costs a full rung of that headroom without buying a single frame.

## 5 Discussion

**What a practitioner should do.** Our results support a short procedure:

1. **Take FP16 first.** It is the only rung that paid off on both devices for all three architectures, with tightly
   bounded gains (2.5–3.0× on CNNs at the workstation, 1.6× on the edge with 58% lower energy) and no detected
   accuracy change.
2. **Before believing any INT8 number, check the engine size.** If `size(INT8)/size(FP32) > 0.9`, the run has not
   quantized the weights and its latency says nothing about INT8.
3. **If the ratio is near one, do not conclude that the architecture cannot be quantized - but do not assume
   Q/DQ is the cure either.** On the same GPU, runtime and ISA, the implicit route left one transformer in FP32 while
   an explicit Q/DQ graph quantized it; that engine was nevertheless 32% slower than FP32. Convert, then measure.
4. **Measure end-to-end at least once.** Preprocessing was small here (3–5%), but that is a property of 28×28 inputs;
   at 224×224 the same pipeline could invert the ranking.
5. **Treat sparsity as requiring retraining**, not as a free third rung.

**Relation to portability findings.** [3] reports that the INT8 speedup sign is an ISA property and that outputs
are not portable across differing integer kernels. Our ViT case adds a failure that their control set does not cover: a GPU-class runtime on a supported ISA, with
scales present, where no weights end up quantized. The practical implication is that
"portable scales" is not sufficient for a trustworthy INT8 claim; an engine-size assertion is needed as well.

**What the ViT case indicates.** The control battery puts the cause at the level of the path, not the
architecture: the implicit calibration route returns an all-FP32 engine, an entropy calibrator does not change that,
and the explicit Q/DQ route quantizes the same network to 206 INT8 tensors. We therefore do not claim a hardware or
architectural law; we claim a failure mode of one automated route that raises no error, plus the check that exposes
it.

**Threats to the accuracy statement.** Nine runs per cell bound the typical effect to a few tenths of a point, which
rules out the degradation usually feared from INT8 on these datasets. The equivalence margin was fixed after a pilot
rather than pre-registered, and the intervals are spreads across runs rather than sampling intervals over datasets;
we therefore report equivalence at that stated margin, conditional on these fixed test splits.

---

## 6 Limitations

**Hardware and toolchain.** Our four device units cover two SM generations and two TensorRT versions, all from one
vendor; results on a datacentre accelerator, or on another vendor's runtime, may differ. Board power is measured at
the module rather than at the wall, so the absolute energy figures are comparable within this setup but not across
setups.

**Asymmetry between the two controls.** The explicit Q/DQ evidence exists for the ViT only: the ResNet-18 Q/DQ graph
was rejected by the TensorRT parser at a convolution weight dequantiser, so the CNN side of the comparison rests on
the implicit path. The entropy-calibrator control is reported as an engine-size ratio without a layer-by-layer dump.

**Model family.** Two ResNets and a compact transformer family; three standard `timm` models enter the engine audit
only, so the accuracy and latency results do not cover DeiT or Swin at full scale. The sparsity branch builds on
weights that were not retrained, so it measures the cheap path rather than the ceiling of 2:4 sparsity.

**Measurement and statistics.** Latencies are specific to 28x28 inputs and to TensorRT 10.16.1.11 (workstation) and
10.3.0 (edge); the 3-5% preprocessing share is a property of this input size and would not transfer to 224x224. Six to
nine paired runs per cell bound the detectable effect to a few tenths of a point for most datasets but not for
BreastMNIST or RetinaMNIST; the equivalence margin is one percentage point and no smaller margin is claimed, and the
edge runs use a single seed.

**Study design.** The speedup and accuracy criteria were fixed before the final measurement sweep but were not
pre-registered, and the seed aggregation is descriptive: clustering by dataset leaves every conclusion unchanged, but
the reported intervals are spreads across runs rather than population intervals over datasets.

## 7 Conclusion

Compression pays off, but not along the ladder practitioners expect. On a workstation GPU and a Jetson-class device,
FP16 delivered every gain we could defend — 2.94×/2.57×/1.39× on three architectures, 1.60× with 58% lower energy on
the edge — while INT8 was a large win for the CNNs (4.06×) and, for the ViT, **an engine that had not been quantized
at all**: same size, same logits. The accuracy cost we could detect was negligible (no comparison survived BH
correction, largest change 0.30 pp), for which we report equivalence at the stated one-percentage-point margin in 17 of 18 cells and no detected difference in the eighteenth.

What makes the ViT case actionable is that the failure is not in the architecture. Under an explicit symmetric Q/DQ
graph the same network quantizes to 206 INT8 tensors at 0.38× the FP32 engine size, and an entropy calibrator leaves
the implicit path no better; so this no-op belongs to the implicit calibration path, not to transformers. The transferable artifacts are
therefore two: report `size(INT8)/size(FP32)` before reporting an INT8 speedup, and treat the ratio as a screen only -
our own Q/DQ engine shrank to 0.38x and still ran 32% slower than FP32, so the latency must be measured even when the
engine does shrink.

---

## Statements and Declarations

### Data Availability

All datasets are public MedMNIST v2 subsets (CC BY 4.0; DermaMNIST is CC BY-NC 4.0), obtained through the official
`medmnist` package. No new human or animal data were collected. Derived artifacts (per-configuration measurement JSON plus `manifest.json` files recording file SHA-256, code
hash, and environment versions) are retained in the project repository; the harness, the raw measurement files and the manuscript sources are publicly available at https://github.com/BRAD-cording/PQLA (the PQLA, for Precision Ladder Audit, harness), and a release archive will be deposited with a DOI upon acceptance.

### Ethics

This study uses only de-identified, publicly released benchmark images. No ethics approval or informed consent was
required.

### Conflicts of Interest

The authors declare no competing interests.

### Funding

This research received no external funding.

### CRediT Author Contributions

**Yibo Zhang:** Conceptualization, Methodology, Software, Investigation, Formal analysis, Data curation, Writing - original draft, Writing - review and editing. **Muhammad Syafiq bin Mohd Pozi:** Supervision, Writing - review and editing. **Osman B Ghazali:** Supervision, Writing - review and editing.

### AI Use Disclosure

An AI coding assistant was used, under direct human direction, for three tasks: writing and running the
measurement scripts, drafting sections of the manuscript text, and editing that text for clarity. It had no role in
the research design, in choosing what to measure, or in deciding what the results mean. Every number in this paper is
computed by a script from the raw measurement files, not transcribed or estimated by the assistant, and each was
re-checked against those files by the human authors before submission. All figures are programmatically generated
from the same files: no generative image model was used at any point. The authors reviewed, and where necessary
rewrote, every sentence, and take full responsibility for the content. No AI system is listed as an author or
credited with any contribution.

---

## References

1. Kim, M., Choi, J., Yang, H., Kim, J., Song, J., Kang, U.: Prune-then-quantize or quantize-then-prune? Understanding the impact of compression order in joint model compression. In: International Conference on Learning Representations (ICLR) (2026). arXiv:2603.18426

2. Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., Ni, B.: MedMNIST v2 - a large-scale lightweight benchmark for 2D and 3D biomedical image classification. Sci. Data 10, 41 (2023). https://doi.org/10.1038/s41597-022-01721-8

3. Shin, Y.: Is INT8 portable? A cross-platform measurement study of quantized inference on embedded and automotive accelerators. arXiv:2609.16085 (2026)

4. Szegedi, R., Bukschat, Y., Vetter, M.: A comparative study of neural network performance on the NVIDIA Jetson Orin Nano. IEEE Access 14, 107765-107785 (2026). https://doi.org/10.1109/ACCESS.2026.3712902

5. Han, K., Wang, Y., Chen, H., Chen, X., Guo, J., Liu, Z., Tang, Y., Xiao, A., Xu, C., Xu, Y., Yang, Z., Zhang, Y., Tao, D.: A survey on vision transformer. IEEE Trans. Pattern Anal. Mach. Intell. 45(1), 87-110 (2023). https://doi.org/10.1109/TPAMI.2022.3152247

6. Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., Kalenichenko, D.: Quantization and training of neural networks for efficient integer-arithmetic-only inference. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 2704-2713 (2018). https://doi.org/10.1109/CVPR.2018.00286

7. Yuan, Z., Xue, C., Chen, Y., Wu, Q., Sun, G.: PTQ4ViT: post-training quantization for vision transformers with twin uniform quantization. In: European Conference on Computer Vision (ECCV), LNCS, pp. 191-207 (2022). https://doi.org/10.1007/978-3-031-19775-8_12

8. Liu, J., Lai, J., Deng, X., Jiang, C., Zheng, N.: H-ViT: hardware-friendly post-training quantization for efficient vision transformer inference. Auton. Intell. Syst. 5, 32 (2025). https://doi.org/10.1007/s43684-025-00121-0

9. Chauhan, A., Tiwari, U., Raj, V.: Post training mixed precision quantization of neural networks using first-order information. In: Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops (ICCVW) (2023). https://doi.org/10.1109/ICCVW60793.2023.00144

10. Xie, J., Ding, C., Li, X., et al.: NestQuant: post-training integer-nesting quantization for on-device DNN. IEEE Trans. Mob. Comput. (2025). https://doi.org/10.1109/TMC.2025.3582583

11. Abdel-Salam, R., Abdel-Gawad, A.H., Wassal, A.: VLCQ: post-training quantization for deep neural networks using variable length coding. Future Gener. Comput. Syst. (2025). https://doi.org/10.1016/j.future.2024.107654

12. He, K., Zhang, X., Ren, S., Sun, J.: Deep residual learning for image recognition. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 770-778 (2016). https://doi.org/10.1109/CVPR.2016.90

13. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., Houlsby, N.: An image is worth 16x16 words: transformers for image recognition at scale. In: International Conference on Learning Representations (ICLR) (2021). arXiv:2010.11929

14. Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., Guo, B.: Swin transformer: hierarchical vision transformer using shifted windows. In: Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV) (2021). https://doi.org/10.1109/ICCV48922.2021.00986

15. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., Chen, L.-C.: MobileNetV2: inverted residuals and linear bottlenecks. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 4510-4520 (2018). https://doi.org/10.1109/CVPR.2018.00474

16. Shen, D., Wu, G., Suk, H.-I.: Deep learning in medical image analysis. Annu. Rev. Biomed. Eng. 19, 221-248 (2017). https://doi.org/10.1146/annurev-bioeng-071516-044442
17. Gholami, A., Kim, S., Dong, Z., Yao, Z., Mahoney, M.W., Keutzer, K.: A survey of quantization methods for efficient neural network inference. arXiv:2103.13630 (2021)
18. Krishnamoorthi, R.: Quantizing deep convolutional networks for efficient inference: a whitepaper. arXiv:1806.08342 (2018)
19. Nagel, M., Fournarakis, M., Amjad, R.A., Bondarenko, Y., van Baalen, M., Blankevoort, T.: A white paper on neural network quantization. arXiv:2106.08295 (2021)
20. Wei, X., Gong, R., Li, Y., Liu, X., Yu, F.: QDrop: randomly dropping quantization for extremely low-bit post-training quantization. arXiv:2203.05740 (2022)
21. Han, S., Mao, H., Dally, W.J.: Deep compression: compressing deep neural networks with pruning, trained quantization and Huffman coding. arXiv:1510.00149 (2015)
22. Frankle, J., Carbin, M.: The lottery ticket hypothesis: finding sparse, trainable neural networks. arXiv:1803.03635 (2018)
23. Touvron, H., Cord, M., Douze, M., Massa, F., Sablayrolles, A., Jegou, H.: Training data-efficient image transformers and distillation through attention. arXiv:2012.12877 (2020)
24. Zhou, A., Ma, Y., Zhu, J., Liu, J., Zhang, Z., Yuan, K., Sun, W., Li, H.: Learning N:M fine-grained structured sparse neural networks from scratch. In: International Conference on Learning Representations (ICLR) (2021). arXiv:2102.04010
25. Gondimalla, A., Thottethodi, M., Vijaykumar, T.N.: Eureka: efficient tensor cores for one-sided unstructured sparsity in DNN inference. In: IEEE/ACM International Symposium on Microarchitecture (MICRO) (2023). https://doi.org/10.1145/3613424.3614312
26. Sun, Y.-F., Zheng, L., Wang, Q.-G., et al.: Accelerating sparse deep neural network inference using GPU tensor cores. In: IEEE High Performance Extreme Computing Conference (HPEC) (2022). https://doi.org/10.1109/HPEC55821.2022.9926300
27. Li, R., Wang, H., Guan, J.-T., et al.: ATA-ViT: an efficient vision transformer framework based on adaptive token aggregation and 2:4 structured sparsity. In: Proceedings of the 5th International Conference on Computer, Artificial Intelligence and Control Engineering (2026). https://doi.org/10.1145/3804601.3804742
28. Tu, X.-L., Mallik, A., Chen, D., et al.: Unveiling energy efficiency in deep learning: measurement, prediction, and scoring across edge devices. In: ACM Symposium on Edge Computing (SEC) (2023). https://doi.org/10.1145/3583740.3628442
29. Swaminathan, T.P., Silver, C., Akilan, T.: Benchmarking deep learning models on NVIDIA Jetson Nano for real-time systems: an empirical investigation. Procedia Comput. Sci. (2024). arXiv:2406.17749
30. Alqahtani, D.K., Cheema, M.A., Rodriguez, M., et al.: A comprehensive evaluation of deep learning object detection models on heterogeneous edge devices. arXiv:2409.16808 (2024)
31. Pham, H.V., Tran, T., Le, C.D., et al.: Benchmarking Jetson edge devices with an end-to-end video-based anomaly detection system. In: Future of Information and Communication Conference (FICC) (2023). https://doi.org/10.1007/978-3-031-53963-3_25
32. Kolosov, D., Kelefouras, V., Kourtessis, P., et al.: Anatomy of deep learning image classification and object detection on commercial edge devices: a case study on face mask detection. IEEE Access 10 (2022). https://doi.org/10.1109/ACCESS.2022.3214214
33. Gafni, T., Karnieli, A., Hanani, Y.: Dual precision quantization for efficient and accurate deep neural networks inference. In: IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW) (2025). https://doi.org/10.1109/CVPRW67362.2025.00308
34. Ho, N.-D., Jeong, G., Kang, C.-M., et al.: MERSIT: a hardware-efficient 8-bit data format with enhanced post-training quantization DNN accuracy. In: Design Automation Conference (DAC) (2024). https://doi.org/10.1145/3649329.3655907
35. Shalby, H.H.Y., Pittorino, F., Palermo, F., et al.: DQT: dynamic quantization training via dequantization-free nested integer arithmetic. In: AAAI Conference on Artificial Intelligence (2025). https://doi.org/10.1609/aaai.v40i30.39717
36. Isenkul, M.E., et al.: Energy-aware deep learning for real-time video analysis through pruning, quantization, and hardware optimization. J. Real-Time Image Process. 22 (2025). https://doi.org/10.1007/s11554-025-01703-0
37. Costa, R., et al.: Throughput impact of software multithreading for deep-learning inference on the AMD Kria KV260. J. Real-Time Image Process. 23 (2026). https://doi.org/10.1007/s11554-026-01889-x
38. Yu, J., et al.: Efficient NPU-GPU scheduling for real-time deep learning inference on mobile devices. J. Real-Time Image Process. 22 (2025). https://doi.org/10.1007/s11554-025-01670-6
39. Ahmed, S., et al.: Real-time and accurate deep learning-based multi-organ nucleus segmentation in histology images. J. Real-Time Image Process. 21 (2024). https://doi.org/10.1007/s11554-024-01420-0
40. Alcain, E., et al.: Real-time patch-based medical image modality propagation by GPU computing. J. Real-Time Image Process. 13, 193-204 (2017). https://doi.org/10.1007/s11554-016-0568-0
41. NVIDIA: TensorRT Developer Guide, version 10.16.1.11 (INT8 calibration, explicit quantization, structured sparsity). https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/ (2026). Accessed 28 November 2026
42. NVIDIA: Polygraphy, a toolkit for inspecting TensorRT models and engines. https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy (2026). Accessed 28 November 2026
43. NVIDIA: TensorRT performance tuning guide, version 10.16.1.11. https://docs.nvidia.com/deeplearning/tensorrt/performance/ (2026). Accessed 28 November 2026
