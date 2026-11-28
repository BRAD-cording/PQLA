# PQLA — Precision Ladder Audit

**When Does Compression Pay Off? A TensorRT Audit of Precision Ladders for Lightweight Medical Image Classifiers**

An end-to-end deployment audit of the compression ladder (FP32 → FP16 → INT8 → 2:4 sparsity) for small medical
image classifiers, on a workstation GPU, a laptop GPU and an edge SoC.

> **Headline result.** FP16 is a reliable gain (2.94× / 2.57× / 1.39× over FP32 for ResNet-18, ResNet-50 and a
> compact ViT). INT8 is **not** a guaranteed second rung: for the two ResNets it quantizes (engine-size ratio
> 0.16 / 0.21) and gives 4.06× / 2.94×, but for **every vision transformer we built** the engine comes out with
> **no quantized weights at all** — engine size unchanged, zero INT8 tensors in a layer-by-layer dump — on two
> TensorRT versions and three devices.

## The check we recommend

Before interpreting any INT8 latency number, compute

```
ratio = size(engine_INT8) / size(engine_FP32)
```

If `ratio >= 0.9`, the builder most likely did **not** apply INT8 and the speedup you are about to report
measures nothing. This is a **necessary** condition, not a sufficient one — see `code/audit_engine_size.py`.

## Repository layout

```
code/
  train.py               training with train-only normalization (leak fix)
  export_onnx.py         ONNX export, opset 17
  build_engine.py        TensorRT build: FP32 / FP16 / INT8 / 2:4 sparse
  audit_engine_size.py   engine-size ratio detector (the recommended check)
  layer_inspect.py       Polygraphy layer-by-layer dtype dump
  measure.py             latency p50/p95, board power, thermal soak
  tost_test.py           paired deltas, BH-FDR, TOST at 1 pp margin
  vit_topology_matrix.py ViT topology sweep (patch/depth/width/pooling)
  make_figures.py        all figures (programmatic, Okabe-Ito palette)
experiments/             raw per-configuration JSON — every table regenerates from here
  verify/ repeat/ batcharch9/ edge30n/ post/ calib/ manifests/
docs/
  paper/                 manuscript (Springer svjour3), figures, audit ledgers
  repro.md               step-by-step reproduction
  hardware.md            device and version matrix
```

## Hardware and toolchain

| Device | SM | TensorRT | Role |
| --- | --- | --- | --- |
| 2 × RTX 4090 D | 8.9 | 10.16.1.11, 10.3.0 | main measurements, unit-variance check |
| RTX 4060 Laptop (8 GB) | 8.9 | 10.16.1.11 | independent replication |
| Jetson Orin Nano Super | 8.7 | 10.3.0 | edge latency, power, thermal |

Engines are **rebuilt on every device**: TensorRT plans are not portable across SM versions or TRT releases.

## Reproducing

```bash
pip install -r requirements.txt
python code/train.py --dataset pathmnist --arch resnet18 --seed 0
python code/export_onnx.py --ckpt runs/... --out model.onnx
python code/build_engine.py --onnx model.onnx --precision int8 --calib calib.npy
python code/audit_engine_size.py --fp32 fp32.engine --int8 int8.engine   # <- run this first
python code/layer_inspect.py --engine int8.engine --expect int8          # <- then this
python code/measure.py --engine int8.engine --repeat 200
```

If `audit_engine_size.py` reports `ratio >= 0.9`, stop: the INT8 number is meaningless.

## Data

MedMNIST v2 (CC BY 4.0), nine 2D subsets at 28×28. Normalization statistics are computed on the **training split
only**; the paper reports the accuracy change this fix produces (+1.16 pp, 95% CI [+0.34, +1.98]).

## Status of results

| Claim | Evidence |
| --- | --- |
| FP16 speedups | 27 runs per architecture, paired deltas, 95% CI |
| INT8 non-application for ViTs | engine-size ratio + Polygraphy layer dump, 11 transformer instances |
| No accuracy difference | BH-FDR 0/18 significant; TOST 17/18 within 1 pp |
| 2:4 sparsity is not free | 1.01–1.03× for CNNs without retraining |

## Licence

Code MIT · derived data and figures CC BY 4.0.

## Citation

See `CITATION.cff`.
