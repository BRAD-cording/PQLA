# PQLA — Precision Ladder Audit

**When Does Compression Pay Off? A TensorRT Audit of Precision Ladders for Lightweight Medical Image Classifiers**

An end-to-end deployment audit of the compression ladder (FP32 → FP16 → INT8 → 2:4 sparsity) for small medical
image classifiers, on a workstation GPU, a laptop GPU and an edge SoC.

## Headline result

FP16 is a reliable gain: **2.94× / 2.57× / 1.39×** over FP32 for ResNet-18, ResNet-50 and a compact ViT.

INT8 is **not** a guaranteed second rung, and the reason is specific. Asking TensorRT for INT8 through the
**implicit calibration path** (`BuilderFlag.INT8` + a calibrator) silently produced an engine that is byte-for-byte
FP32 for the ViT — while the same pipeline quantizes both ResNets (engine-size ratio 0.16–0.21).

The controlled follow-up shows where the failure lives:

| ViT build | engine / FP32 | INT8 tensors in the engine |
|---|---|---|
| implicit, MinMax calibrator | 1.000 | 0 |
| implicit, **Entropy** calibrator | 0.999 | — |
| **explicit symmetric INT8 Q/DQ** | **0.379** | **206 int8 / 84 float32** |

So the network quantizes fine when given a well-formed symmetric Q/DQ graph; **the implicit path is what silently
does nothing**, and swapping the calibrator does not rescue it. The practical rule follows from the same table:
check the engine-size ratio before believing any INT8 speedup.

## The check we recommend

```
ratio = size(engine_INT8) / size(engine_FP32)
```

- `ratio ≈ 1.0` → nothing was quantized; the latency number says nothing about INT8. Switch to explicit Q/DQ.
- `ratio < 0.5` → weights were quantized; confirm with a layer dump.

This is a **screen**: `code/audit_engine_size.py` flags the case, `code/layer_inspect.py` confirms it.

## Repository layout

```
code/
  train.py                 training with train-only normalization (leak fix)
  export_onnx.py           ONNX export, opset 17
  build_engine.py          TensorRT build: FP32 / FP16 / INT8 / 2:4 sparse
  audit_engine_size.py     engine-size ratio detector (the recommended check)
  layer_inspect.py         Polygraphy layer-by-layer dtype dump
  qdq_control.py           INT8 control battery: implicit MinMax / implicit Entropy / explicit Q/DQ
  verify_qdq_engine.py     rebuilds the Q/DQ engine and counts INT8 tensors
  measure.py               latency p50/p95, board power, thermal soak
  tost_test.py             paired deltas, BH-FDR, TOST at 1 pp margin
  make_figures.py          all figures (programmatic, Okabe-Ito palette)
experiments/               raw per-configuration JSON — every table regenerates from here
  qdq_control.json         the control battery summarised above
docs/
  paper/                   manuscript (Springer svjour3), figures, audit ledgers
  repro.md  hardware.md    reproduction steps and the device/version matrix
```

## Hardware and toolchain

| Device | SM | TensorRT | Role |
|---|---|---|---|
| 2 × RTX 4090 D | 8.9 | 10.16.1.11, 10.3.0 | main measurements, unit-variance check |
| RTX 4060 Laptop (8 GB) | 8.9 | 10.16.1.11 | independent replication (engine-size audit) |
| Jetson Orin Nano Super | 8.7 | 10.3.0 | edge latency, power, thermal (FP32/FP16 only — INT8 unavailable) |

Engines are **rebuilt on every device**: TensorRT plans are not portable across SM versions or TRT releases.

## Reproducing the control experiment

```bash
python code/qdq_control.py        # MinMax vs Entropy vs explicit Q/DQ
python code/verify_qdq_engine.py  # rebuild the Q/DQ engine, count INT8 tensors
```

`code/qdq_control.py` handles three converter pitfalls that make TensorRT reject an ORT QDQ graph: bias tensors
must keep a float dequantiser, every zero-point must be int8, and the graph needs `quant_pre_process`.

## Data

MedMNIST v2 (CC BY 4.0), nine 2D subsets at 28×28. Normalization statistics come from the **training split only**;
the paper reports the accuracy change this fix produces (+1.16 pp, 95% CI [+0.34, +1.98], driven mainly by
PathMNIST).

## Status of results

| Claim | Evidence |
|---|---|
| FP16 speedups | 27 runs per architecture, paired deltas, 95% CI |
| Implicit INT8 path no-ops on the ViT | engine-size ratio 1.00 + layer dump (0 int8 / 194 float32) |
| Explicit Q/DQ quantizes the same ViT | 206 int8 tensors, engine 0.379× |
| Calibrator choice is not the cause | Entropy calibrator still 0.999 |
| Accuracy: no difference detected | BH-FDR 0/18 significant; TOST 17/18 within 1 pp |
| 2:4 sparsity is not free | 1.01–1.03× for CNNs without retraining |

**Known asymmetry:** the ResNet-18 Q/DQ graph was rejected by the TensorRT parser, so the explicit-path evidence
exists for the ViT only; the ResNet-18 comparison rests on the implicit path.

## Licence

Code MIT · manuscript, figures and derived measurements CC BY 4.0.

## Citation

See `CITATION.cff`.
