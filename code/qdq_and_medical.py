"""Two measurements the review panel demanded.

1. The explicit Q/DQ ViT engine: does it run, what does it change (logits), how fast is it, and is
   its accuracy preserved?  Until now the paper only reported its size.
2. Per-class sensitivity/specificity on an imbalanced medical task (DermaMNIST), FP32 vs INT8, so the
   "medical" claim rests on something a clinician would look at rather than on aggregate accuracy.
"""
import json
import os
import sys

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = "experiments/qdq_control"
os.makedirs(OUT, exist_ok=True)


def build(onnx_path, prec, calib=None, cache=None):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, logger)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            return None, "parse failed"
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if prec == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    elif prec == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        if calib is not None:
            class Cal(trt.IInt8MinMaxCalibrator):
                def __init__(self, data, path):
                    trt.IInt8MinMaxCalibrator.__init__(self)
                    self.d = np.ascontiguousarray(data, dtype=np.float32)
                    self.i, self.b, self.path = 0, 8, path

                def get_batch_size(self):
                    return self.b

                def get_batch(self, names):
                    if self.i + self.b > len(self.d):
                        return None
                    c = self.d[self.i:self.i + self.b]
                    self.i += self.b
                    return [int(c.ctypes.data)]

                def read_calibration_cache(self):
                    if self.path and os.path.exists(self.path):
                        return open(self.path, "rb").read()
                    return None

                def write_calibration_cache(self, cache):
                    if self.path:
                        open(self.path, "wb").write(cache)

            cfg.int8_calibrator = Cal(calib, cache)
    ser = builder.build_serialized_network(net, cfg)
    if ser is None:
        return None, "build returned None"
    return trt.Runtime(logger).deserialize_cuda_engine(bytes(ser)), len(bytes(ser))


def infer(engine, x, ncls):
    """Return (predictions, logits) for a stack of NCHW float32 samples."""
    import tensorrt as trt
    ctx = engine.create_execution_context()
    inp = torch.empty(1, 3, 28, 28, device="cuda").contiguous()
    out = torch.empty(1, ncls, device="cuda").contiguous()
    for i in range(engine.num_io_tensors):
        n = engine.get_tensor_name(i)
        ctx.set_tensor_address(n, inp.data_ptr() if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT
                               else out.data_ptr())
    preds = np.zeros(len(x), dtype=np.int64)
    logits = np.zeros((len(x), ncls), dtype=np.float32)
    for k in range(len(x)):
        inp.copy_(torch.from_numpy(x[k:k + 1]).cuda())
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.current_stream().synchronize()
        v = out[0].cpu().numpy()
        logits[k] = v
        preds[k] = int(v.argmax())
    return preds, logits


def latency(engine, ncls, iters=2000, warmup=200):
    import tensorrt as trt
    ctx = engine.create_execution_context()
    inp = torch.randn(1, 3, 28, 28, device="cuda").contiguous()
    out = torch.zeros(1, ncls, device="cuda").contiguous()
    for i in range(engine.num_io_tensors):
        n = engine.get_tensor_name(i)
        ctx.set_tensor_address(n, inp.data_ptr() if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT
                               else out.data_ptr())
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    with torch.cuda.stream(stream):
        for i in range(iters):
            s[i].record(stream)
            ctx.execute_async_v3(stream.cuda_stream)
            e[i].record(stream)
    stream.synchronize()
    ms = np.array([a.elapsed_time(b) for a, b in zip(s, e)])
    return {"p50_ms": float(np.percentile(ms, 50)), "p99_ms": float(np.percentile(ms, 99)),
            "cv_pct": float(100 * ms.std() / ms.mean())}


def load_split(name, split, size=28):
    import medmnist
    cls = getattr(medmnist, name)
    d = cls(split=split, size=size, download=False)
    x = np.transpose(d.imgs.astype(np.float32) / 255.0, (0, 3, 1, 2))
    y = d.labels.reshape(len(d.labels), -1)[:, 0].astype(np.int64)
    tr = cls(split="train", size=size, download=False)
    xtr = tr.imgs.astype(np.float32) / 255.0
    mu = xtr.mean(axis=(0, 1, 2)).reshape(1, 3, 1, 1)
    sd = (xtr.std(axis=(0, 1, 2)).reshape(1, 3, 1, 1) + 1e-6)
    return ((x - mu) / sd).astype(np.float32), y


def main():
    result = {}

    # ---------- 1. the explicit Q/DQ ViT engine ----------
    qdq = "experiments/qdq_control/vit_qdq_int8.onnx"
    fp32_onnx = "checkpoints/bloodmnist_vit_s0_i28_e30_b1.onnx"
    if os.path.exists(qdq):
        x, y = load_split("BloodMNIST", "test")
        e32, b32 = build(fp32_onnx, "fp32")
        eq, bq = build(qdq, "int8")
        if e32 and eq:
            p32, l32 = infer(e32, x[:400], 8)
            pq, lq = infer(eq, x[:400], 8)
            d = float(np.abs(l32 - lq).max())
            rec = {
                "engine_fp32_bytes": b32,
                "engine_qdq_bytes": bq,
                "ratio": round(bq / b32, 4),
                "max_abs_logit_delta_400_samples": d,
                "argmax_agreement_pct": float(100 * (p32 == pq).mean()),
                "acc_fp32_pct": float(100 * (p32 == y[:400]).mean()),
                "acc_qdq_pct": float(100 * (pq == y[:400]).mean()),
                "latency_fp32": latency(e32, 8),
                "latency_qdq": latency(eq, 8),
            }
            result["vit_qdq_measured"] = rec
            print("QDQ ViT:", json.dumps(rec, indent=1)[:900])
        else:
            result["vit_qdq_measured"] = {"error": f"build failed: {b32 if not e32 else bq}"}

    # ---------- 2. per-class sensitivity / specificity, DermaMNIST ----------
    try:
        onnx_d = "checkpoints/dermamnist_r18_s0_i28_e30_tn_dense.onnx"
        cache = "checkpoints/dermamnist_r18_s0_i28_e30_tn_dense_int8.calib"
        xc, _ = load_split("DermaMNIST", "val")
        xt, yt = load_split("DermaMNIST", "test")
        calib = xc[:512]
        ed32, bd32 = build(onnx_d, "fp32")
        ed8, bd8 = build(onnx_d, "int8", calib=calib, cache=cache)
        if ed32 and ed8:
            p32, _ = infer(ed32, xt[:600], 7)
            p8, _ = infer(ed8, xt[:600], 7)
            y600 = yt[:600]

            def per_class(p):
                out = {}
                for c in range(7):
                    tp = int(((p == c) & (y600 == c)).sum())
                    fn = int(((p != c) & (y600 == c)).sum())
                    fp = int(((p == c) & (y600 != c)).sum())
                    tn = int(((p != c) & (y600 != c)).sum())
                    out[str(c)] = {
                        "n": int((y600 == c).sum()),
                        "sensitivity_pct": round(100 * tp / (tp + fn), 2) if tp + fn else None,
                        "specificity_pct": round(100 * tn / (tn + fp), 2) if tn + fp else None,
                    }
                return out

            result["dermamnist_per_class"] = {
                "n_test_used": 600,
                "acc_fp32_pct": float(100 * (p32 == y600).mean()),
                "acc_int8_pct": float(100 * (p8 == y600).mean()),
                "fp32": per_class(p32),
                "int8": per_class(p8),
            }
            print("Derma per-class computed; acc fp32/int8:",
                  round(100 * (p32 == y600).mean(), 2), round(100 * (p8 == y600).mean(), 2))
    except Exception as exc:  # noqa: BLE001
        result["dermamnist_per_class"] = {"error": str(exc)[:200]}
        print("derma failed:", str(exc)[:160])

    with open(os.path.join(OUT, "qdq_measured.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    print("wrote", os.path.join(OUT, "qdq_measured.json"))


if __name__ == "__main__":
    main()
