"""Real-time evaluation: full latency distribution, p99, and deadline-miss rates.

Complements the existing p50/p95 reporting with the statistics a real-time venue asks for:
  * per-inference distribution (not just percentiles)
  * fraction of inferences exceeding a stated latency budget (30 / 60 / 120 FPS)
  * achieved throughput under a continuous 60 s load
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = "experiments/realtime"
os.makedirs(OUT, exist_ok=True)

BUDGETS = {30: 1000.0 / 30, 60: 1000.0 / 60, 120: 1000.0 / 120}  # ms per frame


def load_calib(n=512):
    from medmnist import BloodMNIST
    tr = BloodMNIST(split="train", size=28, download=False)
    va = BloodMNIST(split="val", size=28, download=False)
    xtr = tr.imgs.astype(np.float32) / 255.0
    mu = xtr.mean(axis=(0, 1, 2), keepdims=True)
    sd = xtr.std(axis=(0, 1, 2), keepdims=True) + 1e-6
    xv = ((va.imgs.astype(np.float32) / 255.0 - mu) / sd).astype(np.float32)
    return np.transpose(xv[:n], (0, 3, 1, 2))


def build(onnx_path, prec, calib=None):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, logger)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            raise RuntimeError(f"parse failed: {onnx_path}")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if prec == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    elif prec == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)

        class Cal(trt.IInt8MinMaxCalibrator):
            def __init__(self, data):
                trt.IInt8MinMaxCalibrator.__init__(self)
                self.data = np.ascontiguousarray(data, dtype=np.float32)
                self.i, self.b = 0, 8

            def get_batch_size(self):
                return self.b

            def get_batch(self, names):
                if self.i + self.b > len(self.data):
                    return None
                c = self.data[self.i:self.i + self.b]
                self.i += self.b
                return [int(c.ctypes.data)]

            def read_calibration_cache(self):
                return None

            def write_calibration_cache(self, cache):
                pass

        cfg.int8_calibrator = Cal(calib)
    ser = builder.build_serialized_network(net, cfg)
    if ser is None:
        raise RuntimeError("build returned None")
    eng = trt.Runtime(logger).deserialize_cuda_engine(bytes(ser))
    return eng, len(bytes(ser))


def _bind(engine, ctx, inp, out):
    import tensorrt as trt
    for i in range(engine.num_io_tensors):
        n = engine.get_tensor_name(i)
        mode = engine.get_tensor_mode(n)
        ctx.set_tensor_address(n, inp.data_ptr() if mode == trt.TensorIOMode.INPUT else out.data_ptr())


def bench(engine, ncls, iters=3000, warmup=200):
    ctx = engine.create_execution_context()
    inp = torch.randn(1, 3, 28, 28, device="cuda").contiguous()
    out = torch.empty(1, ncls, device="cuda").contiguous()
    _bind(engine, ctx, inp, out)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    with torch.cuda.stream(stream):
        for i in range(iters):
            starts[i].record(stream)
            ctx.execute_async_v3(stream.cuda_stream)
            ends[i].record(stream)
    stream.synchronize()
    ms = np.array([s.elapsed_time(e) for s, e in zip(starts, ends)], dtype=np.float64)

    res = {
        "n": int(iters),
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
        "p999_ms": float(np.percentile(ms, 99.9)),
        "max_ms": float(ms.max()),
        "mean_ms": float(ms.mean()),
        "cv_pct": float(100.0 * ms.std() / ms.mean()),
    }
    for fps, budget in BUDGETS.items():
        res[f"miss_rate_{fps}fps_pct"] = float(100.0 * (ms > budget).mean())
        res[f"budget_{fps}fps_ms"] = round(budget, 2)
    return res


def sustained(engine, ncls, seconds=60):
    """Continuous load: how many inferences complete and how regular is the pace."""
    ctx = engine.create_execution_context()
    inp = torch.randn(1, 3, 28, 28, device="cuda").contiguous()
    out = torch.empty(1, ncls, device="cuda").contiguous()
    _bind(engine, ctx, inp, out)
    stream = torch.cuda.Stream()
    t0 = time.time()
    n = 0
    with torch.cuda.stream(stream):
        while time.time() - t0 < seconds:
            ctx.execute_async_v3(stream.cuda_stream)
            n += 1
    stream.synchronize()
    dt = time.time() - t0
    return {"seconds": round(dt, 1), "inferences": n, "achieved_fps": round(n / dt, 1),
            "ms_per_inference": round(1000.0 * dt / n, 3)}


def main():
    calib = load_calib()
    models = {
        "r18": ("checkpoints/bloodmnist_r18_s0_i28_e30_b1.onnx", 8, ["fp32", "fp16", "int8"]),
        "vit": ("checkpoints/bloodmnist_vit_s0_i28_e30_b1.onnx", 8, ["fp32", "fp16", "int8"]),
    }
    out = {"device": torch.cuda.get_device_name(0), "budgets": BUDGETS, "configs": {}}
    for arch, (onnx_path, ncls, precs) in models.items():
        if not os.path.exists(onnx_path):
            print("missing", onnx_path)
            continue
        for prec in precs:
            try:
                eng, nbytes = build(onnx_path, prec, calib)
                rec = bench(eng, ncls)
                rec["engine_bytes"] = nbytes
                rec["sustained"] = sustained(eng, ncls, seconds=20)
                out["configs"][f"{arch}_{prec}"] = rec
                print(f"{arch:4s} {prec:5s} p50={rec['p50_ms']:.3f} p99={rec['p99_ms']:.3f} "
                      f"miss60={rec['miss_rate_60fps_pct']:.2f}% fps={rec['sustained']['achieved_fps']}")
            except Exception as exc:  # noqa: BLE001
                out["configs"][f"{arch}_{prec}"] = {"error": str(exc)[:200]}
                print(f"{arch} {prec} FAILED: {str(exc)[:120]}")

    with open(os.path.join(OUT, "realtime_4090d.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", os.path.join(OUT, "realtime_4090d.json"))


if __name__ == "__main__":
    main()
