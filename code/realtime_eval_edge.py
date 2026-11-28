"""Edge real-time evaluation with an automatic backend choice.

Backend priority: pycuda (classic Jetson setup) -> torch CUDA streams (works when pycuda is absent).
Both produce the same measurement: per-inference latency distribution and deadline-miss counts.
"""
import json
import os
import sys
import time

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
BUDGETS = {30: 1000.0 / 30, 60: 1000.0 / 60, 120: 1000.0 / 120}

try:
    import pycuda.driver as cuda  # noqa: F401
    BACKEND = "pycuda"
except Exception:  # noqa: BLE001
    BACKEND = "torch" if __import__("importlib").util.find_spec("torch") else "none"
print("backend:", BACKEND)


def build(onnx_path, prec, calib):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, logger)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            raise RuntimeError("parse failed")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if prec == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    elif prec == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)

        class Cal(trt.IInt8MinMaxCalibrator):
            def __init__(self, data):
                trt.IInt8MinMaxCalibrator.__init__(self)
                self.d = np.ascontiguousarray(data, dtype=np.float32)
                self.i, self.b = 0, 8

            def get_batch_size(self):
                return self.b

            def get_batch(self, names):
                if self.i + self.b > len(self.d):
                    return None
                c = self.d[self.i:self.i + self.b]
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
    return trt.Runtime(logger).deserialize_cuda_engine(bytes(ser)), len(bytes(ser))


# ----------------------------------------------------------------- backends
def bench_torch(eng, iters=2000, warmup=200):
    import tensorrt as trt
    import torch

    ctx = eng.create_execution_context()
    inp = torch.randn(1, 3, 28, 28, device="cuda").contiguous()
    out = torch.zeros(1, 8, device="cuda").contiguous()
    for i in range(eng.num_io_tensors):
        n = eng.get_tensor_name(i)
        ctx.set_tensor_address(n, inp.data_ptr() if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT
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
    return np.array([a.elapsed_time(b) for a, b in zip(s, e)], dtype=np.float64)


def bench_pycuda(eng, iters=2000, warmup=200):
    import pycuda.autoinit  # noqa: F401
    import pycuda.driver as cuda

    ctx = eng.create_execution_context()
    inp = np.random.randn(1, 3, 28, 28).astype(np.float32)
    out = np.zeros((1, 8), dtype=np.float32)
    d_in, d_out = cuda.mem_alloc(inp.nbytes), cuda.mem_alloc(out.nbytes)
    ctx.set_tensor_address(eng.get_tensor_name(0), int(d_in))
    ctx.set_tensor_address(eng.get_tensor_name(1), int(d_out))
    stream = cuda.Stream()
    for _ in range(warmup):
        ctx.execute_async_v3(stream_handle=stream.handle)
    stream.synchronize()
    ms = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        a, b = cuda.Event(), cuda.Event()
        a.record(stream)
        ctx.execute_async_v3(stream_handle=stream.handle)
        b.record(stream)
        stream.synchronize()
        ms[i] = a.time_since(b)
    return ms


def summarize(ms):
    res = {"n": int(len(ms)), "p50_ms": float(np.percentile(ms, 50)),
           "p95_ms": float(np.percentile(ms, 95)), "p99_ms": float(np.percentile(ms, 99)),
           "p999_ms": float(np.percentile(ms, 99.9)), "max_ms": float(ms.max()),
           "mean_ms": float(ms.mean()), "cv_pct": float(100.0 * ms.std() / ms.mean())}
    for fps, budget in BUDGETS.items():
        res[f"miss_rate_{fps}fps_pct"] = float(100.0 * (ms > budget).mean())
    return res


def sustained(eng, seconds=15):
    if BACKEND == "torch":
        import torch
        ctx = eng.create_execution_context()
        inp = torch.randn(1, 3, 28, 28, device="cuda").contiguous()
        out = torch.zeros(1, 8, device="cuda").contiguous()
        for i in range(eng.num_io_tensors):
            n = eng.get_tensor_name(i)
            ctx.set_tensor_address(n, inp.data_ptr() if eng.get_tensor_mode(n)
                                   == __import__("tensorrt").TensorIOMode.INPUT else out.data_ptr())
        stream = torch.cuda.Stream()
        t0, n = time.time(), 0
        with torch.cuda.stream(stream):
            while time.time() - t0 < seconds:
                ctx.execute_async_v3(stream.cuda_stream)
                n += 1
        stream.synchronize()
    else:
        import pycuda.autoinit  # noqa: F401
        import pycuda.driver as cuda
        ctx = eng.create_execution_context()
        inp = np.random.randn(1, 3, 28, 28).astype(np.float32)
        out = np.zeros((1, 8), dtype=np.float32)
        d_in, d_out = cuda.mem_alloc(inp.nbytes), cuda.mem_alloc(out.nbytes)
        ctx.set_tensor_address(eng.get_tensor_name(0), int(d_in))
        ctx.set_tensor_address(eng.get_tensor_name(1), int(d_out))
        stream = cuda.Stream()
        t0, n = time.time(), 0
        while time.time() - t0 < seconds:
            ctx.execute_async_v3(stream_handle=stream.handle)
            n += 1
        stream.synchronize()
    dt = time.time() - t0
    return {"seconds": round(dt, 1), "inferences": n, "achieved_fps": round(n / dt, 1)}


def main():
    calib_path = os.path.join(OUT, "calib64.npz")
    calib = np.load(calib_path)["x"] if os.path.exists(calib_path) else \
        np.random.randn(64, 3, 28, 28).astype(np.float32)
    out = {"device": "jetson-orin", "backend": BACKEND, "budgets_ms": BUDGETS, "configs": {}}
    for name in ("bloodmnist_r18_s0_i28_e30_b1.onnx", "bloodmnist_vit_s0_i28_e30_b1.onnx"):
        path = os.path.join(OUT, name)
        if not os.path.exists(path):
            print("missing", name)
            continue
        arch = "r18" if "r18" in name else "vit"
        for prec in ("fp32", "fp16", "int8"):
            try:
                eng, nbytes = build(path, prec, calib)
                ms = bench_torch(eng) if BACKEND == "torch" else bench_pycuda(eng)
                rec = summarize(ms)
                rec["engine_bytes"] = nbytes
                rec["sustained"] = sustained(eng)
                out["configs"][f"{arch}_{prec}"] = rec
                print(f"{arch:4s} {prec:5s} p50={rec['p50_ms']:7.2f} p99={rec['p99_ms']:7.2f} "
                      f"miss30={rec['miss_rate_30fps_pct']:5.1f}% miss60={rec['miss_rate_60fps_pct']:5.1f}% "
                      f"fps={rec['sustained']['achieved_fps']}")
            except Exception as exc:  # noqa: BLE001
                out["configs"][f"{arch}_{prec}"] = {"error": str(exc)[:200]}
                print(f"{arch} {prec} FAILED: {str(exc)[:110]}")

    with open(os.path.join(OUT, "realtime_orin.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote realtime_orin.json")


if __name__ == "__main__":
    main()
