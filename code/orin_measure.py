"""Orin 侧部署测量（零依赖：只用 numpy + tensorrt + ctypes 调 libcudart）。

在 Jetson 上对导出的 ONNX 本地重建引擎（SM 8.7），测量：
  - 延迟分位（batch=1）
  - 测试集精度
  - 持续负载下的功耗与温度（tegrastats）

不依赖 torch / pycuda。
"""
import argparse
import ctypes
import json
import os
import subprocess
import threading
import time

import numpy as np
import tensorrt as trt


# ---------------------------------------------------------------- cudart
class Cudart:
    def __init__(self):
        last = None
        for name in ("libcudart.so", "/usr/local/cuda/lib64/libcudart.so",
                     "/usr/local/cuda/lib64/libcudart.so.12", "/usr/local/cuda/lib64/libcudart.so.11"):
            try:
                self.rt = ctypes.CDLL(name)
                break
            except OSError as exc:
                last = exc
        else:
            raise RuntimeError(f"libcudart not found: {last}")

        rt = self.rt
        rt.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        rt.cudaMalloc.restype = ctypes.c_int
        rt.cudaFree.argtypes = [ctypes.c_void_p]
        rt.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        rt.cudaMemcpy.restype = ctypes.c_int
        rt.cudaDeviceSynchronize.restype = ctypes.c_int
        rt.cudaEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        rt.cudaEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        rt.cudaEventSynchronize.argtypes = [ctypes.c_void_p]
        rt.cudaEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
        rt.cudaEventDestroy.argtypes = [ctypes.c_void_p]

    def malloc(self, nbytes):
        p = ctypes.c_void_p()
        rc = self.rt.cudaMalloc(ctypes.byref(p), nbytes)
        if rc != 0:
            raise RuntimeError(f"cudaMalloc failed rc={rc} bytes={nbytes}")
        return p

    def free(self, p):
        self.rt.cudaFree(p)

    def h2d(self, dst, src):
        src = np.ascontiguousarray(src)
        self.rt.cudaMemcpy(dst, src.ctypes.data_as(ctypes.c_void_p),
                           ctypes.c_size_t(src.nbytes), 1)

    def d2h(self, dst_np, src):
        dst_np = np.ascontiguousarray(dst_np)
        self.rt.cudaMemcpy(dst_np.ctypes.data_as(ctypes.c_void_p), src,
                           ctypes.c_size_t(dst_np.nbytes), 2)

    def sync(self):
        self.rt.cudaDeviceSynchronize()

    def event(self):
        ev = ctypes.c_void_p()
        self.rt.cudaEventCreate(ctypes.byref(ev))
        return ev

    def record(self, ev):
        self.rt.cudaEventRecord(ev, None)

    def elapsed(self, a, b):
        ms = ctypes.c_float()
        self.rt.cudaEventSynchronize(b)
        self.rt.cudaEventElapsedTime(ctypes.byref(ms), a, b)
        return ms.value


# ---------------------------------------------------------------- calibrator
class MinMaxCalibrator(trt.IInt8MinMaxCalibrator):
    def __init__(self, images, cache_path, batch=8):
        trt.IInt8MinMaxCalibrator.__init__(self)
        self.images = np.ascontiguousarray(images, dtype=np.float32)
        self.cache_path = cache_path
        self.batch = batch
        self.idx = 0

    def get_batch_size(self):
        return self.batch

    def get_batch(self, names):
        if self.idx + self.batch > len(self.images):
            return None
        chunk = self.images[self.idx:self.idx + self.batch]
        self.idx += self.batch
        return [int(chunk.ctypes.data)]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "rb") as fh:
                return fh.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_path, "wb") as fh:
            fh.write(cache)


# ---------------------------------------------------------------- build
def build_engine(onnx_path, prec, calib_images, cache_path, workspace=1 << 30, calib_batch=8):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("; ".join(errs))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace)
    if prec == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    elif prec == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        cfg.int8_calibrator = MinMaxCalibrator(calib_images, cache_path, batch=calib_batch)
    t0 = time.time()
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise RuntimeError("engine build failed")
    build_s = round(time.time() - t0, 2)
    engine = trt.Runtime(logger).deserialize_cuda_engine(bytes(plan))
    return engine, {"bytes": plan.nbytes, "build_s": build_s}


def io_setup(engine, ctx, cu, in_shape, ncls):
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    d_in = cu.malloc(int(np.prod(in_shape)) * 4)
    d_out = cu.malloc(ncls * 4)
    addr_in, addr_out = int(d_in.value), int(d_out.value)
    for n in names:
        mode = engine.get_tensor_mode(n)
        ctx.set_tensor_address(n, addr_in if mode == trt.TensorIOMode.INPUT else addr_out)
    return d_in, d_out


def run_once(ctx, cu, d_in, d_out, x, ncls):
    cu.h2d(d_in, x)
    ctx.execute_async_v3(0)
    cu.sync()
    out = np.empty((1, ncls), dtype=np.float32)
    cu.d2h(out, d_out)
    return out


def measure_latency(ctx, cu, d_in, d_out, x, ncls, iters=200, warmup=30):
    for _ in range(warmup):
        run_once(ctx, cu, d_in, d_out, x, ncls)
    evs = [(cu.event(), cu.event()) for _ in range(iters)]
    for a, b in evs:
        cu.record(a)
        run_once(ctx, cu, d_in, d_out, x, ncls)
        cu.record(b)
    ms = np.array([cu.elapsed(a, b) for a, b in evs])
    for a, b in evs:
        cu.rt.cudaEventDestroy(a)
        cu.rt.cudaEventDestroy(b)
    return {
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
        "mean_ms": float(ms.mean()),
        "fps": float(1000.0 / ms.mean()),
    }


def accuracy(ctx, cu, d_in, d_out, x, y, ncls):
    preds = np.zeros(len(x), dtype=np.int64)
    for i in range(len(x)):
        out = run_once(ctx, cu, d_in, d_out, x[i:i + 1], ncls)
        preds[i] = int(out[0].argmax())
    return {"acc": float((preds == y).mean()), "n": int(len(x))}


# ---------------------------------------------------------------- power
def sample_tegrastats(seconds, out_list):
    try:
        proc = subprocess.run(["timeout", str(int(seconds)), "tegrastats", "--interval", "200"],
                              capture_output=True, text=True, timeout=seconds + 20)
        out_list.extend(proc.stdout.splitlines())
    except Exception as exc:  # noqa: BLE001
        out_list.append(f"ERROR {exc!r}")


def parse_tegrastats(lines):
    import re

    power, temp, gr3d = [], [], []
    for ln in lines:
        m = re.search(r"VDD_IN\s+(\d+)mW", ln)
        if m:
            power.append(float(m.group(1)))
        m = re.search(r"tj@(\d+(?:\.\d+)?)C", ln)
        if m:
            temp.append(float(m.group(1)))
        m = re.search(r"GR3D_FREQ\s+(\d+)%", ln)
        if m:
            gr3d.append(float(m.group(1)))
    return {"power_mw_mean": float(np.mean(power)) if power else None,
            "power_mw_max": float(np.max(power)) if power else None,
            "temp_c_mean": float(np.mean(temp)) if temp else None,
            "temp_c_max": float(np.max(temp)) if temp else None,
            "gr3d_pct_mean": float(np.mean(gr3d)) if gr3d else None,
            "samples": len(lines)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--test-npz", required=True)
    ap.add_argument("--val-npz", required=True)
    ap.add_argument("--n-classes", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--precisions", default="fp32,fp16,int8")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--sustain-sec", type=int, default=60)
    ap.add_argument("--workspace-mb", type=int, default=256)
    ap.add_argument("--calib-batch", type=int, default=8)
    args = ap.parse_args()

    cu = Cudart()
    test = np.load(args.test_npz)
    val = np.load(args.val_npz)
    x, y = test["x"], test["y"]
    xcal = val["x"]
    print(f"test n={len(x)} val n={len(xcal)} ncls={args.n_classes}", flush=True)

    results = {}
    for prec in [p.strip() for p in args.precisions.split(",") if p.strip()]:
        try:
            engine, meta = build_engine(args.onnx, prec, xcal,
                                        os.path.splitext(args.onnx)[0] + f"_{prec}.calib",
                                        workspace=args.workspace_mb * 1024 * 1024,
                                        calib_batch=args.calib_batch)
            ctx = engine.create_execution_context()
            d_in, d_out = io_setup(engine, ctx, cu, (1, 3, 28, 28), args.n_classes)
            lat = measure_latency(ctx, cu, d_in, d_out, x[0:1], args.n_classes, iters=args.iters)
            acc = accuracy(ctx, cu, d_in, d_out, x, y, args.n_classes)

            lines = []
            th = threading.Thread(target=sample_tegrastats, args=(args.sustain_sec, lines))
            th.start()
            t_end = time.time() + args.sustain_sec
            n = 0
            while time.time() < t_end:
                run_once(ctx, cu, d_in, d_out, x[n % len(x):n % len(x) + 1], args.n_classes)
                n += 1
            th.join()
            pw = parse_tegrastats(lines)
            pw["sustained_infers"] = n
            pw["sustained_ips"] = n / max(args.sustain_sec, 1)

            results[prec] = {**meta, **lat, **acc, "power": pw}
            print(f"  {prec}: p50={lat['p50_ms']:.4f} p95={lat['p95_ms']:.4f} acc={acc['acc']:.4f} "
                  f"power={pw['power_mw_mean']} mW temp={pw['temp_c_max']} C", flush=True)
            cu.free(d_in)
            cu.free(d_out)
        except Exception as exc:  # noqa: BLE001
            results[prec] = {"error": repr(exc)}
            print(f"  {prec}: FAILED {exc!r}", flush=True)

    out = {"onnx": args.onnx, "trt": trt.__version__, "n_classes": args.n_classes,
           "test_n": int(len(x)), "results": results}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
