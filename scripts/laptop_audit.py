"""Portable INT8 audit for a single machine (no torch required).

    pip install tensorrt-cu12<11 numpy
    python laptop_audit.py --onnx model_a.onnx model_b.onnx

Reports FP32 / INT8 engine bytes and their ratio. Ratio < 0.9 => INT8 actually applied.
Only ONNX + TensorRT are needed; random calibration data is fine because engine size does
not depend on weight values.
"""
import argparse
import ctypes
import glob
import json
import os
import site
import sys

import numpy as np
import tensorrt as trt

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LOGGER = trt.Logger(trt.Logger.ERROR)


def load_cudart():
    """PATH first, then the DLLs shipped inside site-packages/nvidia/*/bin."""
    for name in ("libcudart.so", "libcudart.so.12", "cudart64_12.dll", "cudart64_13.dll",
                 "cudart64_110.dll"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    roots = list(site.getsitepackages())
    try:
        roots.append(site.getusersitepackages())
    except Exception:  # noqa: BLE001
        pass
    for root in roots:
        for pat in ("nvidia/**/cudart64*.dll", "**/cudart64*.dll"):
            for dll in glob.glob(os.path.join(root, pat), recursive=True):
                try:
                    if hasattr(os, "add_dll_directory"):
                        os.add_dll_directory(os.path.dirname(dll))
                    return ctypes.CDLL(dll)
                except OSError:
                    continue
    return None


LIBCUDART = load_cudart()


class CudaCalibrator(trt.IInt8MinMaxCalibrator):
    def __init__(self, batches, cache_path):
        super().__init__()
        if LIBCUDART is None:
            raise RuntimeError("libcudart not found")
        self.batches = batches
        self.cache_path = cache_path
        self.i = 0
        self.nbytes = int(batches[0].nbytes)
        self.ptr = ctypes.c_void_p()
        rc = LIBCUDART.cudaMalloc(ctypes.byref(self.ptr), ctypes.c_size_t(self.nbytes))
        if rc != 0:
            raise RuntimeError(f"cudaMalloc failed rc={rc}")

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        if self.i >= len(self.batches):
            return None
        arr = np.ascontiguousarray(self.batches[self.i])
        LIBCUDART.cudaMemcpy(self.ptr, arr.ctypes.data_as(ctypes.c_void_p),
                             ctypes.c_size_t(self.nbytes), 1)  # H2D
        self.i += 1
        return [int(self.ptr.value)]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "rb") as fh:
                return fh.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_path, "wb") as fh:
            fh.write(bytes(cache))


def build(onnx_path, prec, calib, tag, workspace_mb=1024):
    builder = trt.Builder(LOGGER)
    net = builder.create_network()
    parser = trt.OnnxParser(net, LOGGER)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            raise RuntimeError("onnx parse failed: " + onnx_path)
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)
    if prec == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    elif prec == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        cfg.int8_calibrator = CudaCalibrator(calib, os.path.join(os.getcwd(), f"{tag}.calib"))
    plan = builder.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError("build returned None: " + onnx_path)
    return plan.nbytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", nargs="+", required=True)
    ap.add_argument("--img", type=int, default=28)
    ap.add_argument("--out", default="laptop_audit.json")
    ap.add_argument("--workspace-mb", type=int, default=1024)
    args = ap.parse_args()

    calib = np.random.default_rng(0).standard_normal(
        (32, 3, args.img, args.img)).astype(np.float32)

    print(f"TensorRT {trt.__version__}")
    print(f"cudart: {'loaded' if LIBCUDART is not None else 'MISSING'}")
    results = []
    for onnx in args.onnx:
        name = os.path.basename(onnx).replace(".onnx", "")
        try:
            f32 = build(onnx, "fp32", calib, f"{name}_fp32", args.workspace_mb)
            i8 = build(onnx, "int8", calib, f"{name}_int8", args.workspace_mb)
            ratio = i8 / f32
            verdict = "APPLIED" if ratio < 0.9 else "NO-OP"
            results.append({"model": name, "fp32_bytes": f32, "int8_bytes": i8,
                            "ratio": ratio, "verdict": verdict})
            print(f"[{name:34s}] FP32 {f32/1e6:7.2f} MB  INT8 {i8/1e6:7.2f} MB  "
                  f"ratio={ratio:.3f}  {verdict}")
        except Exception as exc:  # noqa: BLE001
            results.append({"model": name, "error": str(exc)[:160]})
            print(f"[{name:34s}] ERROR {str(exc)[:110]}")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"trt_version": trt.__version__, "results": results}, fh,
                  ensure_ascii=False, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
