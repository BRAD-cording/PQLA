"""在 TRT 10.3 下于同一张 4090 重建引擎，比较 INT8/FP32 体积比。

不依赖 torch：用 ctypes 调 libcudart 分配设备内存做校准。
目的：把「设备」与「运行时版本」解耦（审稿人 F3）。
"""
import ctypes
import json
import os
import sys

import numpy as np
import tensorrt as trt

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CUDA = ctypes.CDLL("libcudart.so")
LOGGER = trt.Logger(trt.Logger.ERROR)
CACHE = "/tmp/calib103"


class CudaCalibrator(trt.IInt8MinMaxCalibrator):
    def __init__(self, data, cache_path):
        super().__init__()
        self.data = data
        self.cache_path = cache_path
        self.i = 0
        self.ptr = ctypes.c_void_p()
        nbytes = data[0].nbytes
        CUDA.cudaMalloc(ctypes.byref(self.ptr), ctypes.c_size_t(nbytes))
        self.nbytes = nbytes
        self.cache = None

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        if self.i >= len(self.data):
            return None
        arr = np.ascontiguousarray(self.data[self.i])
        CUDA.cudaMemcpy(self.ptr, arr.ctypes.data_as(ctypes.c_void_p),
                        ctypes.c_size_t(self.nbytes), 1)  # cudaMemcpyHostToDevice=1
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


def build(onnx_path, prec, calib, tag):
    builder = trt.Builder(LOGGER)
    net = builder.create_network()
    parser = trt.OnnxParser(net, LOGGER)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            raise RuntimeError("onnx parse failed")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if prec == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    elif prec == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        cfg.int8_calibrator = CudaCalibrator(calib, f"{CACHE}_{tag}.bin")
    plan = builder.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError("build failed")
    return plan.nbytes


rng = np.random.default_rng(0)
calib = rng.standard_normal((32, 3, 28, 28)).astype(np.float32)

JOBS = [("pathmnist_vit", "checkpoints/pathmnist_vit_s0_i28_e30_tn_dense.onnx"),
        ("pathmnist_r18", "checkpoints/pathmnist_r18_s0_i28_e30_tn_dense.onnx")]

out = {"trt_version": trt.__version__, "results": []}
for name, onnx in JOBS:
    if not os.path.exists(onnx):
        print(f"[skip] {onnx} missing")
        continue
    f32 = build(onnx, "fp32", calib, f"{name}_fp32")
    i8 = build(onnx, "int8", calib, f"{name}_int8")
    ratio = i8 / f32
    out["results"].append({"model": name, "fp32_bytes": f32, "int8_bytes": i8, "ratio": ratio})
    print(f"[TRT {trt.__version__}] {name}: FP32 {f32/1e6:.2f}MB -> INT8 {i8/1e6:.2f}MB "
          f"ratio={ratio:.3f} {'APPLIED' if ratio < 0.9 else 'NO-OP'}")

with open("experiments/verify/trt103_ratio.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print("wrote experiments/verify/trt103_ratio.json")
