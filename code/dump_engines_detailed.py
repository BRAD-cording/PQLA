"""导出带 DETAILED 逐层信息的引擎（供 polygraphy 读每层 precision）。

回应审稿人 F2：不能只凭体积比推断“未量化”，要拿逐层精度证据。
"""
import os
import sys

import numpy as np
import tensorrt as trt

sys.path.insert(0, "/home/ubuntu/pqqp-overlap/code")
sys.path.insert(0, os.path.dirname(__file__))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from deploy_sweep import MinMaxCalibrator, load_data  # noqa: E402

OUT = "/home/ubuntu/pqqp-overlap/experiments/verify/engines_detailed"
os.makedirs(OUT, exist_ok=True)
TRT_LOGGER = trt.Logger(trt.Logger.ERROR)


def build_detailed(onnx_path, prec, ncls, calib=None, cache=None):
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network()
    parser = trt.OnnxParser(network, TRT_LOGGER)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            raise RuntimeError("onnx parse failed")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if prec == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    elif prec == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        if calib is not None:
            cfg.int8_calibrator = MinMaxCalibrator(calib, cache)
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise RuntimeError("build returned None")
    return bytes(plan)


def get_calib(data, img=28, n=512):
    d, _ = load_data(data, img)
    x = d["val"][0][:n]
    x = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    return x.astype(np.float32)


for data, arch, ncls in [("pathmnist", "vit", 9), ("pathmnist", "r18", 9)]:
    onnx = f"checkpoints/{data}_{arch}_s0_i28_e30_tn_dense.onnx"
    calib = get_calib(data)
    for prec in ("fp32", "int8"):
        blob = build_detailed(onnx, prec, ncls,
                              calib=calib if prec == "int8" else None,
                              cache=f"/tmp/det_{data}_{arch}_{prec}.calib")
        path = os.path.join(OUT, f"{data}_{arch}_{prec}.engine")
        with open(path, "wb") as fh:
            fh.write(blob)
        print(f"[saved] {path}  {len(blob)/1e6:.2f} MB")
