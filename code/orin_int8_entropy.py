"""R3.4：在 Orin 上尝试用 Entropy 校准器构建 INT8 引擎（legacy MinMax 会崩）。

若 Entropy 也失败，则如实记录为环境限制（JP6.2 / TRT 10.3 legacy calibrator 不可用），
并给出"需要显式 Q/DQ"的结论。
"""
import json
import os
import sys

import numpy as np

import tensorrt as trt

print("TRT", trt.__version__)
print("calibrators:", [m for m in dir(trt) if "Calibrator" in m], flush=True)

ONNX = "models30/pathmnist_r18_s0_i28_e30_dense.onnx"
RAW = "raw/pathmnist_raw.npz"
NCLS = 9
OUT = "int8_entropy_pathmnist.json"

d = np.load(RAW)
x_u8, y, mu, sd = d["x"], d["y"], float(d["mu"]), float(d["sd"])
cal = ((x_u8[:256].astype(np.float32) / 255.0 - mu) / sd).transpose(0, 3, 1, 2)
test = ((x_u8[:300].astype(np.float32) / 255.0 - mu) / sd).transpose(0, 3, 1, 2)


class Entropy(trt.IInt8EntropyCalibrator2):
    def __init__(self, imgs, cache, batch=8):
        trt.IInt8EntropyCalibrator2.__init__(self)
        self.imgs = np.ascontiguousarray(imgs, dtype=np.float32)
        self.cache = cache
        self.batch = batch
        self.idx = 0

    def get_batch_size(self):
        return self.batch

    def get_batch(self, names):
        if self.idx + self.batch > len(self.imgs):
            return None
        chunk = self.imgs[self.idx:self.idx + self.batch]
        self.idx += self.batch
        return [int(chunk.ctypes.data)]

    def read_calibration_cache(self):
        return open(self.cache, "rb").read() if os.path.exists(self.cache) else None

    def write_calibration_cache(self, cache):
        with open(self.cache, "wb") as fh:
            fh.write(cache)


result = {}
try:
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    with open(ONNX, "rb") as fh:
        if not parser.parse(fh.read()):
            raise RuntimeError("onnx parse failed")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 << 20)
    cfg.set_flag(trt.BuilderFlag.INT8)
    cfg.int8_calibrator = Entropy(cal, "entropy.calib")
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise RuntimeError("build returned None")
    engine = trt.Runtime(logger).deserialize_cuda_engine(bytes(plan))

    import ctypes
    rt = ctypes.CDLL("libcudart.so")
    rt.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    rt.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

    ctx = engine.create_execution_context()
    d_in, d_out = ctypes.c_void_p(), ctypes.c_void_p()
    rt.cudaMalloc(ctypes.byref(d_in), 3 * 28 * 28 * 4)
    rt.cudaMalloc(ctypes.byref(d_out), NCLS * 4)
    for i in range(engine.num_io_tensors):
        n = engine.get_tensor_name(i)
        mode = engine.get_tensor_mode(n)
        ctx.set_tensor_address(n, int(d_in.value) if mode == trt.TensorIOMode.INPUT else int(d_out.value))

    out = np.empty((1, NCLS), np.float32)
    preds = []
    for i in range(len(test)):
        buf = np.ascontiguousarray(test[i:i + 1], dtype=np.float32)
        rt.cudaMemcpy(d_in, buf.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(buf.nbytes), 1)
        ctx.execute_async_v3(0)
        rt.cudaDeviceSynchronize()
        rt.cudaMemcpy(out.ctypes.data_as(ctypes.c_void_p), d_out, ctypes.c_size_t(out.nbytes), 2)
        preds.append(int(out[0].argmax()))
    acc = float((np.array(preds) == y[:len(preds)]).mean())
    result = {"status": "OK", "acc": acc, "bytes": plan.nbytes}
    print("ENTROPY INT8 OK acc=", acc, "bytes=", plan.nbytes, flush=True)
except Exception as exc:  # noqa: BLE001
    result = {"status": "FAILED", "error": repr(exc)}
    print("ENTROPY INT8 FAILED:", repr(exc), flush=True)

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump({"trt": trt.__version__, "result": result}, fh, ensure_ascii=False, indent=1)
print("wrote", OUT)
