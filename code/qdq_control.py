"""Decisive control experiment for the ViT INT8 result.

Two controls the reviewers demanded:
  A. explicit Q/DQ with SIGNED int8 zero-points (the earlier attempt died on UINT8)
  B. the implicit path with an ENTROPY calibrator instead of MinMax

For each: build FP32 and INT8 engines, report the size ratio, and count layer precisions.
"""
import json
import os
import sys

import numpy as np

TRT_LIB = os.environ.get("TRT_LIB", "/usr/lib/x86_64-linux-gnu")
CKPT = "checkpoints"
OUT = "experiments/qdq_control"
os.makedirs(OUT, exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def log(*a):
    print(*a, flush=True)


# ---------------- calibration data ----------------
def load_calib(n=512):
    from medmnist import BloodMNIST
    tr = BloodMNIST(split="train", size=28, download=False)
    va = BloodMNIST(split="val", size=28, download=False)
    xtr = tr.imgs.astype(np.float32) / 255.0
    mu = xtr.mean(axis=(0, 1, 2), keepdims=True)
    sd = xtr.std(axis=(0, 1, 2), keepdims=True) + 1e-6
    xv = va.imgs.astype(np.float32) / 255.0
    xv = ((xv - mu) / sd).astype(np.float32)
    return np.transpose(xv[:n], (0, 3, 1, 2))   # NCHW


# ---------------- A. explicit Q/DQ with signed int8 ----------------
def normalize_zp_dtypes(path):
    """TensorRT requires an int8 zero-point on every DequantizeLinear; ORT sometimes
    emits float/int32 zero-points for weight tensors. Cast zero-valued ones to int8."""
    import numpy as np
    import onnx
    from onnx import TensorProto, numpy_helper

    m = onnx.load(path)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    fixed = 0
    for n in g.node:
        if n.op_type != "DequantizeLinear" or len(n.input) < 3:
            continue
        zp = inits.get(n.input[2])
        if zp is None or zp.data_type == TensorProto.INT8:
            continue
        arr = numpy_helper.to_array(zp)
        if np.all(arr == 0):
            zp.CopyFrom(numpy_helper.from_array(np.zeros(arr.shape, dtype=np.int8), zp.name))
            fixed += 1
    onnx.save(m, path)
    return fixed


def strip_bias_qdq(path):
    """ORT quantizes conv/fc biases too; TensorRT only accepts float bias in QDQ graphs.

    Replace every bias DequantizeLinear with a constant holding the dequantized values.
    """
    import numpy as np
    import onnx
    from onnx import numpy_helper

    m = onnx.load(path)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    victims = [n for n in g.node
               if n.op_type == "DequantizeLinear"
               and ("bias" in n.name.lower() or n.output[0].lower().endswith(".bias"))]
    for n in victims:
        try:
            qi = numpy_helper.to_array(inits[n.input[0]])
            si = numpy_helper.to_array(inits[n.input[1]]).astype(np.float32)
            zi = (numpy_helper.to_array(inits[n.input[2]]).astype(np.int32)
                  if len(n.input) > 2 and n.input[2] in inits else 0)
            val = ((qi.astype(np.int32) - zi) * si).astype(np.float32)
            g.initializer.append(numpy_helper.from_array(val, n.output[0]))
            g.node.remove(n)
        except Exception:  # noqa: BLE001
            pass
    onnx.save(m, path)
    return len(victims)


def make_qdq(src_onnx, dst_onnx, xcal):
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,
                                          QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, data):
            self.it = iter([{"input": d[None, ...]} for d in data])

        def get_next(self):
            return next(self.it, None)

    pre = dst_onnx.replace(".onnx", "_pre.onnx")
    quant_pre_process(src_onnx, pre, skip_symbolic_shape=True)

    quantize_static(
        pre, dst_onnx, Reader(xcal),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=False,
        reduce_range=False,
        op_types_to_quantize=["Conv", "MatMul"],
        extra_options={"WeightSymmetric": True, "ActivationSymmetric": True},
    )
    strip_bias_qdq(dst_onnx)
    normalize_zp_dtypes(dst_onnx)


def check_zero_point_dtype(onnx_path):
    import onnx
    m = onnx.load(onnx_path)
    dtypes = set()
    for node in m.graph.node:
        if node.op_type == "DequantizeLinear":
            for init in m.graph.initializer:
                if init.name in node.input[1:]:
                    dtypes.add(int(init.data_type))
    # 3 = int8, 2 = uint8
    return sorted(dtypes)


# ---------------- B. entropy calibrator on the implicit path ----------------
def build_implicit(onnx_path, X, mode):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, logger)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            return None, "parse failed"

    base = (trt.IInt8EntropyCalibrator2 if mode == "entropy"
            else trt.IInt8MinMaxCalibrator)

    class Cal(base):
        def __init__(self, data, cache):
            base.__init__(self)
            self.data = np.ascontiguousarray(data, dtype=np.float32)
            self.i, self.cache, self.batch = 0, cache, 8

        def get_batch_size(self):
            return self.batch

        def get_batch(self, names):
            if self.i + self.batch > len(self.data):
                return None
            chunk = self.data[self.i:self.i + self.batch]
            self.i += self.batch
            return [int(chunk.ctypes.data)]

        def read_calibration_cache(self):
            if os.path.exists(self.cache):
                with open(self.cache, "rb") as fh:
                    return fh.read()

        def write_calibration_cache(self, cache):
            with open(self.cache, "wb") as fh:
                fh.write(cache)

    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    cfg.set_flag(trt.BuilderFlag.INT8)
    cache = os.path.join(OUT, f"{os.path.basename(onnx_path)}.{mode}.calib")
    cfg.int8_calibrator = Cal(X, cache)
    serialized = builder.build_serialized_network(net, cfg)
    if serialized is None:
        return None, "build returned None"
    eng = trt.Runtime(logger).deserialize_cuda_engine(serialized)
    return bytes(serialized), eng


def build_fp32(onnx_path):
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
    s = builder.build_serialized_network(net, cfg)
    if s is None:
        return None, "build None"
    eng = trt.Runtime(logger).deserialize_cuda_engine(s)
    return bytes(s), eng


def layer_counts(eng):
    """TensorRT 10 removed ICudaEngine.get_layer; count precisions in the inspector JSON."""
    import re

    import tensorrt as trt
    insp = eng.create_engine_inspector()
    raw = insp.get_engine_information(trt.LayerInformationFormat.JSON)
    counts = {}
    for prec in re.findall(r'"Precision"\s*:\s*"([A-Za-z0-9]+)"', raw):
        counts[prec] = counts.get(prec, 0) + 1
    if not counts:
        counts = {"no_precision_field": 0, "sample": raw[:300]}
    return counts


def main():
    xcal = load_calib(512)
    log(f"calibration tensors: {xcal.shape}")

    models = {
        "vit": f"{CKPT}/bloodmnist_vit_s0_i28_e30_b1.onnx",
        "r18": f"{CKPT}/bloodmnist_r18_s0_i28_e30_b1.onnx",
    }
    result = {}
    for name, onnx_path in models.items():
        if not os.path.exists(onnx_path):
            log(f"missing {onnx_path}")
            continue
        rec = {"onnx": onnx_path}

        fp32_s, fp32_e = build_fp32(onnx_path)
        rec["fp32_bytes"] = len(fp32_s) if fp32_s else None
        rec["fp32_layers"] = layer_counts(fp32_e) if fp32_e else None

        # A. explicit QDQ with signed int8
        qdq_path = os.path.join(OUT, f"{name}_qdq_int8.onnx")
        try:
            make_qdq(onnx_path, qdq_path, xcal)
            rec["qdq_zero_point_dtypes"] = check_zero_point_dtype(qdq_path)
            qdq_s, qdq_e = build_implicit(qdq_path, xcal, "minmax")
            if qdq_s:
                rec["qdq_engine_bytes"] = len(qdq_s)
                rec["qdq_layers"] = layer_counts(qdq_e)
                rec["qdq_ratio"] = len(qdq_s) / rec["fp32_bytes"] if rec["fp32_bytes"] else None
            else:
                rec["qdq_error"] = qdq_e
        except Exception as exc:  # noqa: BLE001
            rec["qdq_error"] = str(exc)[:300]

        # B. entropy calibrator on the implicit path
        try:
            ent_s, ent_e = build_implicit(onnx_path, xcal, "entropy")
            if ent_s:
                rec["entropy_engine_bytes"] = len(ent_s)
                rec["entropy_layers"] = layer_counts(ent_e)
                rec["entropy_ratio"] = len(ent_s) / rec["fp32_bytes"] if rec["fp32_bytes"] else None
            else:
                rec["entropy_error"] = ent_e
        except Exception as exc:  # noqa: BLE001
            rec["entropy_error"] = str(exc)[:300]

        result[name] = rec
        log(f"\n=== {name} ===")
        log(json.dumps(rec, indent=1, default=str)[:1200])

    with open(os.path.join(OUT, "qdq_control.json"), "w") as fh:
        json.dump(result, fh, indent=1, default=str)
    log(f"\nwrote {OUT}/qdq_control.json")


if __name__ == "__main__":
    main()
