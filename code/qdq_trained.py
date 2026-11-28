"""Redo the Q/DQ control on the TRAINED ViT export, and verify accuracy first.

The previous run used checkpoints/bloodmnist_vit_s0_i28_e30_b1.onnx, whose FP32 accuracy on the test
split is ~11-31% under every preprocessing variant: it is not the model the paper reports. This script
uses the train-normalised export (…_tn_dense.onnx), confirms its accuracy, then rebuilds the Q/DQ arm.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "code")
from qdq_and_medical import build, infer, latency  # noqa: E402
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static  # noqa: E402
from onnxruntime.quantization.shape_inference import quant_pre_process  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ONNX = "checkpoints/bloodmnist_vit_s0_i28_e30_tn_dense.onnx"
OUT = "experiments/qdq_control"


def data():
    import medmnist
    tr = medmnist.BloodMNIST(split="train", size=28, download=False)
    va = medmnist.BloodMNIST(split="val", size=28, download=False)
    te = medmnist.BloodMNIST(split="test", size=28, download=False)
    # the training pipeline normalises with SCALAR train statistics (see deploy_sweep.load)
    tr_nchw = np.transpose(tr.imgs.astype(np.float32) / 255.0, (0, 3, 1, 2))
    mu, sd = float(tr_nchw.mean()), float(tr_nchw.std()) + 1e-6

    def prep(a):
        a = np.transpose(a.astype(np.float32) / 255.0, (0, 3, 1, 2))
        return ((a - mu) / sd).astype(np.float32)

    y = te.labels.reshape(len(te.labels), -1)[:, 0].astype(np.int64)
    return prep(tr.imgs[:512]), prep(va.imgs), prep(te.imgs), y


def strip_bias_qdq(path):
    import onnx
    from onnx import numpy_helper
    m = onnx.load(path)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    n = 0
    for node in [x for x in g.node if x.op_type == "DequantizeLinear"
                 and ("bias" in x.name.lower() or x.output[0].lower().endswith(".bias"))]:
        try:
            q = numpy_helper.to_array(inits[node.input[0]])
            s = numpy_helper.to_array(inits[node.input[1]]).astype(np.float32)
            z = (numpy_helper.to_array(inits[node.input[2]]).astype(np.int32)
                 if len(node.input) > 2 and node.input[2] in inits else 0)
            g.initializer.append(numpy_helper.from_array(((q.astype(np.int32) - z) * s).astype(np.float32),
                                                        node.output[0]))
            g.node.remove(node)
            n += 1
        except Exception:  # noqa: BLE001
            pass
    onnx.save(m, path)
    return n


def normalize_zp(path):
    import onnx
    from onnx import TensorProto, numpy_helper
    m = onnx.load(path)
    inits = {i.name: i for i in m.graph.initializer}
    fixed = 0
    for node in m.graph.node:
        if node.op_type != "DequantizeLinear" or len(node.input) < 3:
            continue
        zp = inits.get(node.input[2])
        if zp is None or zp.data_type == TensorProto.INT8:
            continue
        a = numpy_helper.to_array(zp)
        if np.all(a == 0):
            zp.CopyFrom(numpy_helper.from_array(np.zeros(a.shape, np.int8), zp.name))
            fixed += 1
    onnx.save(m, path)
    return fixed


def make_qdq(src, dst, calib):
    class R(CalibrationDataReader):
        def __init__(self, d):
            self.it = iter([{"input": x[None, ...]} for x in d])

        def get_next(self):
            return next(self.it, None)

    pre = dst.replace(".onnx", "_pre.onnx")
    quant_pre_process(src, pre, skip_symbolic_shape=True)
    quantize_static(pre, dst, R(calib), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    per_channel=False, reduce_range=False,
                    op_types_to_quantize=["Conv", "MatMul"],
                    extra_options={"WeightSymmetric": True, "ActivationSymmetric": True})
    strip_bias_qdq(dst)
    normalize_zp(dst)


def main():
    xtr, xva, xte, y = data()
    res = {}
    e32, b32 = build(ONNX, "fp32")
    if e32 is None:
        print("fp32 build failed:", b32)
        return
    p32, _ = infer(e32, xte[:800], 8)
    acc32 = float(100 * (p32 == y[:800]).mean())
    print(f"trained ViT FP32 accuracy on 800 test images: {acc32:.2f}%")
    res["fp32_accuracy_pct"] = round(acc32, 2)

    if acc32 < 60:
        print("accuracy still implausible; aborting QDQ arm")
        json.dump(res, open(os.path.join(OUT, "qdq_trained.json"), "w"), indent=1)
        return

    dst = os.path.join(OUT, "vit_tn_qdq_int8.onnx")
    make_qdq(ONNX, dst, xtr)
    e8, b8 = build(dst, "int8")
    if e8 is None:
        print("qdq build failed:", b8)
        res["qdq_error"] = b8
    else:
        p8, l8 = infer(e8, xte[:800], 8)
        _, l32 = infer(e32, xte[:800], 8)
        res.update({
            "engine_fp32_bytes": b32,
            "engine_qdq_bytes": b8,
            "ratio": round(b8 / b32, 4),
            "max_abs_logit_delta": float(np.abs(l32 - l8).max()),
            "argmax_agreement_pct": float(100 * (p32 == p8).mean()),
            "accuracy_fp32_pct": round(acc32, 2),
            "accuracy_qdq_pct": round(float(100 * (p8 == y[:800]).mean()), 2),
            "latency_fp32": latency(e32, 8),
            "latency_qdq": latency(e8, 8),
        })
        print(json.dumps({k: v for k, v in res.items() if k != "latency_fp32"}, indent=1)[:800])

    json.dump(res, open(os.path.join(OUT, "qdq_trained.json"), "w"), indent=1)
    print("wrote", os.path.join(OUT, "qdq_trained.json"))


if __name__ == "__main__":
    main()
