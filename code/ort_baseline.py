"""R1.6：ONNX Runtime 作为第二工具链基线，与 TensorRT 对照。

对同一 ONNX 模型分别测 ONNX Runtime（CPU 与 CUDA provider，若可用）与 TensorRT 的
batch=1 延迟，回答"为什么选 TensorRT、别的栈差多少"。
"""
import argparse
import json
import os
import time

import numpy as np

import onnxruntime as ort


def bench_ort(onnx_path, x, provider, iters=200, warmup=30):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, so, providers=[provider])
    inp_name = sess.get_inputs()[0].name
    first = x[0:1]
    for _ in range(warmup):
        sess.run(None, {inp_name: first})
    lat = []
    for i in range(iters):
        buf = x[i % len(x):i % len(x) + 1]
        t0 = time.perf_counter()
        sess.run(None, {inp_name: buf})
        lat.append((time.perf_counter() - t0) * 1000)
    lat = np.array(lat)
    return {"provider": provider, "p50_ms": float(np.percentile(lat, 50)),
            "p95_ms": float(np.percentile(lat, 95)), "n": iters}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--raw-npz", required=True)
    ap.add_argument("--n-classes", type=int, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = np.load(args.raw_npz)
    x_u8, mu, sd = d["x"], float(d["mu"]), float(d["sd"])
    x = ((x_u8.astype(np.float32) / 255.0 - mu) / sd).transpose(0, 3, 1, 2)
    x = np.ascontiguousarray(x, dtype=np.float32)

    res = {"onnx": args.onnx, "ort": ort.__version__,
           "providers_available": ort.get_available_providers()}
    for prov in ("CUDAExecutionProvider", "CPUExecutionProvider"):
        if prov not in ort.get_available_providers():
            res[prov] = {"status": "unavailable"}
            continue
        try:
            r = bench_ort(args.onnx, x, prov, iters=args.n)
            r["status"] = "OK"
            res[prov] = r
            print(f"{prov}: p50={r['p50_ms']:.3f}ms p95={r['p95_ms']:.3f}ms", flush=True)
        except Exception as exc:  # noqa: BLE001
            res[prov] = {"status": "FAILED", "error": repr(exc)}
            print(f"{prov}: FAILED {exc!r}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
