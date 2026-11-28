"""在 Orin 上构建并测量显式 QDQ 的 INT8 引擎（无需 calibrator）。"""
import argparse
import json
import os
import time

import numpy as np

import tensorrt as trt

from orin_measure import Cudart


def build_qdq(onnx_path, workspace=256 << 20):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace)
    cfg.set_flag(trt.BuilderFlag.INT8)   # QDQ 自带 scale，无需 calibrator
    t0 = time.time()
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise RuntimeError("build returned None")
    return trt.Runtime(logger).deserialize_cuda_engine(bytes(plan)), plan.nbytes, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--raw-npz", required=True)
    ap.add_argument("--n-classes", type=int, required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cu = Cudart()
    d = np.load(args.raw_npz)
    x_u8, y, mu, sd = d["x"], d["y"], float(d["mu"]), float(d["sd"])
    imgs = ((x_u8.astype(np.float32) / 255.0 - mu) / sd).transpose(0, 3, 1, 2)

    try:
        engine, nbytes, build_s = build_qdq(args.onnx)
        ctx = engine.create_execution_context()
        d_in = cu.malloc(3 * 28 * 28 * 4)
        d_out = cu.malloc(args.n_classes * 4)
        for i in range(engine.num_io_tensors):
            nm = engine.get_tensor_name(i)
            mode = engine.get_tensor_mode(nm)
            ctx.set_tensor_address(nm, int(d_in.value) if mode == trt.TensorIOMode.INPUT else int(d_out.value))

        out = np.empty((1, args.n_classes), np.float32)
        preds = []
        lat = []
        for i in range(min(args.n, len(imgs))):
            buf = np.ascontiguousarray(imgs[i:i + 1], dtype=np.float32)
            t0 = time.perf_counter()
            cu.h2d(d_in, buf)
            ctx.execute_async_v3(0)
            cu.sync()
            cu.d2h(out, d_out)
            lat.append((time.perf_counter() - t0) * 1000)
            preds.append(int(out[0].argmax()))
        lat = np.array(lat)
        acc = float((np.array(preds) == y[:len(preds)]).mean())
        res = {"status": "OK", "acc": acc, "bytes": nbytes, "build_s": round(build_s, 2),
               "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
               "n": int(len(lat))}
        print(f"QDQ INT8 OK: acc={acc:.4f} p50={res['p50_ms']:.3f}ms "
              f"engine={nbytes/1e6:.1f}MB build={build_s:.1f}s", flush=True)
    except Exception as exc:  # noqa: BLE001
        res = {"status": "FAILED", "error": repr(exc)}
        print("QDQ INT8 FAILED:", repr(exc), flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"onnx": args.onnx, "trt": trt.__version__, "result": res},
                  fh, ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
