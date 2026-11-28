"""在 4090（TRT 10.16）上构建同一 QDQ 模型，用于隔离 Orin TRT 10.3 的兼容性问题。"""
import argparse
import json
import time

import numpy as np
import torch

import tensorrt as trt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--raw-npz", required=True)
    ap.add_argument("--n-classes", type=int, required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.cuda.set_device(0)
    d = np.load(args.raw_npz)
    x_u8, y, mu, sd = d["x"], d["y"], float(d["mu"]), float(d["sd"])
    imgs = ((x_u8.astype(np.float32) / 255.0 - mu) / sd).transpose(0, 3, 1, 2)
    imgs = np.ascontiguousarray(imgs, dtype=np.float32)

    res = {"onnx": args.onnx, "trt": trt.__version__}
    try:
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network()
        parser = trt.OnnxParser(network, logger)
        with open(args.onnx, "rb") as fh:
            if not parser.parse(fh.read()):
                raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        cfg = builder.create_builder_config()
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        cfg.set_flag(trt.BuilderFlag.INT8)
        t0 = time.time()
        plan = builder.build_serialized_network(network, cfg)
        if plan is None:
            raise RuntimeError("build returned None")
        engine = trt.Runtime(logger).deserialize_cuda_engine(bytes(plan))
        ctx = engine.create_execution_context()

        inp = torch.empty(1, 3, 28, 28, device="cuda")
        out = torch.empty(1, args.n_classes, device="cuda")
        for i in range(engine.num_io_tensors):
            n = engine.get_tensor_name(i)
            mode = engine.get_tensor_mode(n)
            ctx.set_tensor_address(n, inp.data_ptr() if mode == trt.TensorIOMode.INPUT else out.data_ptr())
        stream = torch.cuda.current_stream()
        preds, lat = [], []
        for i in range(min(args.n, len(imgs))):
            inp.copy_(torch.from_numpy(imgs[i:i + 1]))
            t1 = time.perf_counter()
            ctx.execute_async_v3(stream.cuda_stream)
            stream.synchronize()
            lat.append((time.perf_counter() - t1) * 1000)
            preds.append(int(out[0, :args.n_classes].argmax().item()))
        acc = float((np.array(preds) == y[:len(preds)]).mean())
        res.update({"status": "OK", "acc": acc, "bytes": plan.nbytes,
                    "build_s": round(time.time() - t0, 2),
                    "p50_ms": float(np.percentile(lat, 50)),
                    "p95_ms": float(np.percentile(lat, 95))})
        print(f"4090 QDQ INT8 OK: acc={acc:.4f} p50={res['p50_ms']:.3f}ms "
              f"engine={plan.nbytes/1e6:.1f}MB", flush=True)
    except Exception as exc:  # noqa: BLE001
        res.update({"status": "FAILED", "error": repr(exc)})
        print("4090 QDQ INT8 FAILED:", repr(exc), flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
