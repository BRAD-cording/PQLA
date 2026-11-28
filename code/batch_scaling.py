"""Batch 缩放实验：验证 "2:4 稀疏在 batch=1 无效是因为延迟受限" 的假设。

对同一模型分别导出 batch=1/8/32 的静态引擎，比较稠密 vs 2:4 稀疏的
per-inference 与 per-sample 延迟。若稀疏收益随 batch 增大而出现，
则假设成立：小模型单样本推理是延迟受限，不是计算受限。
"""
import argparse
import json
import os

import torch

import tensorrt as trt

from deploy_measure import MinMaxCalibrator
from deploy_sparse import apply_2to4_, load_model


def make_network(builder):
    try:
        return builder.create_network()
    except TypeError:
        return builder.create_network(0)


def export_batch(model, path, batch):
    dummy = torch.randn(batch, 3, 28, 28, device=next(model.parameters()).device)
    torch.onnx.export(model, dummy, path, opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["output"])
    return path


def build(onnx_path, prec, batch, calib_images=None, cache_path=None, sparse=False):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = make_network(builder)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if prec == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    elif prec == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        cfg.int8_calibrator = MinMaxCalibrator(calib_images, cache_path)
    if sparse:
        cfg.set_flag(trt.BuilderFlag.SPARSE_WEIGHTS)
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise RuntimeError("build failed")
    return trt.Runtime(logger).deserialize_cuda_engine(bytes(plan))


def bench_batch(engine, batch, ncls, iters=300, warmup=100):
    import numpy as np
    ctx = engine.create_execution_context()
    inp = torch.randn(batch, 3, 28, 28, device="cuda").contiguous()
    out = torch.empty(batch, ncls, device="cuda").contiguous()
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    for n in names:
        mode = engine.get_tensor_mode(n)
        ctx.set_tensor_address(n, inp.data_ptr() if mode == trt.TensorIOMode.INPUT else out.data_ptr())
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    with torch.cuda.stream(stream):
        for i in range(iters):
            starts[i].record(stream)
            ctx.execute_async_v3(stream.cuda_stream)
            ends[i].record(stream)
    stream.synchronize()
    ms = np.array([s.elapsed_time(e) for s, e in zip(starts, ends)])
    p50 = float(np.percentile(ms, 50))
    return {"batch": batch, "p50_ms": p50, "ms_per_sample": p50 / batch,
            "samples_per_s": batch * 1000.0 / p50}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pathmnist")
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--precisions", default="fp32,fp16,int8")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--calib-n", type=int, default=512)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("no cuda")
    torch.cuda.set_device(0)

    batches = [int(b) for b in args.batches.split(",")]
    precs = [p.strip() for p in args.precisions.split(",") if p.strip()]

    model, data, ncls, _ = load_model(args.data, args.arch, args.seed, args.ckpt_dir, "cuda:0")
    xcal = data["val"][0][: args.calib_n].contiguous()

    out = {"data": args.data, "arch": args.arch, "n_classes": ncls, "matrix": []}
    for variant in ("dense", "s24"):
        m = load_model(args.data, args.arch, args.seed, args.ckpt_dir, "cuda:0")[0]
        if variant == "s24":
            for mod in m.modules():
                if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)):
                    apply_2to4_(mod)
        for b in batches:
            onnx_path = os.path.join(args.ckpt_dir, f"{args.data}_{args.arch}_s{args.seed}_{variant}_b{b}.onnx")
            export_batch(m, onnx_path, b)
            for prec in precs:
                try:
                    eng = build(onnx_path, prec, b, xcal,
                                os.path.join(args.ckpt_dir, f"{args.data}_{variant}_{prec}_b{b}.calib"),
                                sparse=(variant == "s24"))
                    res = bench_batch(eng, b, ncls)
                    res.update({"variant": variant, "prec": prec})
                    out["matrix"].append(res)
                    print(f"{variant:5s} {prec:4s} b={b:2d}: p50={res['p50_ms']:.4f}ms "
                          f"per_sample={res['ms_per_sample']:.4f}ms thr={res['samples_per_s']:.0f}/s", flush=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"{variant} {prec} b={b}: FAILED {exc!r}", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
