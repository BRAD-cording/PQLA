"""batch × 架构 × 精度：验证 "INT8 符号由架构决定" 是否只在 batch=1 成立。

对同一 checkpoint 导出 batch=1/8/32 的静态 ONNX，分别构建 FP32/FP16/INT8 引擎，
测 per-inference 与 per-sample 延迟。
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

import tensorrt as trt

from deploy_sweep import build_arch, build_engine, load_data


def export_batch(model, path, img, batch):
    dummy = torch.randn(batch, 3, img, img, device=next(model.parameters()).device)
    torch.onnx.export(model, dummy, path, opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["output"])
    return path


def bench_batch(engine, img, ncls, batch, iters=200, warmup=50):
    ctx = engine.create_execution_context()
    inp = torch.randn(batch, 3, img, img, device="cuda").contiguous()
    out = torch.empty(batch, ncls, device="cuda").contiguous()
    for i in range(engine.num_io_tensors):
        n = engine.get_tensor_name(i)
        mode = engine.get_tensor_mode(n)
        ctx.set_tensor_address(n, inp.data_ptr() if mode == trt.TensorIOMode.INPUT else out.data_ptr())
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    with torch.cuda.stream(stream):
        for i in range(iters):
            s[i].record(stream)
            ctx.execute_async_v3(stream.cuda_stream)
            e[i].record(stream)
    stream.synchronize()
    ms = np.array([a.elapsed_time(b) for a, b in zip(s, e)])
    p50 = float(np.percentile(ms, 50))
    return {"batch": batch, "p50_ms": p50, "ms_per_sample": p50 / batch,
            "samples_per_s": batch * 1000.0 / p50}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--img", type=int, default=28)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--precisions", default="fp32,fp16,int8")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if ":" in args.device:
        torch.cuda.set_device(int(args.device.split(":")[1]))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    tag = f"{args.data}_{args.arch}_s{args.seed}_i{args.img}_e{args.epochs}"
    ckpt = os.path.join(args.ckpt_dir, tag + ".pt")
    blob = torch.load(ckpt, map_location=args.device)
    ncls = blob["ncls"]
    model = build_arch(args.arch, ncls, args.img).to(args.device)
    model.load_state_dict(blob["state_dict"])
    model.eval()

    data, _ = load_data(args.data, args.img)
    xcal = data["val"][0][:512].contiguous()

    batches = [int(b) for b in args.batches.split(",")]
    precs = [p.strip() for p in args.precisions.split(",") if p.strip()]

    matrix = []
    for b in batches:
        onnx_path = os.path.join(args.ckpt_dir, f"{tag}_b{b}.onnx")
        export_batch(model, onnx_path, args.img, b)
        for prec in precs:
            try:
                engine, meta = build_engine(
                    onnx_path, prec, args.img, ncls, calib=xcal,
                    cache=os.path.join(args.ckpt_dir, f"{tag}_b{b}_{prec}.calib"))
                lat = bench_batch(engine, args.img, ncls, b)
                lat.update({"prec": prec, **meta})
                matrix.append(lat)
                print(f"  b={b:2d} {prec:4s}: p50={lat['p50_ms']:.4f}ms "
                      f"per_sample={lat['ms_per_sample']:.4f}ms", flush=True)
            except Exception as exc:  # noqa: BLE001
                matrix.append({"batch": b, "prec": prec, "error": repr(exc)})
                print(f"  b={b} {prec}: FAILED {exc!r}", flush=True)

    out = {"data": args.data, "arch": args.arch, "img": args.img, "seed": args.seed,
           "n_classes": ncls, "matrix": matrix}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
