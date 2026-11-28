"""部署测量：训练 -> 保存权重 -> 导出 ONNX -> 构建 TRT 引擎 -> 延迟/精度实测。

训练超参与 medmnist_order_scan.py 完全一致（AdamW lr=1e-3 wd=5e-2, cosine, batch128），
以保证被测模型与既有 42 个 run 同分布。压缩不在此脚本内做——这里测的是
"精度阶梯"（FP32 / FP16 / INT8-PTQ）在真实 TensorRT kernel 上的表现。
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

import tensorrt as trt

from medmnist_order_scan import build_model, evaluate, load_data


# ---------------------------------------------------------------- training
def train_model(data, ncls, arch, seed, epochs, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = build_model(arch, ncls).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-2)
    xtr, ytr = data["train"]
    steps = max(1, len(xtr) // 128)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 128):
            idx = perm[i:i + 128]
            xb, yb = xtr[idx].to(device), ytr[idx].to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if (ep + 1) % 5 == 0:
            val = evaluate(model, *data["val"], device)
            print(f"  ep{ep+1} val_acc={val['acc']:.4f} val_f1={val['macro_f1']:.4f}", flush=True)
    model.eval()
    return model


# ---------------------------------------------------------------- onnx
def export_onnx(model, path):
    dev = next(model.parameters()).device
    dummy = torch.randn(1, 3, 28, 28, device=dev)
    torch.onnx.export(
        model, dummy, path, opset_version=17, dynamo=False,
        input_names=["input"], output_names=["output"],
    )
    return path


# ---------------------------------------------------------------- int8 calib
class MinMaxCalibrator(trt.IInt8MinMaxCalibrator):
    def __init__(self, images, cache_path, batch=8):
        trt.IInt8MinMaxCalibrator.__init__(self)
        if torch.is_tensor(images):
            images = images.detach().cpu().numpy()
        self.images = np.ascontiguousarray(images, dtype=np.float32)
        self.cache_path = cache_path
        self.batch = batch
        self.idx = 0

    def get_batch_size(self):
        return self.batch

    def get_batch(self, names):
        if self.idx + self.batch > len(self.images):
            return None
        chunk = self.images[self.idx:self.idx + self.batch]
        self.idx += self.batch
        return [int(chunk.ctypes.data)]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "rb") as fh:
                return fh.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_path, "wb") as fh:
            fh.write(cache)


# ---------------------------------------------------------------- build
def build_engine(onnx_path, prec, calib_images=None, cache_path=None, workspace=1 << 30, sparse=False):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("; ".join(errs))

    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace)
    if prec == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    elif prec == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        cfg.int8_calibrator = MinMaxCalibrator(calib_images, cache_path)
    if sparse:
        cfg.set_flag(trt.BuilderFlag.SPARSE_WEIGHTS)

    t0 = time.time()
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise RuntimeError(f"engine build failed: {prec}")
    build_s = round(time.time() - t0, 2)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(bytes(plan))
    return engine, {"bytes": plan.nbytes, "build_s": build_s}


# ---------------------------------------------------------------- run
def _bind(engine, ctx, inp, out):
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    for n in names:
        mode = engine.get_tensor_mode(n)
        ctx.set_tensor_address(n, inp.data_ptr() if mode == trt.TensorIOMode.INPUT else out.data_ptr())
    return names


def bench(engine, iters=1000, warmup=200, ncls=100):
    ctx = engine.create_execution_context()
    inp = torch.randn(1, 3, 28, 28, device="cuda").contiguous()
    out = torch.empty(1, ncls, device="cuda").contiguous()
    _bind(engine, ctx, inp, out)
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
    return {
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
        "mean_ms": float(ms.mean()),
        "fps": float(1000.0 / ms.mean()),
        "n_iters": iters,
    }


def accuracy_of_engine(engine, x, y, ncls=100):
    ctx = engine.create_execution_context()
    inp = torch.empty(1, 3, 28, 28, device="cuda").contiguous()
    out = torch.empty(1, ncls, device="cuda").contiguous()
    _bind(engine, ctx, inp, out)
    n = len(x)
    preds = np.zeros(n, dtype=np.int64)
    for i in range(n):
        inp.copy_(x[i:i + 1])
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.current_stream().synchronize()
        preds[i] = int(out[0, : int(y.max()) + 1].argmax().item())
    yt = y.cpu().numpy() if torch.is_tensor(y) else y
    acc = float((preds == yt).mean())
    return {"acc": acc, "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--precisions", default="fp32,fp16,int8")
    ap.add_argument("--calib-n", type=int, default=512)
    args = ap.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    if ":" in args.device:
        torch.cuda.set_device(int(args.device.split(":")[1]))
    print(f"[dev] current cuda device = {torch.cuda.current_device()}", flush=True)

    data, ncls = load_data(args.data)
    print(f"[{args.data}/{args.arch}/s{args.seed}] training {args.epochs} ep", flush=True)
    model = train_model(data, ncls, args.arch, args.seed, args.epochs, args.device)
    base = evaluate(model, *data["test"], args.device)
    print("BASE", base, flush=True)

    tag = f"{args.data}_{args.arch}_s{args.seed}"
    ckpt = os.path.join(args.ckpt_dir, tag + ".pt")
    torch.save({"state_dict": model.state_dict(), "data": args.data, "arch": args.arch,
                "seed": args.seed, "n_classes": ncls, "base": base}, ckpt)

    onnx_path = os.path.join(args.ckpt_dir, tag + ".onnx")
    export_onnx(model, onnx_path)
    print("exported", onnx_path, flush=True)

    xcal = data["val"][0][: args.calib_n].contiguous()
    results = {}
    for prec in [p.strip() for p in args.precisions.split(",") if p.strip()]:
        cache = os.path.join(args.ckpt_dir, f"{tag}_{prec}.calib")
        try:
            engine, meta = build_engine(onnx_path, prec, xcal, cache)
            lat = bench(engine, ncls=ncls)
            acc = accuracy_of_engine(engine, *data["test"], ncls=ncls)
            results[prec] = {**meta, **lat, **acc}
            print(f"  {prec}: p50={lat['p50_ms']:.4f}ms p95={lat['p95_ms']:.4f}ms acc={acc['acc']:.4f}", flush=True)
        except Exception as exc:  # noqa: BLE001
            results[prec] = {"error": repr(exc)}
            print(f"  {prec}: FAILED {exc!r}", flush=True)

    out = {"data": args.data, "arch": args.arch, "seed": args.seed, "epochs": args.epochs,
           "n_classes": ncls, "base": base, "ckpt": ckpt, "onnx": onnx_path,
           "trt_version": trt.__version__, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0), "results": results}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
