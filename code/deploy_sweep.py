"""部署扫描器：架构 × 分辨率 × 种子 × 精度 × 稀疏。

用于回答三个审稿人必问的问题：
  Q1 精度阶梯的加速比是否跨架构成立？      -> r18 / r50 / vit
  Q2 Δacc 是否在种子间稳定？               -> seed 0/1/2
  Q3 稀疏的无效是否只在"小模型"成立？      -> 分辨率 28/64/128
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- data
def load_data(name, size):
    """加载 MedMNIST，并用 **train 的统计量** 归一化所有 split。

    旧实现每个 split 各用自己的 mean/std（测试信息泄漏且训练/测试分布不一致），
    已修正为 train-only，符合部署契约。
    """
    from medmnist import (PathMNIST, DermaMNIST, OCTMNIST, BloodMNIST,
                          BreastMNIST, PneumoniaMNIST, RetinaMNIST,
                          TissueMNIST, OrganAMNIST, OrganCMNIST, OrganSMNIST)
    m = {"pathmnist": PathMNIST, "dermamnist": DermaMNIST, "octmnist": OCTMNIST,
         "bloodmnist": BloodMNIST, "breastmnist": BreastMNIST,
         "pneumoniamnist": PneumoniaMNIST, "retinamnist": RetinaMNIST,
         "tissuemnist": TissueMNIST, "organamnist": OrganAMNIST,
         "organcmnist": OrganCMNIST, "organsmnist": OrganSMNIST}[name.lower()]
    raw = {}
    for split in ("train", "val", "test"):
        ds = m(split=split, download=True, size=size)
        arr = np.asarray(ds.imgs)
        if arr.ndim == 3:
            arr = arr[..., None]
        x = torch.from_numpy(arr).float() / 255.0
        if x.shape[-1] == 1:
            x = x.repeat(1, 1, 1, 3)
        x = x.permute(0, 3, 1, 2)
        y = torch.from_numpy(np.asarray(ds.labels)).long().squeeze()
        raw[split] = (x, y)

    mu, sd = raw["train"][0].mean(), raw["train"][0].std() + 1e-6
    out = {k: ((v[0] - mu) / sd, v[1]) for k, v in raw.items()}
    return out, int(out["train"][1].max().item()) + 1


# ---------------------------------------------------------------- models
def build_arch(arch, ncls, img):
    from torchvision import models as tvm

    if arch in ("r18", "r50"):
        net = tvm.resnet18(num_classes=ncls) if arch == "r18" else tvm.resnet50(num_classes=ncls)
        net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        net.maxpool = nn.Identity()
        return net

    class Block(nn.Module):
        def __init__(self, d, h):
            super().__init__()
            self.n1 = nn.LayerNorm(d)
            self.att = nn.MultiheadAttention(d, h, batch_first=True)
            self.n2 = nn.LayerNorm(d)
            self.mlp = nn.Sequential(nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d))

        def forward(self, x):
            x = x + self.att(self.n1(x), self.n1(x), self.n1(x))[0]
            return x + self.mlp(self.n2(x))

    class ViT(nn.Module):
        def __init__(self, patch, d, depth, heads):
            super().__init__()
            self.p = nn.Conv2d(3, d, patch, patch)
            n = (img // patch) ** 2
            self.pos = nn.Parameter(torch.zeros(1, n, d))
            self.blocks = nn.Sequential(*[Block(d, heads) for _ in range(depth)])
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, ncls)

        def forward(self, x):
            x = self.p(x).flatten(2).transpose(1, 2) + self.pos
            x = self.blocks(x).mean(1)
            return self.head(self.norm(x))

    if arch == "vit":
        patch = 4 if img <= 28 else 8
        return ViT(patch, 192, 6, 3)
    if arch == "vitbig":
        patch = 4 if img <= 28 else 8
        return ViT(patch, 384, 6, 6)
    raise ValueError(arch)


# ---------------------------------------------------------------- sparse
def apply_2to4_(module, keep=2, group=4):
    w = module.weight.data
    shape = w.shape
    w2 = w.reshape(shape[0], -1)
    K = w2.shape[1]
    Kpad = (K // group) * group
    head, tail = w2[:, :Kpad], w2[:, Kpad:]
    g = head.reshape(shape[0], Kpad // group, group)
    idx = g.abs().topk(keep, dim=2).indices
    mask = torch.zeros_like(g).scatter_(2, idx, 1.0)
    head = (g * mask).reshape(shape[0], Kpad)
    w2 = torch.cat([head, tail], dim=1)
    module.weight.data = w2.reshape(shape).contiguous()


# ---------------------------------------------------------------- train
def evaluate_torch(model, x, y, device):
    from sklearn.metrics import f1_score
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), 512):
            preds.append(model(x[i:i + 512].to(device)).argmax(1).cpu())
    p = torch.cat(preds).numpy()
    t = y.numpy()
    return {"acc": float((p == t).mean()),
            "macro_f1": float(f1_score(t, p, average="macro", zero_division=0))}


def train_model(arch, data, ncls, img, seed, epochs, device, batch=128):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = build_arch(arch, ncls, img).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-2)
    xtr, ytr = data["train"]
    steps = max(1, len(xtr) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), batch):
            idx = perm[i:i + batch]
            xb, yb = xtr[idx].to(device), ytr[idx].to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if (ep + 1) % 5 == 0:
            v = evaluate_torch(model, *data["val"], device)
            print(f"  ep{ep+1} val_acc={v['acc']:.4f}", flush=True)
    model.eval()
    return model


# ---------------------------------------------------------------- tensorrt
def _trt():
    import tensorrt as trt
    return trt


def export_onnx(model, path, img):
    dummy = torch.randn(1, 3, img, img, device=next(model.parameters()).device)
    torch.onnx.export(model, dummy, path, opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["output"])
    return path


class MinMaxCalibrator(_trt().IInt8MinMaxCalibrator):
    def __init__(self, images, cache_path, batch=8):
        trt = _trt()
        trt.IInt8MinMaxCalibrator.__init__(self)
        self.images = np.ascontiguousarray(images.cpu().numpy() if torch.is_tensor(images) else images,
                                           dtype=np.float32)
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


def build_engine(onnx_path, prec, img, ncls, calib=None, cache=None, sparse=False, workspace=1 << 30):
    trt = _trt()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace)
    if prec == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    elif prec == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        cfg.int8_calibrator = MinMaxCalibrator(calib, cache)
    if sparse:
        cfg.set_flag(trt.BuilderFlag.SPARSE_WEIGHTS)
    t0 = time.time()
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise RuntimeError("build failed")
    engine = trt.Runtime(logger).deserialize_cuda_engine(bytes(plan))
    return engine, {"bytes": plan.nbytes, "build_s": round(time.time() - t0, 2)}


def bench_engine(engine, img, ncls, iters=500, warmup=100):
    trt = _trt()
    ctx = engine.create_execution_context()
    inp = torch.randn(1, 3, img, img, device="cuda").contiguous()
    out = torch.empty(1, ncls, device="cuda").contiguous()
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
    return {"p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
            "fps": float(1000.0 / ms.mean())}


def acc_engine(engine, x, y, img, ncls):
    trt = _trt()
    ctx = engine.create_execution_context()
    inp = torch.empty(1, 3, img, img, device="cuda").contiguous()
    out = torch.empty(1, ncls, device="cuda").contiguous()
    for i in range(engine.num_io_tensors):
        n = engine.get_tensor_name(i)
        mode = engine.get_tensor_mode(n)
        ctx.set_tensor_address(n, inp.data_ptr() if mode == trt.TensorIOMode.INPUT else out.data_ptr())
    stream = torch.cuda.current_stream()
    preds = np.zeros(len(x), dtype=np.int64)
    n_out = int(y.max()) + 1
    for i in range(len(x)):
        inp.copy_(x[i:i + 1])
        ctx.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        preds[i] = int(out[0, :n_out].argmax().item())
    return {"acc": float((preds == y.cpu().numpy()).mean()), "n": int(len(x))}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", default="r18")
    ap.add_argument("--img", type=int, default=28)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--precisions", default="fp32,fp16,int8")
    ap.add_argument("--variant", default="dense", choices=["dense", "s24"])
    ap.add_argument("--calib-n", type=int, default=512)
    ap.add_argument("--bench-iters", type=int, default=500)
    args = ap.parse_args()

    trt = _trt()
    if ":" in args.device:
        torch.cuda.set_device(int(args.device.split(":")[1]))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    tag = f"{args.data}_{args.arch}_s{args.seed}_i{args.img}_e{args.epochs}_tn"
    ckpt = os.path.join(args.ckpt_dir, tag + ".pt")
    blob = None
    if os.path.exists(ckpt):
        blob = torch.load(ckpt, map_location=args.device)
        print(f"[reuse] {ckpt}", flush=True)

    data, ncls = load_data(args.data, args.img)
    if blob is None:
        print(f"[{tag}] training {args.epochs} ep on {args.device}", flush=True)
        model = train_model(args.arch, data, ncls, args.img, args.seed, args.epochs, args.device)
        base = evaluate_torch(model, *data["test"], args.device)
        torch.save({"state_dict": model.state_dict(), "base": base, "ncls": ncls,
                    "arch": args.arch, "img": args.img, "seed": args.seed}, ckpt)
    else:
        from deploy_sweep import build_arch as _ba  # noqa: F401
        model = build_arch(args.arch, blob["ncls"], args.img).to(args.device)
        model.load_state_dict(blob["state_dict"])
        model.eval()
        base = blob["base"]
    print("BASE", base, flush=True)

    if args.variant == "s24":
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                apply_2to4_(m)
        base = evaluate_torch(model, *data["test"], args.device)
        print("after 2:4 (no retrain)", base, flush=True)

    onnx_path = os.path.join(args.ckpt_dir, f"{tag}_{args.variant}.onnx")
    export_onnx(model, onnx_path, args.img)
    xcal = data["val"][0][: args.calib_n].contiguous()

    results = {}
    for prec in [p.strip() for p in args.precisions.split(",") if p.strip()]:
        try:
            engine, meta = build_engine(
                onnx_path, prec, args.img, ncls, calib=xcal,
                cache=os.path.join(args.ckpt_dir, f"{tag}_{args.variant}_{prec}.calib"),
                sparse=(args.variant == "s24"))
            lat = bench_engine(engine, args.img, ncls, iters=args.bench_iters)
            acc = acc_engine(engine, *data["test"], args.img, ncls)
            results[prec] = {**meta, **lat, **acc}
            print(f"  {args.variant}/{prec}: p50={lat['p50_ms']:.4f} p95={lat['p95_ms']:.4f} "
                  f"acc={acc['acc']:.4f} mb={meta['bytes']/1e6:.1f}", flush=True)
        except Exception as exc:  # noqa: BLE001
            results[prec] = {"error": repr(exc)}
            print(f"  {args.variant}/{prec}: FAILED {exc!r}", flush=True)

    out = {"data": args.data, "arch": args.arch, "img": args.img, "seed": args.seed,
           "variant": args.variant, "n_classes": ncls, "base": base,
           "trt": trt.__version__, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0), "results": results}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
