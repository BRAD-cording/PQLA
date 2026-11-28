"""2:4 结构化稀疏部署测量（RSI 循环第 1 轮）。

在已训练的 checkpoint 上施加 2:4 幅度稀疏（沿展平后的 K 维，每 4 个保留 2 个最大幅度），
导出 ONNX，并在 TensorRT 下用 SPARSE_WEIGHTS 构建引擎，测延迟与精度。

对照：dense 引擎（同一 checkpoint，不剪枝），以隔离"稀疏本身"的贡献。
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import tensorrt as trt

from deploy_measure import MinMaxCalibrator, accuracy_of_engine, bench, build_engine, export_onnx
from medmnist_order_scan import load_data


# ---------------------------------------------------------------- 2:4 prune
def apply_2to4_(module, keep=2, group=4):
    """对 Conv2d/Linear 的权重沿 K 维施加 2:4 稀疏（in-place）。"""
    w = module.weight.data
    orig_shape = w.shape
    w2 = w.reshape(orig_shape[0], -1)          # (out, K)
    K = w2.shape[1]
    Kpad = (K // group) * group
    head, tail = w2[:, :Kpad], w2[:, Kpad:]
    g = head.reshape(orig_shape[0], Kpad // group, group)
    idx = g.abs().topk(keep, dim=2).indices
    mask = torch.zeros_like(g).scatter_(2, idx, 1.0)
    head = (g * mask).reshape(orig_shape[0], Kpad)
    w2 = torch.cat([head, tail], dim=1)
    module.weight.data = w2.reshape(orig_shape).contiguous()
    return orig_shape


def sparse_stats(model):
    kept = total = 0
    for m in model.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            w = m.weight.data.reshape(m.weight.shape[0], -1)
            total += w.numel()
            kept += int((w != 0).sum())
    return {"nonzero_frac": kept / max(total, 1)}


# ---------------------------------------------------------------- load
def load_model(data, arch, seed, ckpt_dir, device):
    from medmnist_order_scan import build_model
    data_obj, ncls = load_data(data)
    ckpt_path = os.path.join(ckpt_dir, f"{data}_{arch}_s{seed}.pt")
    blob = torch.load(ckpt_path, map_location=device)
    model = build_model(arch, ncls).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, data_obj, ncls, blob.get("base")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--out", required=True)
    ap.add_argument("--precisions", default="fp32,fp16,int8")
    ap.add_argument("--calib-n", type=int, default=512)
    args = ap.parse_args()

    if ":" in args.device:
        torch.cuda.set_device(int(args.device.split(":")[1]))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    model, data, ncls, base = load_model(args.data, args.arch, args.seed, args.ckpt_dir, args.device)

    # ---- 施加 2:4 ----
    for m in model.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            apply_2to4_(m)
    stats = sparse_stats(model)
    print(f"[2:4] nonzero_frac={stats['nonzero_frac']:.4f}", flush=True)

    from medmnist_order_scan import evaluate
    acc_sparse_torch = evaluate(model, *data["test"], args.device)
    print("torch(2:4) acc", acc_sparse_torch, flush=True)

    tag = f"{args.data}_{args.arch}_s{args.seed}"
    onnx_path = os.path.join(args.ckpt_dir, tag + "_s24.onnx")
    export_onnx(model, onnx_path)

    xcal = data["val"][0][: args.calib_n].contiguous()
    results = {}
    for prec in [p.strip() for p in args.precisions.split(",") if p.strip()]:
        cache = os.path.join(args.ckpt_dir, f"{tag}_s24_{prec}.calib")
        try:
            engine, meta = build_engine(onnx_path, prec, xcal, cache, sparse=True)
            lat = bench(engine, ncls=ncls)
            acc = accuracy_of_engine(engine, *data["test"], ncls=ncls)
            results[prec] = {**meta, **lat, **acc}
            print(f"  s24/{prec}: p50={lat['p50_ms']:.4f} p95={lat['p95_ms']:.4f} acc={acc['acc']:.4f}", flush=True)
        except Exception as exc:  # noqa: BLE001
            results[prec] = {"error": repr(exc)}
            print(f"  s24/{prec}: FAILED {exc!r}", flush=True)

    out = {"data": args.data, "arch": args.arch, "seed": args.seed, "n_classes": ncls,
           "variant": "sparse_2to4", "nonzero_frac": stats["nonzero_frac"],
           "base": base, "torch_acc": acc_sparse_torch, "onnx": onnx_path,
           "trt_version": trt.__version__, "results": results}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
