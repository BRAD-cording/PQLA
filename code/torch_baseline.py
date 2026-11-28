"""PyTorch eager 基线：同一权重、同一 GPU、batch=1 的延迟，用于对照 TensorRT。

回答"为什么需要 TensorRT"——给出同一模型在框架原生执行下的开销。
"""
import argparse
import json
import os

import numpy as np
import torch

from deploy_sweep import build_arch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", default="r18")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--img", type=int, default=28)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if ":" in args.device:
        torch.cuda.set_device(int(args.device.split(":")[1]))

    tag = f"{args.data}_{args.arch}_s{args.seed}_i{args.img}_e{args.epochs}_tn"
    blob = torch.load(f"checkpoints/{tag}.pt", map_location=args.device)
    model = build_arch(args.arch, blob["ncls"], args.img).to(args.device).eval()

    x = torch.randn(1, 3, args.img, args.img, device=args.device)
    with torch.no_grad():
        for _ in range(50):
            model(x)
        torch.cuda.synchronize()
        s = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
        e = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
        for i in range(args.iters):
            s[i].record()
            model(x)
            e[i].record()
        torch.cuda.synchronize()
    ms = np.array([a.elapsed_time(b) for a, b in zip(s, e)])
    res = {"data": args.data, "arch": args.arch, "framework": "torch-eager",
           "torch": torch.__version__, "p50_ms": float(np.percentile(ms, 50)),
           "p95_ms": float(np.percentile(ms, 95)), "fps": float(1000.0 / ms.mean()),
           "n": args.iters}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(f"torch-eager {args.data}/{args.arch}: p50={res['p50_ms']:.3f}ms "
          f"p95={res['p95_ms']:.3f}ms", flush=True)


if __name__ == "__main__":
    main()
