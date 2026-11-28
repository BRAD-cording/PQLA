"""量化 C1：per-split 归一化 vs train-only 归一化的精度差异。

原管线每个 split 各自 (x-mean)/std（泄漏）；这里只用 train 的统计量归一化 val/test，
重训同一配置，与 sweep30 中记录的 base 精度对比。
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from deploy_sweep import build_arch, evaluate_torch


def load_train_only(name, size=28):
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

    tr_x = raw["train"][0]
    mu, sd = tr_x.mean(), tr_x.std() + 1e-6          # <-- 只用 train
    out = {k: ((v[0] - mu) / sd, v[1]) for k, v in raw.items()}
    return out, int(out["train"][1].max().item()) + 1, float(mu), float(sd)


def train(arch, data, ncls, seed, epochs, device, img=28, batch=128):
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
        if (ep + 1) % 10 == 0:
            v = evaluate_torch(model, *data["val"], device)
            print(f"  ep{ep+1} val_acc={v['acc']:.4f}", flush=True)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", default="r18")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if ":" in args.device:
        torch.cuda.set_device(int(args.device.split(":")[1]))

    data, ncls, mu, sd = load_train_only(args.data)
    print(f"[train-only norm] mu={mu:.4f} sd={sd:.4f}", flush=True)
    model = train(args.arch, data, ncls, args.seed, args.epochs, args.device)
    acc = evaluate_torch(model, *data["test"], args.device)
    print("TEST", acc, flush=True)

    # 对照：sweep30 中同配置（per-split 归一化）的 base
    ref_path = f"experiments/sweep30/{args.data}_{args.arch}_i28_s{args.seed}_e30_dense.json"
    ref = None
    if os.path.exists(ref_path):
        with open(ref_path, encoding="utf-8") as fh:
            ref = json.load(fh)["base"]

    out = {"data": args.data, "arch": args.arch, "seed": args.seed, "epochs": args.epochs,
           "norm": "train_only", "mu": mu, "sd": sd, "test": acc,
           "ref_persplit": ref,
           "delta_acc": None if ref is None else acc["acc"] - ref["acc"]}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False)[:400])


if __name__ == "__main__":
    main()
