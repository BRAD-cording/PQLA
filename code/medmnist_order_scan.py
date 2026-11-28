"""
MedMNIST compression-order scanner (pilot).

Fairness design:
  1) train ONCE per (data, arch, seed) and reuse the same weights;
  2) every compression config (order x bits x prune) is applied to that same checkpoint,
     so the only difference is the compression itself;
  3) evaluation uses the same test split and metric (macro-F1 + acc).

Operators (pilot scope, stated as a limitation in the paper):
  - quantization: weight-only, per-output-channel symmetric RTN (activations not quantized)
  - pruning: global unstructured magnitude

Usage:
  python medmnist_order_scan.py --data pathmnist --arch resnet18 --seed 0 --epochs 10 \
      --device cuda:0 --out results/path_resnet_s0.json
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score


# ---------------- data ----------------
def load_data(name):
    from medmnist import (PathMNIST, DermaMNIST, OCTMNIST, BloodMNIST,
                          BreastMNIST, PneumoniaMNIST, RetinaMNIST,
                          TissueMNIST, OrganAMNIST, OrganCMNIST, OrganSMNIST)
    m = {"pathmnist": PathMNIST, "dermamnist": DermaMNIST,
         "octmnist": OCTMNIST, "bloodmnist": BloodMNIST,
         "breastmnist": BreastMNIST, "pneumoniamnist": PneumoniaMNIST,
         "retinamnist": RetinaMNIST, "tissuemnist": TissueMNIST,
         "organamnist": OrganAMNIST, "organcmnist": OrganCMNIST,
         "organsmnist": OrganSMNIST}[name.lower()]
    out = {}
    for split in ("train", "val", "test"):
        ds = m(split=split, download=True, size=28)
        arr = np.asarray(ds.imgs)
        if arr.ndim == 3:          # 灰度 (N,H,W) -> (N,H,W,1)
            arr = arr[..., None]
        x = torch.from_numpy(arr).float() / 255.0
        if x.shape[-1] == 1:
            x = x.repeat(1, 1, 1, 3)
        x = x.permute(0, 3, 1, 2)  # 统一到 NCHW
        x = (x - x.mean()) / (x.std() + 1e-6)
        y = torch.from_numpy(np.asarray(ds.labels)).long().squeeze()
        out[split] = (x, y)
    return out, int(out["train"][1].max().item()) + 1


# ---------------- model ----------------
def build_model(arch, ncls):
    if arch == "resnet18":
        from torchvision.models import resnet18
        m = resnet18(num_classes=ncls)
        m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        m.maxpool = nn.Identity()
        return m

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
        def __init__(self):
            super().__init__()
            p, d = 4, 192
            self.p = nn.Conv2d(3, d, p, p)
            n = (28 // p) ** 2
            self.pos = nn.Parameter(torch.zeros(1, n, d))
            self.blocks = nn.Sequential(*[Block(d, 3) for _ in range(6)])
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, ncls)

        def forward(self, x):
            x = self.p(x).flatten(2).transpose(1, 2) + self.pos
            x = self.blocks(x).mean(1)
            return self.head(self.norm(x))

    return ViT()


# ---------------- compression ----------------
def _prunable(m):
    return isinstance(m, (nn.Conv2d, nn.Linear))


def quantize_rtn_(model, bits):
    """Per-output-channel symmetric RTN, in place. Returns zero rate z."""
    lv = 2 ** (bits - 1) - 1
    zero, tot = 0, 0
    with torch.no_grad():
        for m in model.modules():
            if not _prunable(m):
                continue
            W = m.weight.data
            flat = W.reshape(W.shape[0], -1)
            s = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / lv
            Wq = torch.clamp(torch.round(flat / s), -lv - 1, lv) * s
            W.copy_(Wq.reshape(W.shape))
            zero += int((W == 0).sum())
            tot += W.numel()
    return zero / max(tot, 1)


def prune_magnitude_(model, ratio):
    """Global magnitude pruning, in place."""
    with torch.no_grad():
        ws = [m.weight for m in model.modules() if _prunable(m)]
        allw = torch.cat([w.detach().abs().flatten() for w in ws])
        k = int(ratio * allw.numel())
        if k <= 0:
            return
        th = torch.kthvalue(allw, k).values
        for w in ws:
            w.mul_((w.abs() > th).float())


# ---------------- eval ----------------
@torch.no_grad()
def evaluate(model, x, y, device):
    model.eval()
    preds = []
    for i in range(0, len(x), 512):
        preds.append(model(x[i:i + 512].to(device)).argmax(1).cpu())
    p = torch.cat(preds).numpy()
    t = y.numpy()
    return {"acc": float((p == t).mean()),
            "macro_f1": float(f1_score(t, p, average="macro", zero_division=0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pathmnist")
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits-list", default="8,4", help="逗号分隔，如 2,4,8")
    ap.add_argument("--prune-list", default="0.3,0.5", help="逗号分隔，如 0.3,0.5,0.7")
    args = ap.parse_args()
    BITS = [int(x) for x in args.bits_list.split(",")]
    PRUNES = [float(x) for x in args.prune_list.split(",")]

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(args.seed)

    data, ncls = load_data(args.data)
    print("data loaded", {k: v[0].shape for k, v in data.items()}, "ncls", ncls, flush=True)

    model = build_model(args.arch, ncls).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-2)
    xtr, ytr = data["train"]
    steps = max(1, len(xtr) // 128)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps)

    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 128):
            idx = perm[i:i + 128]
            xb, yb = xtr[idx].to(args.device), ytr[idx].to(args.device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"ep{ep+1} val={evaluate(model, *data['val'], args.device)}", flush=True)

    base = evaluate(model, *data["test"], args.device)
    print("BASE", base, flush=True)

    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    results = []
    for bits in BITS:
        for ratio in PRUNES:
            for order in ("PQ", "QP"):
                m2 = build_model(args.arch, ncls).to(args.device)
                m2.load_state_dict(state)
                z = 0.0
                if order == "PQ":
                    prune_magnitude_(m2, ratio)
                    z = quantize_rtn_(m2, bits)
                else:
                    z = quantize_rtn_(m2, bits)
                    prune_magnitude_(m2, ratio)
                ev = evaluate(m2, *data["test"], args.device)
                results.append({"bits": bits, "prune": ratio, "order": order,
                                "zero_rate": z, **ev})
                print(f"b{bits} p{ratio} {order} f1={ev['macro_f1']:.4f}", flush=True)
                del m2
                torch.cuda.empty_cache()

    idx = {(r["bits"], r["prune"], r["order"]): r["macro_f1"] for r in results}
    A = [{"bits": b, "prune": p, "A": idx[(b, p, "PQ")] - idx[(b, p, "QP")]}
         for b in BITS for p in PRUNES]

    out = {"data": args.data, "arch": args.arch, "seed": args.seed,
           "epochs": args.epochs, "n_classes": ncls,
           "base": base, "results": results, "A": A}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", args.out, json.dumps(A, ensure_ascii=False))


if __name__ == "__main__":
    main()
