"""
M1c：Hessian 显著度（SparseGPT 式）下的 ρ —— 决定性的最后一测。

为什么：magnitude ρ=1、Wanda ρ=0.999。唯一还可能剪掉块内最大元的是 SparseGPT 的
显著度 w²/(2·[H⁻¹]_ii)——它与幅值解耦，大权重落在高曲率方向时会被判为"不重要"。

本脚本只测**排序**（不实现 OBS 误差补偿），因为要回答的问题只是：
    "Hessian 显著度会不会把块内最大元排到保留集之外？"
排序对了，ρ 就定了；补偿只影响精度恢复，不影响 ρ。

用法（CPU 可跑）：
  python measure_rho_hessian.py --model <dir> --p 0.5 --bits 2 4 --text-file corpus.txt
"""
import argparse
import json
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_linears(model):
    for n, m in model.named_modules():
        if m.__class__.__name__ == "Linear" and m.weight.dim() == 2 and "lm_head" not in n:
            yield n, m


@torch.no_grad()
def collect_inputs(model, ids, seqlen, device):
    """逐层收集输入激活 X（n×in），用于 H = X^T X / n。"""
    feats = {}
    hooks = []

    def make_hook(name):
        def hook(_m, inp):
            x = inp[0]
            if x.dim() == 3:
                x = x.reshape(-1, x.shape[-1])
            feats.setdefault(name, []).append(x.float().cpu())
        return hook

    for n, m in get_linears(model):
        hooks.append(m.register_forward_pre_hook(make_hook(n)))

    for i in range(0, len(ids) - seqlen + 1, seqlen):
        chunk = ids[i:i + seqlen].unsqueeze(0).to(device)
        model(chunk)

    for h in hooks:
        h.remove()
    return {k: torch.cat(v, dim=0) for k, v in feats.items()}


def topk_mask_g(score_g, p):
    g = score_g.shape[-1]
    k = max(1, int(round((1 - p) * g)))
    if k >= g:
        return torch.ones_like(score_g, dtype=torch.bool)
    th = score_g.kthvalue(g - k + 1, dim=-1, keepdim=True).values
    return score_g >= th


def layer_rho(W, X, p, g, damp=0.01):
    out, inn = W.shape
    if inn % g != 0:
        g = math.gcd(inn, g)
        if g < 8:
            return None
    nb = inn // g

    # H = 2/n * X^T X ；按 SparseGPT 惯例加阻尼
    n = X.shape[0]
    H = (2.0 / n) * (X.T @ X)
    d = torch.diag(H).mean()
    H += damp * d * torch.eye(inn)
    try:
        Hinv = torch.linalg.inv(H)
    except Exception:
        return {"error": "singular"}
    diag_inv = torch.diag(Hinv).clamp_min(1e-12)

    # SparseGPT 显著度：w² / [H⁻¹]_ii
    sal = (W ** 2) / diag_inv.view(1, -1)

    Wg = W.reshape(out, nb, g)
    Sg = sal.reshape(out, nb, g)
    mask = topk_mask_g(Sg, p)
    Wpg = Wg * mask

    Mg = Wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    M2g = Wpg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    rho = M2g / Mg

    # 与 magnitude 掩码的重合度（判据通道强度）
    mag = Wg.abs()
    mask_mag = topk_mask_g(mag, p)
    overlap = (mask & mask_mag).float().sum() / mask.float().sum().clamp_min(1)

    return {
        "rho": float(rho.mean()),
        "frac_groups_rho_lt_1": float((rho < 1 - 1e-6).float().mean()),
        "mask_overlap_with_magnitude": float(overlap),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--groupsize", type=int, default=128)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--out", default="rho_hessian.json")
    args = ap.parse_args()

    device = "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    with open(args.text_file, encoding="utf-8", errors="ignore") as f:
        text = f.read()
    ids = tok(text, return_tensors="pt").input_ids[0][: args.tokens]
    print(f"tokens={len(ids)} seqlen={args.seqlen}")

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()

    feats = collect_inputs(model, ids, args.seqlen, device)
    print(f"collected inputs for {len(feats)} layers")

    rows, wsum = [], 0
    agg = {"rho": 0.0, "frac_groups_rho_lt_1": 0.0, "mask_overlap_with_magnitude": 0.0}
    for n, m in get_linears(model):
        if n not in feats:
            continue
        W = m.weight.detach().float()
        X = feats[n]
        if X.shape[1] != W.shape[1]:
            continue
        r = layer_rho(W, X, args.p, args.groupsize)
        if not r or "error" in r:
            continue
        nw = W.numel()
        wsum += nw
        for k in agg:
            agg[k] += r[k] * nw
        rows.append({"layer": n, **r})

    for k in agg:
        agg[k] /= max(wsum, 1)

    print(f"\n=== SparseGPT 式显著度 (Hessian)  p={args.p} g={args.groupsize} "
          f"layers={len(rows)} ===")
    print(f"  rho (加权)                     = {agg['rho']:.4f}")
    print(f"  1 - rho^2                      = {1 - agg['rho']**2:.4f}")
    print(f"  含 rho<1 的组占比               = {agg['frac_groups_rho_lt_1']:.2%}")
    print(f"  掩码与 magnitude 重合度         = {agg['mask_overlap_with_magnitude']:.3f}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "p": args.p, "weighted": agg, "layers": rows},
                  f, ensure_ascii=False, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
