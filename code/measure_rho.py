"""
M1 埋点器 v2：在真实 LLM 权重上测量 ρ 与两个干扰通道的分解（纯权重级，无需前向/校准）。

v1 bug 修复：全部运算改在组空间 (out, n_groups, g) 内进行，尺度 (out,n_groups,1) 直接广播。

定义（与 docs/02-命题重构.md §2 对齐）
  s  = max|W| / (2^{b-1}-1)      原始尺度
  Wp = W ⊙ mask                  magnitude 剪枝（组内保留前 1-p）
  s' = max|Wp| / (2^{b-1}-1)     剪枝后重算尺度
  ρ  = mean(s'/s)
  Δ_scale = MSE(Q_s(Wp),W) − MSE(Q_{s'}(Wp),W)    尺度通道收益（正=有利剪枝先）
  Δ_total = MSE(Q_{s'}(Wp),W) − MSE(Q_s(W)⊙mask,W) 净顺序优势（负=剪枝先更好）
"""
import argparse
import json
import math

import torch
from transformers import AutoModelForCausalLM


def qdq_g(xg, sg, bits):
    """xg (out,nb,g), sg (out,nb,1) -> 量化-反量化，形状保持。"""
    lv = 2 ** (bits - 1) - 1
    return torch.clamp(torch.round(xg / sg), -lv - 1, lv) * sg


def topk_mask_g(Wg, p):
    """组内按 |w| 保留前 (1-p)，返回 bool，形状 (out,nb,g)。"""
    g = Wg.shape[-1]
    k = max(1, int(round((1 - p) * g)))
    if k >= g:
        return torch.ones_like(Wg, dtype=torch.bool)
    thresh = Wg.abs().kthvalue(g - k + 1, dim=-1, keepdim=True).values
    return Wg.abs() >= thresh


def layer_stats(W, p, bits, g):
    out, inn = W.shape
    nb = inn // g
    Wg = W.reshape(out, nb, g)

    Mg = Wg.abs().amax(dim=-1, keepdim=True)
    Mg = Mg.clamp_min(1e-12)
    sg = Mg / (2 ** (bits - 1) - 1)

    mask = topk_mask_g(Wg, p)
    Wpg = Wg * mask

    M2g = Wpg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    s2g = M2g / (2 ** (bits - 1) - 1)

    errA = float(((qdq_g(Wpg, s2g, bits) - Wg) ** 2).mean())
    errB = float(((qdq_g(Wg, sg, bits) * mask - Wg) ** 2).mean())
    errA_old = float(((qdq_g(Wpg, sg, bits) - Wg) ** 2).mean())

    rho_g = (M2g / Mg)
    return {
        "out": out, "in": inn, "groups": nb,
        "rho": float(rho_g.mean()),
        "rho_median": float(rho_g.median()),
        "rho_min": float(rho_g.min()),
        "frac_groups_rho_lt_1": float((rho_g < 1 - 1e-6).float().mean()),
        "errA": errA, "errB": errB, "errA_old": errA_old,
        "delta_total": errA - errB,
        "delta_scale": errA_old - errA,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--groupsize", type=int, default=128)
    ap.add_argument("--out", default="rho.json")
    args = ap.parse_args()

    print(f"loading {args.model} (fp32 cpu, weight-only)")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, low_cpu_mem_usage=True
    )
    model.eval()

    linears = [(n, m) for n, m in model.named_modules()
               if m.__class__.__name__ == "Linear" and m.weight.dim() == 2]
    print(f"linear layers: {len(linears)}")

    results = []
    for bits in args.bits:
        rows, wsum = [], 0
        agg = {"rho": 0.0, "delta_total": 0.0, "delta_scale": 0.0,
               "frac_groups_rho_lt_1": 0.0}
        for name, mod in linears:
            W = mod.weight.detach().float()
            g = args.groupsize
            if W.shape[1] % g != 0:
                g = math.gcd(W.shape[1], g)
                if g < 8:
                    continue
            with torch.no_grad():
                r = layer_stats(W, args.p, bits, g)
            n = W.numel()
            wsum += n
            for k in agg:
                agg[k] += r[k] * n
            rows.append({"layer": name, "groupsize": g, **r})
        for k in agg:
            agg[k] /= max(wsum, 1)

        # 尺度通道占比：仅对 |Δ_total| 显著 > 0 的层统计
        shares = [abs(r["delta_scale"]) / abs(r["delta_total"])
                  for r in rows if abs(r["delta_total"]) > 1e-12]
        results.append({"bits": bits, "p": args.p, "groupsize": args.groupsize,
                        "n_layers": len(rows), "weighted": agg, "layers": rows})

        a = agg
        print(f"\n=== bits={bits}  p={args.p}  g={args.groupsize}  layers={len(rows)} ===")
        print(f"  rho (权重加权)        = {a['rho']:.4f}")
        print(f"  1 - rho^2             = {1 - a['rho']**2:.4f}")
        print(f"  含 rho<1 的组占比      = {a['frac_groups_rho_lt_1']:.1%}")
        print(f"  Delta_total           = {a['delta_total']:+.3e}  (负=剪枝先更好)")
        print(f"  Delta_scale           = {a['delta_scale']:+.3e}  (正=尺度通道有利剪枝先)")
        if shares:
            s = torch.tensor(shares)
            print(f"  |Delta_scale|/|Delta_total|  中位={s.median():.2%}  "
                  f"均值={s.mean():.2%}  n={len(shares)}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "results": results}, f, ensure_ascii=False, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
