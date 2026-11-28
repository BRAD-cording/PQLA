"""
M2：CER 差是否充分？——掩码翻转率作为第二个解释变量。

待检命题（PQQP Thm 2 的边界）：
  "compression order advantage 是 CER 差的单调函数"
若同一模型、同一 p、同一 b 下 CER 差近似恒定，而逐层 Δ 差异巨大，
则说明存在第二个变量。本文假设它是"量化导致的掩码翻转率"：

  flip = mean( mask(|W|)  !=  mask(|Q(W)|) )        # 组内 top-k 决策翻转比例
  Δ    = err(剪枝→量化) − err(量化→剪枝)

预测：Δ 与 flip 强相关（Spearman），且符号随 flip 增长而变负（剪枝先更好）。
若 |ρ| 小 → 该假设被证伪，需另寻第二变量。

纯权重级，无需前向、无需 GPU。
用法：python measure_flip.py --model <local_dir> --p 0.5 --bits 2 4 --out flip.json
"""
import argparse
import json
import math

import torch
from transformers import AutoModelForCausalLM


def qdq_g(xg, sg, bits):
    lv = 2 ** (bits - 1) - 1
    return torch.clamp(torch.round(xg / sg), -lv - 1, lv) * sg


def topk_mask_g(score_g, p):
    g = score_g.shape[-1]
    k = max(1, int(round((1 - p) * g)))
    if k >= g:
        return torch.ones_like(score_g, dtype=torch.bool)
    th = score_g.kthvalue(g - k + 1, dim=-1, keepdim=True).values
    return score_g >= th


def spearman(a, b):
    """秩相关（无 scipy）：平均秩处理并列。"""
    def rank(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(n))
    da = math.sqrt(sum((v - ma) ** 2 for v in ra))
    db = math.sqrt(sum((v - mb) ** 2 for v in rb))
    return num / (da * db) if da and db else float("nan")


def layer_stats(W, p, bits, g):
    out, inn = W.shape
    nb = inn // g
    Wg = W.reshape(out, nb, g)
    lv = 2 ** (bits - 1) - 1

    Mg = Wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    sg = Mg / lv
    WQg = qdq_g(Wg, sg, bits)

    mask_d = topk_mask_g(Wg.abs(), p)          # 在稠密权重上剪
    mask_q = topk_mask_g(WQg.abs(), p)         # 在量化权重上剪
    flip = float((mask_d != mask_q).float().mean())

    Wpg = Wg * mask_d
    M2g = Wpg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    s2g = M2g / lv

    errA = float(((qdq_g(Wpg, s2g, bits) - Wg) ** 2).mean())
    errB = float(((qdq_g(Wg, sg, bits) * mask_q - Wg) ** 2).mean())
    return {
        "flip": flip,
        "delta": errA - errB,
        "err_scale": errB,
        "n_groups": nb,
        "n_elems": int(W.numel()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--groupsize", type=int, default=128)
    ap.add_argument("--out", default="flip.json")
    args = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, low_cpu_mem_usage=True)
    model.eval()

    out = {"model": args.model, "p": args.p, "results": []}
    for bits in args.bits:
        rows = []
        for n, m in model.named_modules():
            if m.__class__.__name__ != "Linear" or m.weight.dim() != 2:
                continue
            W = m.weight.detach().float()
            g = args.groupsize
            if W.shape[1] % g != 0:
                g = math.gcd(W.shape[1], g)
                if g < 8:
                    continue
            with torch.no_grad():
                r = layer_stats(W, args.p, bits, g)
            rows.append({"layer": n, **r})

        flips = [r["flip"] for r in rows]
        deltas = [r["delta"] for r in rows]
        absd = [abs(d) for d in deltas]
        rho_abs = spearman(flips, absd)
        rho_sig = spearman(flips, deltas)
        means = sum(flips) / len(flips)
        print(f"\n=== bits={bits} p={args.p} g={args.groupsize} layers={len(rows)} ===")
        print(f"  flip 均值={means:.4f}  中位={sorted(flips)[len(flips)//2]:.4f}  "
              f"max={max(flips):.4f}")
        print(f"  Δ 均值={sum(deltas)/len(deltas):+.3e}  "
              f"|Δ| 中位={sorted(absd)[len(absd)//2]:.3e}")
        print(f"  Spearman(flip, |Δ|) = {rho_abs:+.4f}")
        print(f"  Spearman(flip,  Δ ) = {rho_sig:+.4f}")
        hi = [r for r in rows if r["flip"] > means]
        lo = [r for r in rows if r["flip"] <= means]
        if hi and lo:
            mh = sum(abs(r["delta"]) for r in hi) / len(hi)
            ml = sum(abs(r["delta"]) for r in lo) / len(lo)
            print(f"  高翻转层 |Δ| 均值={mh:.3e} (n={len(hi)}) vs 低翻转层={ml:.3e} (n={len(lo)})"
                  f"  → 倍数 {mh/max(ml,1e-30):.2f}x")
        out["results"].append({"bits": bits, "flip_mean": means,
                               "spearman_flip_absdelta": rho_abs,
                               "spearman_flip_delta": rho_sig, "layers": rows})

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
