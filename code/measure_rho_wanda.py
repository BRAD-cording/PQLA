"""
M1b：Wanda 式剪枝（|w|·‖x‖）下的 ρ 与通道分解——决定性实验。

为什么必须做：magnitude 剪枝 ρ≡1（最大元必留）→ 尺度通道结构性为零，Harma 前提精确成立。
但 Wanda / SparseGPT 按"权重 × 激活"打分，**大权重 + 小激活可能被剪掉** → 前提可能失效。
本脚本用真实校准激活复现 Wanda 打分，测 ρ 与两个通道。

用法（远端，需 GPU）：
  HF_ENDPOINT=https://hf-mirror.com python code/measure_rho_wanda.py \
      --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --p 0.5 --bits 2 4 --nsamples 32
"""
import argparse
import json
import math

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.no_grad()
def collect_act_scale(model, tokenizer, nsamples, seqlen, device, text_file=None):
    """逐层收集每输入通道的 mean(|x|)，Wanda 的列缩放项。

    text_file 给定时用本地语料（离线兜底，避免依赖 HF datasets 下载）。
    """
    acc = {}
    hooks = []

    def make_hook(name):
        def hook(_mod, inp):
            x = inp[0]
            if x.dim() == 3:
                x = x.reshape(-1, x.shape[-1])
            v = x.float().abs().mean(dim=0)  # (in,)
            if name in acc:
                acc[name][0] += v
                acc[name][1] += 1
            else:
                acc[name] = [v, 1]
        return hook

    targets = []
    for n, m in model.named_modules():
        if m.__class__.__name__ == "Linear" and m.weight.dim() == 2:
            targets.append(n)
            hooks.append(m.register_forward_pre_hook(make_hook(n)))

    if text_file:
        with open(text_file, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        print(f"corpus: local file {text_file} ({len(text)} chars)")
    else:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(ds["text"])
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    n_chunks = min(nsamples, len(ids) // seqlen)
    print(f"calib: {n_chunks} chunks x {seqlen} tokens")

    for i in range(n_chunks):
        chunk = ids[i * seqlen:(i + 1) * seqlen].unsqueeze(0).to(device)
        model(chunk)

    for h in hooks:
        h.remove()

    return {k: (v[0] / v[1]) for k, v in acc.items()}, targets


def qdq_g(xg, sg, bits):
    lv = 2 ** (bits - 1) - 1
    return torch.clamp(torch.round(xg / sg), -lv - 1, lv) * sg


def mask_topk_group(score_g, p):
    g = score_g.shape[-1]
    k = max(1, int(round((1 - p) * g)))
    if k >= g:
        return torch.ones_like(score_g, dtype=torch.bool)
    th = score_g.kthvalue(g - k + 1, dim=-1, keepdim=True).values
    return score_g >= th


def layer_stats(W, col_scale, p, bits, g):
    out, inn = W.shape
    nb = inn // g
    Wg = W.reshape(out, nb, g)
    Sg = (W.abs() * col_scale.view(1, -1)).reshape(out, nb, g)

    mask = mask_topk_group(Sg, p)
    Wpg = Wg * mask

    Mg = Wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    sg = Mg / (2 ** (bits - 1) - 1)
    M2g = Wpg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    s2g = M2g / (2 ** (bits - 1) - 1)

    errA = float(((qdq_g(Wpg, s2g, bits) - Wg) ** 2).mean())
    errB = float(((qdq_g(Wg, sg, bits) * mask - Wg) ** 2).mean())
    errA_old = float(((qdq_g(Wpg, sg, bits) - Wg) ** 2).mean())

    rho = (M2g / Mg)
    return {
        "rho": float(rho.mean()), "rho_min": float(rho.min()),
        "frac_groups_rho_lt_1": float((rho < 1 - 1e-6).float().mean()),
        "delta_total": errA - errB, "delta_scale": errA_old - errA,
        "errB": errB,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--groupsize", type=int, default=128)
    ap.add_argument("--nsamples", type=int, default=32)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--text-file", default=None, help="本地校准语料（离线兜底）")
    ap.add_argument("--out", default="rho_wanda.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if device == "cuda" else torch.float32
    print(f"device={device} dtype={dt}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt, low_cpu_mem_usage=True).to(device)
    model.eval()

    act, targets = collect_act_scale(model, tok, args.nsamples, args.seqlen, device,
                                     text_file=args.text_file)
    print(f"collected act scale for {len(act)}/{len(targets)} linears")

    results = []
    for bits in args.bits:
        rows, wsum = [], 0
        agg = {"rho": 0.0, "delta_total": 0.0, "delta_scale": 0.0,
               "frac_groups_rho_lt_1": 0.0}
        for n, m in model.named_modules():
            if n not in act or m.weight.dim() != 2:
                continue
            W = m.weight.detach().float().cpu()
            cs = act[n].cpu().float()
            if cs.numel() != W.shape[1]:
                continue
            g = args.groupsize
            if W.shape[1] % g != 0:
                g = math.gcd(W.shape[1], g)
                if g < 8:
                    continue
            r = layer_stats(W, cs, args.p, bits, g)
            nw = W.numel()
            wsum += nw
            for k in agg:
                agg[k] += r[k] * nw
            rows.append({"layer": n, "groupsize": g, **r})

        for k in agg:
            agg[k] /= max(wsum, 1)
        shares = [abs(r["delta_scale"]) / abs(r["delta_total"])
                  for r in rows if abs(r["delta_total"]) > 1e-12]
        a = agg
        print(f"\n=== bits={bits} p={args.p} g={args.groupsize} layers={len(rows)} ===")
        print(f"  rho (加权)            = {a['rho']:.4f}   1-rho^2 = {1-a['rho']**2:.4f}")
        print(f"  含 rho<1 的组占比      = {a['frac_groups_rho_lt_1']:.2%}")
        print(f"  Delta_total           = {a['delta_total']:+.3e}")
        print(f"  Delta_scale           = {a['delta_scale']:+.3e}")
        if shares:
            s = torch.tensor(shares)
            print(f"  |scale|/|total|  中位 = {s.median():.2%}  均值 = {s.mean():.2%}")
        results.append({"bits": bits, "weighted": agg, "n_layers": len(rows), "layers": rows})

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "p": args.p, "results": results}, f, ensure_ascii=False, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
