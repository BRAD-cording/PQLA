"""
M3：模型级顺序优势 A 的真实测量（困惑度），以及"层间独立"假设的检验。

为什么必须到模型级：权重级逐层 MSE 抓不到层间误差传播；PQQP 的 A 定义在性能指标（负困惑度）上，
其 Theorem 1 又依赖 Assumption 1 的"层间独立 + 误差-性能线性"。这两条才是承重假设。

测什么：
  PPL(dense)  →  序 A：剪枝→量化  →  序 B：量化→剪枝
  A = PPL(A) − PPL(B)        （正 = 剪枝先更好）
  再与"逐层 MSE 之和预测的 A"对比：若实测 A 显著而逐层预测 ≈0，则层间独立假设不成立。

CPU 可跑（0.5B 模型，fp32）。
用法：python measure_order_ppl.py --model <dir> --p 0.5 --bits 4 --tokens 2048 --text-file corpus.txt
"""
import argparse
import copy
import json
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_linears(model):
    for n, m in model.named_modules():
        if m.__class__.__name__ == "Linear" and m.weight.dim() == 2:
            if "lm_head" in n:
                continue
            yield n, m


def prune_magnitude_(model, p, g=128):
    """组内按 |w| 保留前 (1-p)，就地置零。返回每层剪掉的元素数。"""
    for _, m in get_linears(model):
        W = m.weight.data
        out, inn = W.shape
        if inn % g != 0:
            g2 = math.gcd(inn, g)
            if g2 < 8:
                continue
            gg = g2
        else:
            gg = g
        nb = inn // gg
        Wg = W.reshape(out, nb, gg)
        k = max(1, int(round((1 - p) * gg)))
        th = Wg.abs().kthvalue(gg - k + 1, dim=-1, keepdim=True).values
        Wg.mul_(Wg.abs() >= th)


def quantize_rtn_(model, bits, g=128):
    """对称分组 RTN，就地量化。"""
    lv = 2 ** (bits - 1) - 1
    for _, m in get_linears(model):
        W = m.weight.data
        out, inn = W.shape
        gg = g if inn % g == 0 else math.gcd(inn, g)
        if gg < 8:
            continue
        nb = inn // gg
        Wg = W.reshape(out, nb, gg)
        M = Wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        s = M / lv
        Wg.copy_(torch.clamp(torch.round(Wg / s), -lv - 1, lv) * s)


@torch.no_grad()
def perplexity(model, ids, seqlen):
    model.eval()
    nll, ntok = 0.0, 0
    for i in range(0, len(ids) - seqlen, seqlen):
        chunk = ids[i:i + seqlen].unsqueeze(0)
        out = model(chunk, labels=chunk)
        n = chunk.numel() - 1
        nll += float(out.loss) * n
        ntok += n
    return math.exp(nll / max(ntok, 1))


def pred_layerwise_A(model_ref, model_A, model_B, bits, p, g=128):
    """Assumption 1 的预测：A_pred ∝ 逐层重建误差差之和。
    这里直接返回逐层 (errA - errB) 的加权和，用于与实测 A 对比方向与量级。"""
    tot = 0.0
    for (n, mA), (_, mB) in zip(get_linears(model_A), get_linears(model_B)):
        d = ((mA.weight.data - model_ref.state_dict()[n + ".weight"]) ** 2).mean()
        e = ((mB.weight.data - model_ref.state_dict()[n + ".weight"]) ** 2).mean()
        tot += float(d - e)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--groupsize", type=int, default=128)
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--out", default="order_ppl.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    with open(args.text_file, encoding="utf-8", errors="ignore") as f:
        text = f.read()
    ids = tok(text, return_tensors="pt").input_ids[0][: args.tokens]
    print(f"eval tokens: {len(ids)}")

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    ppl0 = perplexity(base, ids, min(512, len(ids)))
    print(f"PPL dense = {ppl0:.4f}")

    # 序 A：剪枝 → 量化
    mA = copy.deepcopy(base)
    prune_magnitude_(mA, args.p, args.groupsize)
    quantize_rtn_(mA, args.bits, args.groupsize)
    pplA = perplexity(mA, ids, min(512, len(ids)))
    print(f"PPL 剪→量 = {pplA:.4f}")

    # 序 B：量化 → 剪枝（掩码在量化权重上重算）
    mB = copy.deepcopy(base)
    quantize_rtn_(mB, args.bits, args.groupsize)
    prune_magnitude_(mB, args.p, args.groupsize)
    pplB = perplexity(mB, ids, min(512, len(ids)))
    print(f"PPL 量→剪 = {pplB:.4f}")

    A = pplA - pplB
    print(f"\nA = PPL(剪→量) − PPL(量→剪) = {A:+.4f}   (正=剪枝先更好)")
    print(f"相对差 = {A / max(pplB, 1e-9):+.2%}")

    pred = pred_layerwise_A(base, mA, mB, args.bits, args.p, args.groupsize)
    print(f"\n逐层重建误差差之和（Assumption 1 的方向预测）= {pred:+.6e}")
    print("  若该值≈0 而 A 显著 ≠0 → 层间独立假设不成立（误差经网络传播放大）")

    out = {"model": args.model, "p": args.p, "bits": args.bits,
           "tokens": len(ids), "ppl_dense": ppl0, "ppl_prune_quant": pplA,
           "ppl_quant_prune": pplB, "A": A, "A_rel": A / max(pplB, 1e-9),
           "layerwise_pred": pred}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
