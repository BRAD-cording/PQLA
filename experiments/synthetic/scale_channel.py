"""
S0 预验证 v2（合成张量，零 GPU）：把"尺度收缩"与"掩码改变"两个通道分开测。

v1 教训：v1 用 |W|*exp(noise) 当显著度，与幅值强相关 → max 元存活 → 尺度通道没打开，
实测 Delta 被"量化并列→掩码改变"主导，闭式偏差 97.6%。v2 修正为两种模式：

  fixed   两种顺序使用同一掩码  → 隔离出纯尺度通道（可验证闭式）
  natural 各顺序重算掩码        → 真实情形，含掩码改变通道

对应 docs/02 §2 的 C1/C2 与 docs/03 的 M0。
用法：python scale_channel.py
"""
import numpy as np

LEVELS = lambda b: 2 ** (b - 1) - 1


def qdq(x, scale, b):
    lv = LEVELS(b)
    return np.clip(np.round(x / scale), -lv - 1, lv) * scale


def gscale(x, b):
    m = np.abs(x).max(axis=-1, keepdims=True)
    m = np.where(m == 0, 1e-12, m)
    return m / LEVELS(b), m


def topk(score, p, rng=None, random_k=False):
    g = score.shape[-1]
    k = max(1, int(round((1 - p) * g)))
    if random_k:
        idx = np.argsort(rng.random(score.shape), axis=-1)[:, :k]
    else:
        idx = np.argsort(-score, axis=-1)[:, :k]
    m = np.zeros_like(score, dtype=bool)
    np.put_along_axis(m, idx, True, axis=-1)
    return m


def run(W, S, p, b, fixed, rng=None):
    mask = topk(np.abs(W), p) if S is None else topk(S, p)

    Wp = W * mask
    sA, MA = gscale(Wp, b)
    err_PQ = float(np.mean((qdq(Wp, sA, b) - W) ** 2))

    sB, MB = gscale(W, b)
    WQ = qdq(W, sB, b)
    if fixed:
        maskB = mask
    else:
        maskB = topk(np.abs(WQ), p) if S is None else topk(S, p)
    err_QP = float(np.mean((WQ * maskB - W) ** 2))

    rho = float(np.mean(MA / MB))
    kept = mask.astype(float)
    pred = float(np.mean(kept * (sA ** 2 - sB ** 2) / 12.0))  # 均匀舍入近似
    return err_PQ, err_QP, rho, pred


def main():
    rng = np.random.default_rng(20261126)
    shape, g = (512, 2048), 128

    print("=" * 78)
    print("MODE A · fixed mask —— 隔离尺度通道（唯一可验闭式的模式）")
    print("=" * 78)
    W = rng.standard_t(4, size=shape)
    S_ind = rng.random(shape)  # 与幅值完全独立的"显著度"=随机掩码，最坏情形
    print(f"{'pruner':10s} {'p':>4s} {'b':>2s} {'rho':>7s} {'Delta':>12s} {'pred':>12s} {'pred/meas':>9s}")
    k1 = []
    scal = {}
    for name, Sc in (("independent", S_ind), ("magnitude", None)):
        for p in (0.3, 0.5, 0.7, 0.9):
            for b in (2, 3, 4, 5):
                ePQ, eQP, rho, pred = run(W, Sc, p, b, fixed=True)
                d = ePQ - eQP
                r = pred / d if d != 0 else float("nan")
                if abs(d) > 1e-12:
                    k1.append(abs(pred - d) / abs(d))
                scal.setdefault((name, p), {})[b] = abs(d)
                print(f"{name:10s} {p:4.1f} {b:2d} {rho:7.4f} {d:12.3e} {pred:12.3e} {r:9.2f}")

    print(f"\n[K1·fixed] 闭式 vs 实测 相对偏差 中位数={np.median(k1):.1%} 最大={np.max(k1):.1%}（阈值 20%）")
    print("[C2] |Delta| 每减 1 bit 应约 ×4：")
    for (name, p), d in scal.items():
        if p in (0.5,) and all(d[b] > 0 for b in (2, 3, 4, 5)):
            print(f"  {name:11s} p={p}: b5={d[5]:.2e} b4={d[4]:.2e} b3={d[3]:.2e} b2={d[2]:.2e} "
                  f"| ×{d[3]/d[4]:.2f} ×{d[4]/d[5]:.2f}")

    print("\n" + "=" * 78)
    print("MODE B · natural mask —— 真实情形（含掩码改变通道）")
    print("=" * 78)
    print(f"{'pruner':12s} {'p':>4s} {'b':>2s} {'rho':>7s} {'Delta':>12s} {'|Delta|/errQP':>13s}")
    for name, Sc in (("independent", S_ind), ("magnitude", None)):
        for p in (0.3, 0.5, 0.7, 0.9):
            for b in (2, 4):
                ePQ, eQP, rho, _ = run(W, Sc, p, b, fixed=False)
                print(f"{name:12s} {p:4.1f} {b:2d} {rho:7.4f} {ePQ-eQP:12.3e} "
                      f"{abs(ePQ-eQP)/max(eQP,1e-12):13.3%}")

    print("\n[rho 上界直觉] 随机掩码下 max 存活 = 保留集最大值/全集最大值；"
          "组越大、p 越小，rho 越接近 1 → 尺度通道被 max 统计量天然压制。")
    for gsz in (32, 128, 512):
        rr = []
        for _ in range(200):
            x = np.abs(rng.standard_normal(gsz))
            keep = rng.random(gsz) > 0.5
            rr.append(x[keep].max() / x.max())
        print(f"  groupsize={gsz:4d} p=0.5: E[rho]={np.mean(rr):.4f}  (1-rho^2)={1-np.mean(rr)**2:.4f}")


if __name__ == "__main__":
    main()
