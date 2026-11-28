"""Per-class sensitivity/specificity on DermaMNIST, FP32 vs INT8, with the training-time scalar normalisation."""
import json
import sys

import numpy as np

sys.path.insert(0, "code")
from qdq_and_medical import build, infer  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ONNX = "checkpoints/dermamnist_r18_s0_i28_e30_tn_dense.onnx"
CACHE = "checkpoints/dermamnist_r18_s0_i28_e30_tn_dense_int8.calib"
OUT = "experiments/med/qdq_per_class.json"


def prep(ds, mu=None, sd=None):
    x = np.transpose(ds.imgs.astype(np.float32) / 255.0, (0, 3, 1, 2))
    if mu is None:
        mu, sd = float(x.mean()), float(x.std()) + 1e-6
        return x, mu, sd
    return (x - mu) / sd


def main():
    import medmnist
    d = medmnist.DermaMNIST
    tr, va, te = (d(split=s, size=28, download=False) for s in ("train", "val", "test"))
    xtr, mu, sd = prep(tr)
    xva = (np.transpose(va.imgs.astype(np.float32) / 255.0, (0, 3, 1, 2)) - mu) / sd
    xte = (np.transpose(te.imgs.astype(np.float32) / 255.0, (0, 3, 1, 2)) - mu) / sd
    yte = te.labels.reshape(len(te.labels), -1)[:, 0].astype(np.int64)

    e32, b32 = build(ONNX, "fp32")
    e8, b8 = build(ONNX, "int8", calib=xva[:512].astype(np.float32), cache=CACHE)
    if e32 is None or e8 is None:
        print("build failed", b32, b8)
        return

    n = 700
    p32, _ = infer(e32, xte[:n], 7)
    p8, _ = infer(e8, xte[:n], 7)
    y = yte[:n]

    def per_class(p):
        out = {}
        for c in range(7):
            tp = int(((p == c) & (y == c)).sum())
            fn = int(((p != c) & (y == c)).sum())
            fp = int(((p == c) & (y != c)).sum())
            tn = int(((p != c) & (y != c)).sum())
            out[str(c)] = {"n": int((y == c).sum()),
                           "sensitivity_pct": round(100 * tp / (tp + fn), 1) if tp + fn else None,
                           "specificity_pct": round(100 * tn / (tn + fp), 1) if tn + fp else None}
        return out

    res = {
        "dataset": "DermaMNIST", "n_test_used": n,
        "acc_fp32_pct": round(float(100 * (p32 == y).mean()), 2),
        "acc_int8_pct": round(float(100 * (p8 == y).mean()), 2),
        "argmax_agreement_pct": round(float(100 * (p32 == p8).mean()), 2),
        "engine_ratio": round(b8 / b32, 4),
        "fp32": per_class(p32), "int8": per_class(p8),
        "rarest_class_sensitivity_fp32": None, "rarest_class_sensitivity_int8": None,
    }
    counts = {c: res["fp32"][str(c)]["n"] for c in range(7)}
    rare = min(counts, key=counts.get)
    res["rarest_class"] = rare
    res["rarest_class_sensitivity_fp32"] = res["fp32"][str(rare)]["sensitivity_pct"]
    res["rarest_class_sensitivity_int8"] = res["int8"][str(rare)]["sensitivity_pct"]

    import os
    os.makedirs("experiments/med", exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("acc_fp32_pct", "acc_int8_pct", "argmax_agreement_pct",
                                          "rarest_class", "rarest_class_sensitivity_fp32",
                                          "rarest_class_sensitivity_int8")}, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
