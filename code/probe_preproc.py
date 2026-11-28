"""Which preprocessing reproduces the paper's ViT accuracy? Try the plausible variants."""
import sys

import numpy as np

sys.path.insert(0, "code")
from qdq_and_medical import build, infer  # noqa: E402

import os
ONNX = os.environ.get("ONNX_PATH", "checkpoints/bloodmnist_vit_s0_i28_e30_b1.onnx")


def splits():
    import medmnist
    cls = medmnist.BloodMNIST
    tr = cls(split="train", size=28, download=False)
    te = cls(split="test", size=28, download=False)
    return (tr.imgs.astype(np.float32), te.imgs.astype(np.float32),
            te.labels.reshape(len(te.labels), -1)[:, 0].astype(np.int64))


def to_nchw(a):
    return np.transpose(a, (0, 3, 1, 2)).astype(np.float32)


def main():
    xtr_hwc, xte_hwc, y = splits()
    e, info = build(ONNX, "fp32")
    if e is None:
        print("build failed", info)
        return
    variants = {}
    x01 = xte_hwc / 255.0
    variants["raw01"] = to_nchw(x01)
    variants["imagenet"] = to_nchw((x01 - np.array([0.485, 0.456, 0.406], np.float32))
                                   / np.array([0.229, 0.224, 0.225], np.float32))
    mu = xtr_hwc.mean(axis=(0, 1, 2)).astype(np.float32)
    sd = xtr_hwc.std(axis=(0, 1, 2)).astype(np.float32) + 1e-6
    xn = to_nchw(x01)
    mu_s, sd_s = float(xn.mean()), float(xn.std()) + 1e-6
    tr_s = to_nchw(xtr_hwc / 255.0)
    mu_t, sd_t = float(tr_s.mean()), float(tr_s.std()) + 1e-6
    variants["scalar_train"] = ((xn - mu_t) / sd_t).astype(np.float32)
    variants["train_hwc"] = to_nchw((x01 - mu.reshape(1, 1, 3)) / sd.reshape(1, 1, 3))
    # channel order swapped stats (in case training used CHW statistics)
    variants["train_chw"] = ((to_nchw(x01) - mu.reshape(1, 3, 1, 1)) / sd.reshape(1, 3, 1, 1)).astype(np.float32)

    for name, x in variants.items():
        p, _ = infer(e, x[:600], 8)
        print(f"{name:10s} acc = {100*(p == y[:600]).mean():6.2f}%")


if __name__ == "__main__":
    main()
