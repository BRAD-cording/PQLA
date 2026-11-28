"""导出端到端测量所需的原始像素与归一化参数（R3.1）。

Orin 侧需要从 uint8 原图做：float -> 归一化(mu,sd) -> CHW -> H2D -> 推理，
这样测出来的才是真正的端到端延迟，而不是只测引擎。
"""
import json
import os

import numpy as np

from deploy_sweep import load_data
from medmnist import (PathMNIST, OCTMNIST, BloodMNIST, BreastMNIST)

DATASETS = {"pathmnist": PathMNIST, "octmnist": OCTMNIST,
            "bloodmnist": BloodMNIST, "breastmnist": BreastMNIST}
OUT = "experiments/deploy/raw_bundle"
N = 1000


def main():
    os.makedirs(OUT, exist_ok=True)
    index = []
    for name, cls in DATASETS.items():
        ds = cls(split="test", download=True, size=28)
        arr = np.asarray(ds.imgs)
        if arr.ndim == 3:
            arr = arr[..., None]
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        x = arr[:N].astype(np.uint8)                       # N,H,W,3 raw
        y = np.asarray(ds.labels).squeeze()[:N].astype(np.int64)

        # mu/sd 必须与训练一致：用 train 划分统计（deploy_sweep.load_data 的规则）
        data, ncls = load_data(name, 28)
        # load_data 内部已用 train 统计归一化；这里反推 mu/sd 不可行，
        # 直接重算 train 的原始统计量
        tr = cls(split="train", download=True, size=28)
        tarr = np.asarray(tr.imgs)
        if tarr.ndim == 3:
            tarr = tarr[..., None]
        if tarr.shape[-1] == 1:
            tarr = np.repeat(tarr, 3, axis=-1)
        t = tarr.astype(np.float32) / 255.0
        mu, sd = float(t.mean()), float(t.std() + 1e-6)

        path = os.path.join(OUT, f"{name}_raw.npz")
        np.savez_compressed(path, x=x, y=y, mu=mu, sd=sd)
        index.append({"data": name, "n": int(len(x)), "n_classes": ncls,
                      "mu": mu, "sd": sd, "npz": path,
                      "mb": round(os.path.getsize(path) / 1024 / 1024, 2)})
        print(f"{name}: n={len(x)} ncls={ncls} mu={mu:.4f} sd={sd:.4f} size={index[-1]['mb']}MB", flush=True)

    with open(os.path.join(OUT, "INDEX.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=1)
    print("wrote", os.path.join(OUT, "INDEX.json"))


if __name__ == "__main__":
    main()
