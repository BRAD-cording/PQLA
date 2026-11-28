"""为 Orin 准备部署包：导出 1000 张测试样本（npz）+ 汇总 ONNX 路径。

Orin 上需要用同一批样本复核精度，因此把测试集前 1000 张与标签落地为 npz，
避免在边缘设备上重新下载 MedMNIST。
"""
import glob
import json
import os

import numpy as np
import torch

from deploy_sweep import load_data

DATASETS = ["pathmnist", "dermamnist", "octmnist", "bloodmnist", "breastmnist",
            "pneumoniamnist", "retinamnist", "tissuemnist", "organcmnist"]
N = 1000
OUT = "experiments/deploy/edge_bundle"


def main():
    os.makedirs(OUT, exist_ok=True)
    index = []
    for name in DATASETS:
        data, ncls = load_data(name, 28)
        x, y = data["test"]
        n = min(N, len(x))
        x = x[:n].contiguous()
        y = y[:n].contiguous()
        path = os.path.join(OUT, f"{name}_test.npz")
        np.savez_compressed(path, x=x.numpy().astype(np.float32), y=y.numpy().astype(np.int64))

        xv, yv = data["val"]
        nv = min(512, len(xv))
        vpath = os.path.join(OUT, f"{name}_val.npz")
        np.savez_compressed(vpath,
                            x=xv[:nv].contiguous().numpy().astype(np.float32),
                            y=yv[:nv].contiguous().numpy().astype(np.int64))

        onnx = f"checkpoints/{name}_resnet18_s0.onnx"
        index.append({"data": name, "n_classes": ncls, "n_test": n,
                      "npz": path, "val_npz": vpath, "onnx": onnx,
                      "onnx_exists": os.path.exists(onnx),
                      "npz_mb": round(os.path.getsize(path) / (1024 * 1024), 2)})
        print(f"{name}: n={n} val={nv} ncls={ncls} npz={index[-1]['npz_mb']}MB onnx={index[-1]['onnx_exists']}", flush=True)

    with open(os.path.join(OUT, "INDEX.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=1)
    total = sum(i["npz_mb"] for i in index)
    print(f"\nbundle total npz = {total:.1f} MB")
    print("wrote", os.path.join(OUT, "INDEX.json"))


if __name__ == "__main__":
    main()
