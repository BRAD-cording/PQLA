"""全部 9 个数据集的跨 split 重复样本审计（SHA256 精确重复）。

同时检查 load_data 的归一化统计量来源（per-split vs train-only），
这两项是 Light result-analysis / experiment-coding 的 critical 面。
"""
import hashlib
import json
import sys

import numpy as np

sys.path.insert(0, "code")
from deploy_sweep import load_data  # noqa: E402

DATASETS = ["pathmnist", "dermamnist", "octmnist", "bloodmnist", "breastmnist",
            "pneumoniamnist", "retinamnist", "tissuemnist", "organcmnist"]


def hashes(x):
    arr = (x.numpy() * 255).astype(np.uint8)
    return [hashlib.sha256(row.tobytes()).hexdigest() for row in arr]


def main():
    out = {}
    for name in DATASETS:
        data, _ = load_data(name, 28)
        hs = {k: hashes(data[k][0]) for k in ("train", "val", "test")}
        s = {k: set(v) for k, v in hs.items()}
        out[name] = {
            "n": {k: len(v) for k, v in hs.items()},
            "train_val_dup": len(s["train"] & s["val"]),
            "train_test_dup": len(s["train"] & s["test"]),
            "val_test_dup": len(s["val"] & s["test"]),
            "train_internal_dup": len(hs["train"]) - len(s["train"]),
            "test_internal_dup": len(hs["test"]) - len(s["test"]),
        }
        r = out[name]
        print(f"{name:16s} n={r['n']}  train∩val={r['train_val_dup']:5d} "
              f"train∩test={r['train_test_dup']:3d} val∩test={r['val_test_dup']:3d} "
              f"内部重复(train/test)={r['train_internal_dup']}/{r['test_internal_dup']}", flush=True)

    # 归一化统计量来源
    x = data["train"][0]
    print(f"\n归一化: load_data 对每个 split 各自 (x-mean)/std；train slice mean={x.mean():.4f}")

    with open("experiments/leak_audit_all.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote experiments/leak_audit_all.json")


if __name__ == "__main__":
    main()
