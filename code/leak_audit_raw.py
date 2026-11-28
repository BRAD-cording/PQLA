"""跨 split 重复样本审计（RAW 像素哈希，不用归一化后的张量）。

重要：必须在原始 uint8 像素上哈希。归一化会改变字节，导致重复样本漏检。
"""
import hashlib
import json
import sys

import numpy as np

DATASETS = ["pathmnist", "dermamnist", "octmnist", "bloodmnist", "breastmnist",
            "pneumoniamnist", "retinamnist", "tissuemnist", "organcmnist"]

from medmnist import (PathMNIST, DermaMNIST, OCTMNIST, BloodMNIST,
                      BreastMNIST, PneumoniaMNIST, RetinaMNIST,
                      TissueMNIST, OrganAMNIST, OrganCMNIST, OrganSMNIST)


def raw_hashes(cls, split, size=28):
    ds = cls(split=split, download=True, size=size)
    arr = np.asarray(ds.imgs)
    if arr.ndim == 3:
        arr = arr[..., None]
    return [hashlib.sha256(row.tobytes()).hexdigest() for row in arr]


def main():
    m = {"pathmnist": PathMNIST, "dermamnist": DermaMNIST, "octmnist": OCTMNIST,
         "bloodmnist": BloodMNIST, "breastmnist": BreastMNIST,
         "pneumoniamnist": PneumoniaMNIST, "retinamnist": RetinaMNIST,
         "tissuemnist": TissueMNIST, "organcmnist": OrganCMNIST}
    out = {}
    for name, cls in m.items():
        hs = {s: raw_hashes(cls, s) for s in ("train", "val", "test")}
        sets = {k: set(v) for k, v in hs.items()}
        out[name] = {
            "n": {k: len(v) for k, v in hs.items()},
            "train_val_dup": len(sets["train"] & sets["val"]),
            "train_test_dup": len(sets["train"] & sets["test"]),
            "val_test_dup": len(sets["val"] & sets["test"]),
            "train_internal_dup": len(hs["train"]) - len(sets["train"]),
            "val_internal_dup": len(hs["val"]) - len(sets["val"]),
            "test_internal_dup": len(hs["test"]) - len(sets["test"]),
        }
        r = out[name]
        print(f"{name:16s} train∩val={r['train_val_dup']:6d} train∩test={r['train_test_dup']:4d} "
              f"val∩test={r['val_test_dup']:4d}  内部重复(t/v/te)="
              f"{r['train_internal_dup']}/{r['val_internal_dup']}/{r['test_internal_dup']}", flush=True)

    with open("experiments/leak_audit_raw.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote experiments/leak_audit_raw.json")


if __name__ == "__main__":
    main()
